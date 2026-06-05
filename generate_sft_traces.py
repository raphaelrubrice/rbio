"""Generate SFT reasoning traces for the rbio_dual experiment.

Uses a strong teacher (Claude via the Anthropic API) to produce high-quality
<think>...</think><answer>...</answer> traces that can warm-start the Qwen3
student with an SFT phase before GRPO.

Design (see plan):
  - Literal tagged format, NO extended thinking. The teacher is prompted with
    SYSTEM_PROMPT + THINK_BRIEF_* so it writes the tags as plain text, matching
    exactly what the student is later trained to produce.
  - Primal correctness is judged against the ground-truth `label` column (not
    the MLP), so no MLP / ESM embeddings are needed here.
  - Dual traces are generated for ALL sampled rows, conditioning the dual prompt
    on the TRUE label ("yes" if label==1 else "no"); the target gene is always
    gene_monitored.
  - Requests are sent synchronously but concurrently (ThreadPoolExecutor, B
    workers), G generations per sample, with per-batch timing.

Outputs (under --out-dir):
  - primal_traces.csv / dual_traces.csv : one row per KEPT (valid) trace.
  - primal_stats.json / dual_stats.json : generation statistics.
"""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse
import json
import re
import sys
import time

import numpy as np
import pandas as pd
import anthropic

FILE_DIR = Path(__file__).resolve().parent
# Make training/ (rewards, dual_utils, prompts) and PerturbQA importable,
# mirroring rbio_dual.py's sys.path setup.
sys.path.insert(0, str(FILE_DIR / "training"))
sys.path.insert(0, str(FILE_DIR / "PerturbQA"))

from prompts import SYSTEM_PROMPT, THINK_BRIEF_PRIMARY, THINK_BRIEF_DUAL
from parsing import parse_binary
from rewards import extract_dual_answer
from dual_utils import load_kg_data, add_dual, build_dual_prompt

MODEL = "claude-opus-4-6"

# Only max_tokens is kept from the original kwargs: extended thinking is NOT used
# (it would return reasoning in a separate block and has a 1024-token minimum,
# which conflicts with the brief 50/100-token targets the student learns).
PRIMAL_MAX_TOKENS = 384  # same as MAX_NEW_TOKENS_PRIMAL in rbio_dual
DUAL_MAX_TOKENS = 512    # same as MAX_NEW_TOKENS_DUAL in rbio_dual

# USD per million tokens (base input, output). Cache writes bill at 1.25x base
# input, cache reads at 0.10x. Matched by substring of the model id; used only
# for the cost ESTIMATE in the stats sidecar (verify against your account rates).
PRICING = {
    "opus":   (15.0, 75.0),
    "sonnet": (3.0, 15.0),
    "haiku":  (1.0, 5.0),
}

DATASET_PATH = str(FILE_DIR / "data" / "k562-train-v0.3.0.csv")

# A valid trace is a non-empty <think> block immediately followed by a single
# proper (non-empty, closed, terminal) <answer> block.
_VALID_FORMAT_RE = re.compile(
    r"^\s*<think>(.+?)</think>\s*<answer>(.+?)</answer>\s*$", re.DOTALL | re.IGNORECASE
)


def valid_format(completion: str) -> bool:
    """True iff completion is a non-empty <think> followed by a proper <answer>."""
    m = _VALID_FORMAT_RE.match(completion)
    if not m:
        return False
    return bool(m.group(1).strip()) and bool(m.group(2).strip())


# ---------------------------------------------------------------------------
# Data prep
# ---------------------------------------------------------------------------

def prepare_samples(n: int, seed: int) -> pd.DataFrame:
    """Build a class-balanced subset of N train-split rows, enriched with dual cols.

    Reproduces the rbio_dual train/test split (random_state=42) and uses the
    TRAIN split only, so SFT seeds never touch held-out test rows. Balancing
    mirrors create_mlp_labeled_dataset_generator (rbio_dual.py:183-199): the
    minority class is upsampled WITH REPLACEMENT to match the majority count,
    but keyed on the ground-truth `label` column instead of MLP predictions.
    """
    from sklearn.model_selection import train_test_split

    df = pd.read_csv(DATASET_PATH)
    print(f"Loaded dataset with {len(df)} rows")

    train_df, _ = train_test_split(df, test_size=0.2, random_state=42)
    train_df = train_df.reset_index(drop=True)
    print(f"Train split: {len(train_df)} rows")

    rng = np.random.RandomState(seed)
    labels = train_df["label"].to_numpy()
    yes_idx = np.where(labels == 1)[0]
    no_idx = np.where(labels == 0)[0]
    if len(yes_idx) == 0 or len(no_idx) == 0:
        raise ValueError(
            f"Cannot balance: only one class present (yes={len(yes_idx)}, no={len(no_idx)})."
        )
    majority = max(len(yes_idx), len(no_idx))
    yes_bal = rng.choice(yes_idx, size=majority, replace=len(yes_idx) < majority)
    no_bal = rng.choice(no_idx, size=majority, replace=len(no_idx) < majority)
    order = np.concatenate([yes_bal, no_bal])
    rng.shuffle(order)
    order = order[:n]
    print(f"  balanced pool: {len(yes_idx)}->{majority} yes, {len(no_idx)}->{majority} no; "
          f"taking {len(order)} samples")

    subset = train_df.iloc[order].reset_index(drop=True)

    print("Loading KG data for dual task...")
    gs, kg = load_kg_data()
    print("Enriching subset with dual-task columns...")
    subset = add_dual(subset, gs, kg)
    print("Done.")
    return subset


# ---------------------------------------------------------------------------
# Concurrent generation core
# ---------------------------------------------------------------------------

_ZERO_USAGE = {"input_tokens": 0, "output_tokens": 0,
               "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}


def _one_call(client, model, system_content, user_content, max_tokens, temperature,
              cache=True, max_retries=5):
    """Single Anthropic message call; returns (text, usage_dict).

    When `cache=True`, a cache_control breakpoint is placed at the end of the
    user block so the (system + user) prefix is cached. This only pays off when
    the SAME prefix is reused while the 5-min cache is warm (the G sequential
    generations of one sample, see process_sample); prefixes under the
    1024-token minimum (e.g. the short primal prompt) are silently not cached.

    Retries with exponential backoff on rate-limit / transient API errors.
    Returns ("", zero-usage) on persistent failure so one bad call does not
    abort the run.
    """
    user_block = {"type": "text", "text": user_content}
    if cache:
        user_block["cache_control"] = {"type": "ephemeral"}

    for attempt in range(max_retries):
        try:
            msg = client.messages.create(
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
                system=system_content,
                messages=[{"role": "user", "content": [user_block]}],
            )
            text = "".join(b.text for b in msg.content if b.type == "text")
            u = msg.usage
            usage = {
                "input_tokens": u.input_tokens,
                "output_tokens": u.output_tokens,
                "cache_creation_input_tokens": getattr(u, "cache_creation_input_tokens", 0) or 0,
                "cache_read_input_tokens": getattr(u, "cache_read_input_tokens", 0) or 0,
            }
            return text, usage
        except (anthropic.RateLimitError, anthropic.APIStatusError,
                anthropic.APIConnectionError) as e:
            if attempt == max_retries - 1:
                print(f"  [warn] giving up after {max_retries} attempts: {e}")
                return "", dict(_ZERO_USAGE)
            time.sleep(2 ** attempt)
    return "", dict(_ZERO_USAGE)


def run_over_samples(n_samples, gen_one, g, batch_size):
    """Run G generations per sample, samples processed `batch_size` at a time.

    Within a sample the G calls run SEQUENTIALLY so generation 0 warms the
    prompt cache before generations 1..G-1 read it; across samples we keep
    `batch_size` workers busy, so total concurrency stays at `batch_size`.

    `gen_one(sample_id, g_index) -> (text, usage)`.
    Returns (results, batch_times) where results[sid] is a list of G (text, usage).
    """
    results = [None] * n_samples

    def process_sample(sid):
        return sid, [gen_one(sid, gi) for gi in range(g)]

    batch_times = []
    for start in range(0, n_samples, batch_size):
        chunk = list(range(start, min(start + batch_size, n_samples)))
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=batch_size) as pool:
            for sid, out in pool.map(process_sample, chunk):
                results[sid] = out
        batch_times.append(time.perf_counter() - t0)
        print(f"  samples {start}-{start + len(chunk)} / {n_samples} "
              f"done in {batch_times[-1]:.1f}s")
    return results, batch_times


def _estimate_cost(model, usage_total):
    """Best-effort USD estimate from accumulated usage; None if model unknown."""
    rate = next((r for k, r in PRICING.items() if k in model), None)
    if rate is None:
        return None
    in_rate, out_rate = rate
    return (
        usage_total["input_tokens"] * in_rate
        + usage_total["cache_creation_input_tokens"] * in_rate * 1.25
        + usage_total["cache_read_input_tokens"] * in_rate * 0.10
        + usage_total["output_tokens"] * out_rate
    ) / 1e6


def _g_histogram(kept_per_sample):
    """Distribution of #valid kept traces per sample, as {g: count}."""
    hist = {}
    for g in kept_per_sample:
        hist[int(g)] = hist.get(int(g), 0) + 1
    return dict(sorted(hist.items()))


def _write_stats(out_path, *, n, batch, g, model, temperature, kept_per_sample,
                 n_total_calls, kept_rows, batch_times, total_time, usage_total):
    n_valid = sum(kept_per_sample)
    cost = _estimate_cost(model, usage_total)
    stats = {
        "N": int(n),
        "B": int(batch),
        "G": int(g),
        "model": model,
        "temperature": temperature,
        "n_samples": len(kept_per_sample),
        "n_total_calls": int(n_total_calls),
        "n_valid_traces": int(n_valid),
        "validity_rate": (n_valid / n_total_calls) if n_total_calls else 0.0,
        "g_distribution": _g_histogram(kept_per_sample),
        "kept_class_balance": {
            "yes": int(sum(r["label"] == 1 for r in kept_rows)),
            "no": int(sum(r["label"] == 0 for r in kept_rows)),
        },
        "avg_time_per_batch_s": (sum(batch_times) / len(batch_times)) if batch_times else 0.0,
        "total_generation_time_s": total_time,
        "final_dataset_size": len(kept_rows),
        "usage": usage_total,
        "estimated_cost_usd": round(cost, 4) if cost is not None else None,
    }
    out_path.write_text(json.dumps(stats, indent=2))
    print(f"  stats -> {out_path}")
    print(f"  kept {n_valid}/{n_total_calls} traces "
          f"({stats['validity_rate']:.1%}) across {len(kept_per_sample)} samples")
    cached = usage_total["cache_read_input_tokens"]
    print(f"  tokens: in={usage_total['input_tokens']} "
          f"cache_write={usage_total['cache_creation_input_tokens']} "
          f"cache_read={cached} out={usage_total['output_tokens']}"
          + (f"  | est. ${cost:.2f}" if cost is not None else ""))


# ---------------------------------------------------------------------------
# Primal traces
# ---------------------------------------------------------------------------

def _accumulate_usage(per_sample_results):
    total = dict(_ZERO_USAGE)
    for sample in per_sample_results:
        for _, usage in sample:
            for k in total:
                total[k] += usage[k]
    return total


def generate_primal_traces(df, client, args, out_dir):
    """Generate G primal completions per sample; keep format-valid + correct ones.

    The primal prompt is short (~205 tok < 1024 cache minimum), so caching is
    disabled here: it would never hit. Per-sample sequential calls keep
    throughput identical to a flat batch.
    """
    system = SYSTEM_PROMPT + THINK_BRIEF_PRIMARY
    n = len(df)

    def gen_one(sid, _gi):
        return _one_call(client, args.model, system, df.iloc[sid]["user_prompt"],
                         PRIMAL_MAX_TOKENS, args.temperature, cache=False)

    print(f"\n=== PRIMAL: {n} samples x {args.g} gens = {n * args.g} calls ===")
    t0 = time.perf_counter()
    results, batch_times = run_over_samples(n, gen_one, args.g, args.batch)
    total_time = time.perf_counter() - t0

    kept_rows = []
    kept_per_sample = [0] * n
    for sid in range(n):
        row = df.iloc[sid]
        for gi, (comp, _usage) in enumerate(results[sid]):
            if not valid_format(comp):
                continue
            ans = parse_binary(comp)
            if ans is None or ans != bool(row["label"]):
                continue
            kept_per_sample[sid] += 1
            kept_rows.append({
                "task_type": "primal",
                "sample_id": sid,
                "g_index": gi,
                "gene_perturbed": row["gene_perturbed"],
                "gene_monitored": row["gene_monitored"],
                "label": int(row["label"]),
                "system_content": system,
                "user_content": row["user_prompt"],
                "completion": comp,
            })

    out_csv = out_dir / "primal_traces.csv"
    pd.DataFrame(kept_rows).to_csv(out_csv, index=False)
    print(f"  traces -> {out_csv}")
    _write_stats(out_dir / "primal_stats.json", n=args.n, batch=args.batch, g=args.g,
                 model=args.model, temperature=args.temperature,
                 kept_per_sample=kept_per_sample, n_total_calls=n * args.g,
                 kept_rows=kept_rows, batch_times=batch_times, total_time=total_time,
                 usage_total=_accumulate_usage(results))


# ---------------------------------------------------------------------------
# Dual traces
# ---------------------------------------------------------------------------

def generate_dual_traces(df, client, args, out_dir):
    """Generate G dual completions per sample; keep format-valid + correct-gene ones.

    The dual prompt is conditioned on the TRUE label's yes/no; the target gene is
    always gene_monitored.
    """
    system = SYSTEM_PROMPT + THINK_BRIEF_DUAL

    # Precompute per-sample conditioned answer and dual user prompt.
    dual_users, cond_answers = [], []
    for sid in range(len(df)):
        row = df.iloc[sid]
        ans = "yes" if int(row["label"]) == 1 else "no"
        cond_answers.append(ans)
        dual_users.append(build_dual_prompt(
            row["gene_perturbed"], ans, row["perturbed_gene_summary"],
            row["gene_monitored_rn_summaries"], row["potential_genes"],
        ))

    n = len(df)

    def gen_one(sid, _gi):
        # cache=True: the (system + dual user) prefix repeats across this
        # sample's G generations, so gen 0 warms it and gens 1..G-1 read it.
        return _one_call(client, args.model, system, dual_users[sid],
                         DUAL_MAX_TOKENS, args.temperature, cache=True)

    print(f"\n=== DUAL: {n} samples x {args.g} gens = {n * args.g} calls ===")
    t0 = time.perf_counter()
    results, batch_times = run_over_samples(n, gen_one, args.g, args.batch)
    total_time = time.perf_counter() - t0

    kept_rows = []
    kept_per_sample = [0] * n
    for sid in range(n):
        row = df.iloc[sid]
        for gi, (comp, _usage) in enumerate(results[sid]):
            if not valid_format(comp):
                continue
            # extract_dual_answer == 1.0 means the correct gene is inside <answer>.
            if extract_dual_answer(comp, row["gene_monitored"]) != 1.0:
                continue
            kept_per_sample[sid] += 1
            kept_rows.append({
                "task_type": "dual",
                "sample_id": sid,
                "g_index": gi,
                "gene_perturbed": row["gene_perturbed"],
                "gene_monitored": row["gene_monitored"],
                "label": int(row["label"]),
                "conditioned_answer": cond_answers[sid],
                "system_content": system,
                "user_content": dual_users[sid],
                "completion": comp,
                "perturbed_gene_summary": row["perturbed_gene_summary"],
                "gene_monitored_rn_summaries": row["gene_monitored_rn_summaries"],
                "potential_genes": row["potential_genes"],
            })

    out_csv = out_dir / "dual_traces.csv"
    pd.DataFrame(kept_rows).to_csv(out_csv, index=False)
    print(f"  traces -> {out_csv}")
    _write_stats(out_dir / "dual_stats.json", n=args.n, batch=args.batch, g=args.g,
                 model=args.model, temperature=args.temperature,
                 kept_per_sample=kept_per_sample, n_total_calls=n * args.g,
                 kept_rows=kept_rows, batch_times=batch_times, total_time=total_time,
                 usage_total=_accumulate_usage(results))


if __name__ == "__main__":
    PATH_CREDENTIALS = FILE_DIR / "credentials.txt"

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cred", type=str, default=str(PATH_CREDENTIALS),
                        help="Path to credential file containing the API key")
    parser.add_argument("--model", type=str, default=MODEL,
                        help="Anthropic model id (a Sonnet/Haiku model is cheaper for N x G calls)")
    parser.add_argument("--n", type=int, default=500, help="Number of (balanced) samples")
    parser.add_argument("--g", type=int, default=8, help="Generations per sample")
    parser.add_argument("--batch", type=int, default=16, help="Concurrent requests (workers)")
    parser.add_argument("--temperature", type=float, default=1.0,
                        help="Sampling temperature (higher -> more diverse traces)")
    parser.add_argument("--task", choices=["primal", "dual", "both"], default="both")
    parser.add_argument("--log", type=str, default=str(FILE_DIR / "sft_traces"))
    parser.add_argument("--seed", type=int, default=62)
    args = parser.parse_args()

    with open(Path(args.cred).resolve(), "r") as f:
        ANTHROPIC_API_KEY = f.readline().strip()

    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

    out_dir = Path(args.log)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== SFT trace generation ===\n"
          f"  model       : {args.model}\n"
          f"  N x G        : {args.n} x {args.g}\n"
          f"  batch        : {args.batch}\n"
          f"  temperature  : {args.temperature}\n"
          f"  task         : {args.task}\n"
          f"  out-dir      : {out_dir}\n"
          f"============================")

    df = prepare_samples(args.n, args.seed)

    if args.task in ("primal", "both"):
        generate_primal_traces(df, client, args, out_dir)
    if args.task in ("dual", "both"):
        generate_dual_traces(df, client, args, out_dir)

    print("\nAll done.")
