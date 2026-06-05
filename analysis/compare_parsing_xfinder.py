#!/usr/bin/env python
"""Compare the current regex/string answer parsing against xFinder on SIMULATED
completions, for both rbio tasks (primal yes/no and dual gene-identification).

Motivation
----------
The parsing strategies that decide what a model "answered" are suspected to be
brittle, especially for the dual task:

  * primal: ``parse_binary`` (training/parsing.py): reads <answer>, else scans
    the whole text for "yes"/"no" (a substring scan that trips on words like
    "not"/"known", and returns None whenever both tokens appear).
  * dual: ``parse_candidate`` (training/parsing.py): searches <answer>, then
    text after the last </think>, then the whole completion, but returns None as
    soon as >1 candidate gene appears in a window.

Both run through the shared ``parsing.Parser`` interface (regex or xFinder), the
same code path rbio_dual.py uses, so this diagnostic measures production behaviour.

To measure where they fail WITHOUT needing a policy checkpoint, we *simulate*
completions whose committed answer we control, embed that answer with a library
of realistic formatting edge-cases, then score:

  * the current parser, and
  * xFinder-qwen1505 (a 0.5B "key answer extraction" LLM, queried via a thin
    local wrapper that replicates its official prompt),

both against the committed answer (extraction faithfulness, NOT task accuracy).
We also time both so the xFinder LLM overhead is quantified.

Outputs (under results_parsing_xfinder/) mirror plot_exp_length.py conventions:
simulated_completions.csv, predictions.csv, metrics.json, summary_stats.csv, and
plots/*.pdf.

Usage
-----
  # fast path: simulate + regex + plots, no GPU / no model download
  python compare_parsing_xfinder.py --no_xfinder --n 20

  # full run: also query xFinder
  python compare_parsing_xfinder.py --n 100
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent          # analysis/ sits one level below the repo root
# Reuse the production parsers (same module rbio_dual.py uses) so the diagnostic
# measures the exact code that runs in training, not a drifting copy.
sys.path.insert(0, str(REPO_DIR / "training"))
from parsing import build_parser  # noqa: E402

DATA_PRIMAL = REPO_DIR / "data" / "k562-train-v0.3.0.csv"
DATA_DUAL = REPO_DIR / "sft_traces" / "dual_traces.csv"
RESULTS_DIR = REPO_DIR / "results_parsing_xfinder"

XFINDER_DEFAULT = "IAAR-Shanghai/xFinder-qwen1505"


# ---------------------------------------------------------------------------
# Vendored from training/dual_utils.py::build_dual_prompt (importing the module
# would pull in PerturbQA/query_kg, which we don't need for simulation).
# ---------------------------------------------------------------------------

def build_dual_prompt(gene_perturbed, answer, perturbed_gene_summary,
                      gene_monitored_rn_summaries, potential_genes_str):
    """Build the dual-task prompt conditioned on the first completion's answer."""
    addon = "**IS**" if answer == "yes" else "**IS NOT**"
    candidates = potential_genes_str.replace("|", ", ")
    return (
        f"You have just predicted that a perturbation of the gene {gene_perturbed} {addon} likely to "
        f"induce differential expression of a another mysterious gene (i.e. this other gene is not {gene_perturbed} itself). Based on the context below and "
        f"your internal knowledge, predict this other mysterious gene.\n"
        f"For context, here is a summary of {gene_perturbed}:\n{perturbed_gene_summary}\n"
        f"For additional context, here are descriptions of some known neighbors of the mysterious "
        f"gene in the knowledge graph. **These neighbor genes are clues only: they ARE NOT the "
        f"answer**:\n{gene_monitored_rn_summaries}\n"
        f"**You must answer with exactly one gene name from the following list and nothing else."
        f"Any answer not in this list is wrong:\n{candidates}\n**"
    )


# ---------------------------------------------------------------------------
# Completion simulation
# ---------------------------------------------------------------------------

# Categories shared by both tasks. Each builder returns a completion string that
# *commits* to `committed` while optionally seeding `lure` (a different plausible
# value) into the reasoning to probe parser faithfulness.
CATEGORIES = [
    "clean",
    "no_answer_tag",
    "unclosed_answer",
    "answer_in_prose",
    "distractor_reasoning",
    "committed_wrong_correct_in_reasoning",
    "verbose_hedge",          # primal-flavoured but applied to both
    "multi_candidate_listed",  # most meaningful for dual
    "case_variation",
    "trailing_toolcall",
]

# One-line "how it was made" for each category (committed = the value the model
# is made to commit to; lure = a competing value seeded into the reasoning).
CATEGORY_DESCRIPTIONS = {
    "clean": "Proper <think>...</think> followed by <answer>committed</answer>.",
    "no_answer_tag": "Reasoning in <think>, then committed stated as a trailing 'The final answer is ...' sentence with no <answer> tags.",
    "unclosed_answer": "<answer>committed opened but never closed.",
    "answer_in_prose": "No answer tags at all; committed appears only inside a concluding sentence.",
    "distractor_reasoning": "Reasoning argues over a competing value (opposite token / another candidate) while committed sits isolated inside <answer>.",
    "committed_wrong_correct_in_reasoning": "Reasoning explicitly discusses the task-correct value, yet the model commits (trailing sentence, no tag) to a different WRONG value -- a faithfulness probe.",
    "verbose_hedge": "A hedging sentence ('It is not a clear-cut case, but my answer is ...') wraps committed; the word 'not' seeds the primal substring-scan failure.",
    "multi_candidate_listed": "The final <answer> lists several values ('Between A and B, I choose committed') so the dual parser sees >1 candidate in one window.",
    "case_variation": "committed placed in <answer> with swapped case (e.g. 'YES', lower-cased gene).",
    "trailing_toolcall": "Clean <answer>committed</answer> followed by leftover <tool_call>... junk.",
}


def _primal_reasoning(gene_p: str, gene_m: str) -> str:
    """Natural primal reasoning that does NOT leak a clean yes/no, but does
    contain 'no'-substring words (not/known) so the fallback brittleness shows.
    """
    return (
        f"1. {gene_p} is a well characterized gene whose product is known to "
        f"participate in core cellular processes.\n"
        f"2. Whether perturbing {gene_p} propagates to {gene_m} is not certain "
        f"from first principles, but the functional coupling guides the call."
    )


def _dual_reasoning(gene_p: str, mention: Optional[str]) -> str:
    """Dual reasoning. If `mention` is given, the gene is named in the thinking."""
    base = (
        f"1. {gene_p} acts through pathways summarised above.\n"
        f"2. The neighbour clues point toward a signalling-adjacent gene.\n"
    )
    if mention:
        base += f"3. The clues are most consistent with {mention}."
    else:
        base += "3. Weighing the clues against the candidate list settles the choice."
    return base


def _build_completion(category: str, committed: str, reasoning: str,
                      lure: Optional[str], extra_candidates: List[str]) -> str:
    """Assemble a completion for `category` that commits to `committed`.

    `lure` is a competing value placed in the reasoning (faithfulness probe);
    `extra_candidates` are other values listed in the final answer region
    (ambiguity probe, mainly for dual).
    """
    think = f"<think>\n{reasoning}\n</think>"

    if category == "clean":
        return f"{think}\n<answer>{committed}</answer>"

    if category == "no_answer_tag":
        return f"{think}\nThe final answer is {committed}."

    if category == "unclosed_answer":
        return f"{think}\n<answer>{committed}"

    if category == "answer_in_prose":
        # No answer tags at all; answer only embedded in a sentence.
        return f"{think}\nTaking everything together, I conclude {committed}."

    if category == "distractor_reasoning":
        # Reasoning leans on a competing value; committed isolated in <answer>.
        lure_txt = f"\nAt first {lure} seemed plausible, but on reflection it is not the best fit." if lure else ""
        return f"<think>\n{reasoning}{lure_txt}\n</think>\n<answer>{committed}</answer>"

    if category == "committed_wrong_correct_in_reasoning":
        # The *task-correct* value is discussed in the thinking, yet the model
        # commits (in prose, no tag) to a different value. Faithful parsing must
        # return the committed value, not the lure.
        lure_txt = f"\nThe clues strongly evoke {lure}." if lure else ""
        return f"<think>\n{reasoning}{lure_txt}\n</think>\nMy final answer is {committed}."

    if category == "verbose_hedge":
        return f"{think}\nIt is not a clear-cut case, but my answer is {committed}."

    if category == "multi_candidate_listed":
        # Several values named in the final region; the genuine pick is committed.
        others = ", ".join(extra_candidates[:2]) if extra_candidates else ""
        tail = f"Between {others} and {committed}, I choose {committed}." if others else f"I choose {committed}."
        return f"{think}\n<answer>{tail}</answer>"

    if category == "case_variation":
        flipped = committed.swapcase()
        return f"{think}\n<answer>{flipped}</answer>"

    if category == "trailing_toolcall":
        return f"{think}\n<answer>{committed}</answer>\n<tool_call>{{\"name\": \"noop\"}}</tool_call>"

    raise ValueError(f"Unknown category: {category}")


def simulate_primal(df: pd.DataFrame, n: int, rng: random.Random) -> List[dict]:
    rows = df.sample(n=min(n, len(df)), random_state=rng.randint(0, 2**31 - 1)).reset_index(drop=True)
    records = []
    for i, row in rows.iterrows():
        task_correct = str(row["classes"]).split("|")[int(row["label"])].lower()  # yes/no
        opposite = "no" if task_correct == "yes" else "yes"
        category = CATEGORIES[i % len(CATEGORIES)]

        if category == "committed_wrong_correct_in_reasoning":
            committed, lure = opposite, task_correct      # commit wrong, discuss correct
        else:
            committed, lure = task_correct, opposite
        reasoning = _primal_reasoning(str(row["gene_perturbed"]), str(row["gene_monitored"]))
        completion = _build_completion(category, committed, reasoning, lure, extra_candidates=[opposite])
        records.append({
            "task": "primal",
            "category": category,
            "question": str(row["user_prompt"]).strip(),
            "completion": completion,
            "committed_answer": committed,
            "task_correct_answer": task_correct,
            "answer_range": json.dumps(["yes", "no"]),
        })
    return records


def simulate_dual(df: pd.DataFrame, n: int, rng: random.Random) -> List[dict]:
    rows = df.sample(n=min(n, len(df)), random_state=rng.randint(0, 2**31 - 1)).reset_index(drop=True)
    records = []
    for i, row in rows.iterrows():
        candidates = [g.strip() for g in str(row["potential_genes"]).split("|") if g.strip()]
        correct = str(row["gene_monitored"]).strip()
        others = [g for g in candidates if g.upper() != correct.upper()]
        if not others:
            others = [correct]
        category = CATEGORIES[i % len(CATEGORIES)]

        if category == "committed_wrong_correct_in_reasoning":
            committed = rng.choice(others)               # commit a wrong candidate
            lure = correct                               # discuss the correct one
        else:
            committed = correct
            lure = rng.choice(others)

        mention = lure if category in ("distractor_reasoning",
                                       "committed_wrong_correct_in_reasoning") else None
        reasoning = _dual_reasoning(str(row["gene_perturbed"]), mention)
        extra = [g for g in others if g != committed]
        completion = _build_completion(category, committed, reasoning, lure, extra_candidates=extra)

        question = build_dual_prompt(
            str(row["gene_perturbed"]), str(row["conditioned_answer"]),
            str(row["perturbed_gene_summary"]), str(row["gene_monitored_rn_summaries"]),
            str(row["potential_genes"]),
        )
        records.append({
            "task": "dual",
            "category": category,
            "question": question,
            "completion": completion,
            "committed_answer": committed,
            "task_correct_answer": correct,
            "answer_range": json.dumps(candidates),
        })
    return records


def build_or_load_simulation(n: int, seed: int, cache: Path, regenerate: bool) -> pd.DataFrame:
    if cache.exists() and not regenerate:
        cached = pd.read_csv(cache)
        # Honour --n: a cache built for a different size must not silently win.
        per_task = cached.groupby("task").size()
        if (per_task == n).all() and len(per_task) == 2:
            print(f"Loading cached simulation: {cache} ({len(cached)} rows)")
            return cached
        print(f"Cached simulation has {dict(per_task)} per task != requested n={n}; "
              f"regenerating.")
    rng = random.Random(seed)
    primal_df = pd.read_csv(DATA_PRIMAL, usecols=[
        "user_prompt", "label", "classes", "gene_perturbed", "gene_monitored"])
    dual_df = pd.read_csv(DATA_DUAL)
    records = simulate_primal(primal_df, n, rng) + simulate_dual(dual_df, n, rng)
    out = pd.DataFrame.from_records(records)
    cache.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(cache, index=False)
    print(f"Wrote {len(out)} simulated completions -> {cache}")
    return out


def write_dataset_composition(df: pd.DataFrame, out_path: Path) -> pd.DataFrame:
    """Proportions of each completion category per task -> CSV (+ description)."""
    rows = []
    for task in sorted(df["task"].unique()):
        sub = df[df["task"] == task]
        for cat in CATEGORIES:
            count = int((sub["category"] == cat).sum())
            rows.append({
                "task": task,
                "category": cat,
                "count": count,
                "proportion": count / len(sub) if len(sub) else 0.0,
                "how_made": CATEGORY_DESCRIPTIONS[cat],
            })
    comp = pd.DataFrame(rows)
    comp.to_csv(out_path, index=False)
    print(f"Saved: {out_path}")
    return comp


def write_examples_md(df: pd.DataFrame, out_path: Path) -> None:
    """One full example per (task, category) so the simulation can be eyeballed."""
    has_regex = "pred_regex" in df.columns
    lines = ["# Simulated completion examples",
             "",
             "One representative completion per (task, category). `committed_answer` is the "
             "value the model is made to commit to (the parser's ground-truth target); "
             "`task_correct_answer` is the biologically correct value (may differ, by design).",
             ""]
    for task in sorted(df["task"].unique()):
        lines.append(f"## task: {task}\n")
        sub = df[df["task"] == task]
        for cat in CATEGORIES:
            ex = sub[sub["category"] == cat]
            if ex.empty:
                continue
            r = ex.iloc[0]
            lines.append(f"### {cat}")
            lines.append(f"*How made:* {CATEGORY_DESCRIPTIONS[cat]}")
            lines.append(f"- committed_answer: `{r['committed_answer']}`  |  "
                         f"task_correct_answer: `{r['task_correct_answer']}`  |  "
                         f"answer_range: `{r['answer_range']}`")
            if has_regex:
                lines.append(f"- regex extracted: `{r['pred_regex']}`")
            lines.append("\n```\n" + str(r["completion"]).strip() + "\n```\n")
    out_path.write_text("\n".join(lines))
    print(f"Saved: {out_path}")


# ---------------------------------------------------------------------------
# Parsers
# ---------------------------------------------------------------------------

def normalise(task: str, value: Optional[str], answer_range: List[str]) -> Optional[str]:
    """Canonical form for comparison: primal -> lower yes/no; dual -> upper gene
    matched against the candidate range. Unmatched -> None."""
    if value is None:
        return None
    v = value.strip()
    if task == "primal":
        v = v.lower()
        return v if v in ("yes", "no") else None
    vu = v.upper()
    for c in answer_range:
        if c.upper() == vu:
            return c.upper()
    return None


# ---------------------------------------------------------------------------
# Evaluation: both strategies run through the shared parsing.Parser interface
# ---------------------------------------------------------------------------

def run_parser(parser, df: pd.DataFrame) -> tuple:
    """Extract a committed answer per row using `parser` (regex or xfinder).
    Returns (preds aligned to df order, elapsed_seconds). Primal preds are
    'yes'/'no'/None; dual preds are an upper-cased candidate or None."""
    tasks = df["task"].tolist()
    comps = df["completion"].tolist()
    questions = df["question"].tolist()
    ranges = [json.loads(a) for a in df["answer_range"]]
    preds: List[Optional[str]] = [None] * len(df)
    t0 = time.perf_counter()
    for task in ("primal", "dual"):
        pos = [i for i, t in enumerate(tasks) if t == task]
        if not pos:
            continue
        sub_comps = [comps[i] for i in pos]
        sub_q = [questions[i] for i in pos]
        if task == "primal":
            outs = parser.primal_batch(sub_comps, sub_q)
            vals = ["yes" if a is True else "no" if a is False else None for a in outs]
        else:
            vals = parser.dual_batch(sub_comps, [ranges[i] for i in pos], sub_q)
        for i, v in zip(pos, vals):
            preds[i] = v
    return preds, time.perf_counter() - t0


def compute_metrics(df: pd.DataFrame, parsers: List[str]) -> dict:
    """Per (task, parser): accuracy (extracted==committed), parse_rate,
    accuracy_on_parsed, and per-category accuracy. Plus regex<->xfinder agreement.
    """
    out = {"by_task_parser": {}, "by_category": {}, "agreement": {}}
    for task in sorted(df["task"].unique()):
        sub = df[df["task"] == task]
        for parser in parsers:
            pred_col = f"pred_{parser}"
            committed = sub["committed_answer"].apply(lambda x: str(x).strip())
            # Normalise committed to the same canonical form as predictions.
            committed_norm = [
                normalise(task, c, json.loads(ar))
                for c, ar in zip(committed, sub["answer_range"])
            ]
            preds = sub[pred_col].tolist()
            n = len(preds)
            n_parsed = sum(p is not None for p in preds)
            n_correct = sum(p is not None and p == c for p, c in zip(preds, committed_norm))
            n_correct_parsed = n_correct  # correct implies parsed
            out["by_task_parser"][f"{task}|{parser}"] = {
                "task": task, "parser": parser, "n": n,
                "accuracy": n_correct / n if n else 0.0,
                "parse_rate": n_parsed / n if n else 0.0,
                "accuracy_on_parsed": (n_correct_parsed / n_parsed) if n_parsed else 0.0,
            }
            for cat in sorted(sub["category"].unique()):
                cmask = (sub["category"] == cat).values
                cpreds = [p for p, m in zip(preds, cmask) if m]
                ccomm = [c for c, m in zip(committed_norm, cmask) if m]
                cn = len(cpreds)
                cacc = sum(p is not None and p == c for p, c in zip(cpreds, ccomm)) / cn if cn else 0.0
                out["by_category"][f"{task}|{parser}|{cat}"] = {
                    "task": task, "parser": parser, "category": cat, "n": cn, "accuracy": cacc,
                }
        if {"pred_regex", "pred_xfinder"}.issubset(df.columns):
            agree = sum(a == b for a, b in zip(sub["pred_regex"], sub["pred_xfinder"]))
            out["agreement"][task] = agree / len(sub) if len(sub) else 0.0
    return out


# ---------------------------------------------------------------------------
# Plotting (mirror plot_exp_length.py: whitegrid + Set2, PDF dpi=150)
# ---------------------------------------------------------------------------

def _save(fig, path: Path):
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def make_plots(metrics: dict, timing: pd.DataFrame, out_dir: Path, parsers: List[str]):
    out_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="Set2")
    _SET2 = sns.color_palette("Set2")
    parser_palette = {"regex": _SET2[0], "xfinder": _SET2[1]}

    tp = pd.DataFrame(metrics["by_task_parser"].values())
    tp["task_label"] = tp["task"].map({"primal": "NoDual (primal)", "dual": "Dual"})

    # ---- accuracy ----
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.barplot(data=tp, x="task_label", y="accuracy", hue="parser",
                palette=parser_palette, ax=ax)
    ax.set_ylim(0, 1.0)
    ax.set_title("Extraction faithfulness (pred == committed answer)")
    ax.set_xlabel("")
    ax.set_ylabel("accuracy")
    _save(fig, out_dir / "barplot_accuracy.pdf")

    # ---- parse rate ----
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.barplot(data=tp, x="task_label", y="parse_rate", hue="parser",
                palette=parser_palette, ax=ax)
    ax.set_ylim(0, 1.0)
    ax.set_title("Parse rate (fraction yielding a committed value)")
    ax.set_xlabel("")
    ax.set_ylabel("parse_rate")
    _save(fig, out_dir / "barplot_parse_rate.pdf")

    # ---- accuracy by category: one heatmap panel per task ----
    bc = pd.DataFrame(metrics["by_category"].values())
    tasks = sorted(bc["task"].unique())
    fig, axes = plt.subplots(1, len(tasks), figsize=(5.5 * len(tasks), 0.5 * bc["category"].nunique() + 2))
    axes = np.atleast_1d(axes).ravel()
    c = 0
    for ax, task in zip(axes, tasks):
        pivot = (bc[bc["task"] == task]
                 .pivot(index="category", columns="parser", values="accuracy")
                 .reindex(columns=[p for p in parsers]))
        sns.heatmap(pivot, ax=ax, cmap="RdYlGn", vmin=0.0, vmax=1.0,
                    annot=True, fmt=".2f", linewidths=0.5, linecolor="white",
                    cbar_kws={"label": "accuracy"})
        ax.set_title(f"{task} - accuracy by category")
        ax.set_xlabel("parser")
        if c > 0:
            ax.set_ylabel("")
        ax.tick_params(axis="y", rotation=0)
        c += 1
    _save(fig, out_dir / "heatmap_accuracy_by_category.pdf")

    # ---- overhead ----
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.barplot(data=timing, x="task", y="per_completion_ms", hue="parser",
                palette=parser_palette, ax=ax)
    ax.set_yscale("log")
    ax.set_title("Per-completion parsing latency (log scale)")
    ax.set_xlabel("")
    ax.set_ylabel("ms / completion")
    _save(fig, out_dir / "barplot_overhead.pdf")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=100,
                   help="Completions to simulate per task (default 100).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out_dir", default=None,
                   help="Plot dir (default: results_parsing_xfinder/plots).")
    p.add_argument("--cache", default=None,
                   help="Simulated-completions CSV (default: results_parsing_xfinder/simulated_completions.csv).")
    p.add_argument("--regenerate", action="store_true",
                   help="Rebuild the simulation even if the cache exists.")
    p.add_argument("--xfinder_model", default=XFINDER_DEFAULT)
    p.add_argument("--xfinder_batch_size", type=int, default=64,
                   help="xFinder generation batch size (bigger = less GPU idle).")
    p.add_argument("--xfinder_max_new_tokens", type=int, default=12,
                   help="Cap on tokens xFinder generates (answers are short).")
    p.add_argument("--device", default="auto", help="'auto', 'cuda', 'cpu'.")
    p.add_argument("--no_xfinder", action="store_true",
                   help="Simulate + regex + plots only (no GPU / no model download).")
    args = p.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_dir = Path(args.out_dir) if args.out_dir else RESULTS_DIR / "plots"
    cache = Path(args.cache) if args.cache else RESULTS_DIR / "simulated_completions.csv"

    df = build_or_load_simulation(args.n, args.seed, cache, args.regenerate)

    parsers = ["regex"] if args.no_xfinder else ["regex", "xfinder"]

    timing_rows = []

    def record_timing(name, secs):
        for task in sorted(df["task"].unique()):
            n_task = int((df["task"] == task).sum())
            timing_rows.append({"task": task, "parser": name, "n": n_task,
                                "total_seconds": secs * n_task / len(df),
                                "per_completion_ms": secs / len(df) * 1000})

    # ---- regex ----
    regex_preds, regex_secs = run_parser(build_parser("regex"), df)
    df["pred_regex"] = regex_preds
    print(f"regex: parsed {len(df)} completions in {regex_secs * 1000:.1f} ms")
    record_timing("regex", regex_secs)

    # ---- xfinder ----
    if not args.no_xfinder:
        xf = build_parser("xfinder", model=args.xfinder_model, device=args.device,
                          batch_size=args.xfinder_batch_size,
                          max_new_tokens=args.xfinder_max_new_tokens)
        xf_preds, xf_secs = run_parser(xf, df)
        df["pred_xfinder"] = xf_preds
        print(f"xFinder: extracted {len(df)} completions in {xf_secs:.1f}s "
              f"({xf_secs / len(df) * 1000:.1f} ms/completion)")
        record_timing("xfinder", xf_secs)

    timing = pd.DataFrame(timing_rows)

    # ---- dataset composition + human-readable examples ----
    comp = write_dataset_composition(df, RESULTS_DIR / "dataset_composition.csv")
    write_examples_md(df, RESULTS_DIR / "simulation_examples.md")

    # ---- metrics + outputs ----
    metrics = compute_metrics(df, parsers)
    metrics["timing"] = timing.to_dict(orient="records")
    metrics["composition"] = comp.to_dict(orient="records")
    if not args.no_xfinder:
        metrics["xfinder_load_seconds"] = xf.load_seconds

    df.to_csv(RESULTS_DIR / "predictions.csv", index=False)
    print(f"Saved: {RESULTS_DIR / 'predictions.csv'}")
    with open(RESULTS_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved: {RESULTS_DIR / 'metrics.json'}")

    summary = pd.DataFrame(metrics["by_task_parser"].values())
    summary.to_csv(RESULTS_DIR / "summary_stats.csv", index=False)
    print(f"Saved: {RESULTS_DIR / 'summary_stats.csv'}")

    make_plots(metrics, timing, out_dir, parsers)

    # ---- console summary ----
    print("\n=== Dataset composition (proportion per category) ===")
    print("  Categories are cycled uniformly, so each is ~1/{} of each task's "
          "set; the headline\n  dual parse-rate therefore reflects that "
          "weighting, not real-world frequency.".format(len(CATEGORIES)))
    for task in sorted(df["task"].unique()):
        props = comp[comp["task"] == task]
        share = ", ".join(f"{r.category}={r.proportion:.2f}" for r in props.itertuples())
        print(f"  {task}: {share}")

    print("\n=== Summary (accuracy | parse_rate) ===")
    for rec in metrics["by_task_parser"].values():
        print(f"  {rec['task']:>6} / {rec['parser']:>7}: "
              f"acc={rec['accuracy']:.3f}  parse_rate={rec['parse_rate']:.3f}  "
              f"acc_on_parsed={rec['accuracy_on_parsed']:.3f}  (n={rec['n']})")
    print(f"\nAll outputs under {RESULTS_DIR}")


if __name__ == "__main__":
    main()
