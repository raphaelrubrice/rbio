import re
import random
import sys
from pathlib import Path

import numpy as np
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent / "PerturbQA"))
from query_kg import load_gs, load_kg, fetch_rn_summaries, fetch_rn_string

from prompts import SYSTEM_PROMPT, THINK_BRIEF_PRIMARY, THINK_BRIEF_DUAL
from utils import mlp_classifier_inference
from generation import (GenConfig, _batched_generate, _generate_primal_batch,
                        _iter_batches, _n_batches)


def load_kg_data():
    """Load gene summaries and STRING KG once. Returns (gs, kg)."""
    gs = load_gs()
    kg = load_kg("string")
    return gs, kg


def add_dual(df, gs, kg, k=3, n_random=5):
    """Add dual task columns to the dataset DataFrame.

    Adds:
      - perturbed_gene_summary: text summary of gene_perturbed
      - gene_monitored_rn_summaries: summaries of k random STRING neighbors of gene_monitored,
        with any mention of gene_monitored replaced by [mysterious gene]
      - potential_genes: pipe-separated candidate gene list for the dual task
        (gene_monitored at a random position + n_random random genes drawn from the universe
        excluding gene_monitored, its STRING neighbors, and gene_perturbed)
    """
    perturbed_summaries, monitored_rn_summaries, potential_genes_list = [], [], []
    all_kg_genes = list(kg.keys())

    summary_cache   = {}  # gene_p -> summary string
    rn_cache        = {}  # gene_m -> anonymized rn_str
    neighbors_cache = {}  # gene_m -> set of STRING neighbors
    eligible_cache  = {}  # gene_m -> list of KG genes excluding gene_m and its neighbors
    warned          = set()

    for _, row in df.iterrows():
        gene_p = row["gene_perturbed"].upper()
        gene_m = row["gene_monitored"].upper()

        if gene_p not in summary_cache:
            summary_cache[gene_p] = gs.get(gene_p, gs.get(gene_p.lower(), "No summary available."))
        perturbed_summaries.append(summary_cache[gene_p])

        if gene_m not in rn_cache:
            rn = fetch_rn_summaries(gene_m, k=k, ref_kg=kg, mode="g",
                                    gene_summaries=gs, warned=warned)
            rn_str = (
                "\n".join(f"- {g}: {desc}" for g, desc in rn.items())
                if rn else "No neighbor summaries found."
            )
            rn_cache[gene_m] = re.sub(re.escape(gene_m), "[mysterious gene]", rn_str,
                                      flags=re.IGNORECASE)
        monitored_rn_summaries.append(rn_cache[gene_m])

        if gene_m not in neighbors_cache:
            neighbors_cache[gene_m] = (
                set(fetch_rn_string(gene_m, kg)) if gene_m in kg else set()
            )
        neighbors_m = neighbors_cache[gene_m]

        if gene_m not in eligible_cache:
            eligible_cache[gene_m] = [g for g in all_kg_genes if g not in (neighbors_m | {gene_m})]
        eligible_base = eligible_cache[gene_m]

        # gene_p exclusion handled on the small draw, avoids O(N_kg) per row
        draw = random.sample(eligible_base, min(n_random + 1, len(eligible_base)))
        pool = [g for g in draw if g != gene_p][:n_random]
        if len(pool) < n_random:
            taken = set(pool) | {gene_p}
            fill = [g for g in eligible_base if g not in taken]
            pool += random.sample(fill, min(n_random - len(pool), len(fill)))
        insert_pos = random.randint(0, len(pool))
        pool.insert(insert_pos, gene_m)
        potential_genes_list.append("|".join(pool))

    df = df.copy()
    df["perturbed_gene_summary"]      = perturbed_summaries
    df["gene_monitored_rn_summaries"] = monitored_rn_summaries
    df["potential_genes"]             = potential_genes_list
    return df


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


def create_mlp_labeled_dual_dataset_generator(dataset_df, tokenizer,
                                              upsample_minority: bool = True):
    """Same as create_mlp_labeled_dataset_generator (training/data.py) but also
    yields dual-task columns (requires add_dual() pre-processing). Used when the
    reward fn runs a second (dual) generation inside the same GRPO step.
    """
    n = len(dataset_df)
    probs = np.empty(n, dtype=np.float32)
    labels = np.empty(n, dtype=np.int64)
    for i in range(n):
        row = dataset_df.iloc[i]
        sample_data = {"system_prompt": SYSTEM_PROMPT,
                       "user_prompt": row["user_prompt"],
                       "keywords": row["keywords"]}
        probs[i] = mlp_classifier_inference(sample_data)
        labels[i] = 1 if probs[i] > 0.5 else 0

    if upsample_minority:
        yes_idx = np.where(labels == 1)[0]
        no_idx  = np.where(labels == 0)[0]
        if len(yes_idx) == 0 or len(no_idx) == 0:
            raise ValueError(
                f"Cannot balance: only one class present in MLP labels "
                f"(yes={len(yes_idx)}, no={len(no_idx)})."
            )
        majority = max(len(yes_idx), len(no_idx))
        yes_balanced = np.random.choice(yes_idx, size=majority,
                                        replace=len(yes_idx) < majority)
        no_balanced  = np.random.choice(no_idx,  size=majority,
                                        replace=len(no_idx)  < majority)
        order = np.concatenate([yes_balanced, no_balanced])
        np.random.shuffle(order)
        print(f"  balanced pool: {len(yes_idx)}→{majority} yes, "
              f"{len(no_idx)}→{majority} no, {len(order)} examples")
    else:
        order = np.arange(n)

    for i in order:
        row = dataset_df.iloc[int(i)]
        mlp_probability = float(probs[i])
        predicted_label = int(labels[i])
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT + THINK_BRIEF_PRIMARY},
            {"role": "user",   "content": row["user_prompt"]},
        ]
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=True,
        )
        yield {
            "prompt":                      prompt,
            "label":                       predicted_label,
            "classes":                     "no|yes",
            "class_confidences":           f"{1.0-mlp_probability:.3f}|{mlp_probability:.3f}",
            "keywords":                    row["keywords"],
            "task":                        row["task"],
            "system_prompt":               SYSTEM_PROMPT,
            "user_prompt":                 row["user_prompt"],
            "gene_perturbed":              row["gene_perturbed"],
            "gene_monitored":              row["gene_monitored"],
            "perturbed_gene_summary":      row["perturbed_gene_summary"],
            "gene_monitored_rn_summaries": row["gene_monitored_rn_summaries"],
            "potential_genes":             row["potential_genes"],
        }


def build_phase_b_records(train_df_dual, preds_df, tokenizer,
                          balance_pos_neg: bool = True) -> list:
    """Build Phase B dual-task records using SAVED Phase A predictions.

    Rows whose Phase A prediction was unparseable (None) are skipped; we can't
    build an honest dual prompt without a yes/no anchor.
    """
    pred_lookup = {}
    for _, p in preds_df.iterrows():
        if p["predicted_answer"] is None or (isinstance(p["predicted_answer"], float)
                                             and np.isnan(p["predicted_answer"])):
            continue
        key = (p["gene_perturbed"].upper(), p["gene_monitored"].upper())
        pred_lookup[key] = p["predicted_answer"]

    dataset_length = len(train_df_dual) * 2 if balance_pos_neg else len(train_df_dual)
    records, n_skipped = [], 0
    for i in tqdm(range(dataset_length), desc="build-phase-b", unit="row"):
        row = train_df_dual.iloc[i % len(train_df_dual)]
        key = (row["gene_perturbed"].upper(), row["gene_monitored"].upper())
        if key not in pred_lookup:
            n_skipped += 1
            continue
        answer_str = pred_lookup[key]

        sample_data = {"system_prompt": SYSTEM_PROMPT,
                       "user_prompt": row["user_prompt"],
                       "keywords": row["keywords"]}
        mlp_probability = mlp_classifier_inference(sample_data)
        predicted_label = 1 if mlp_probability > 0.5 else 0

        dual_user = build_dual_prompt(
            row["gene_perturbed"], answer_str,
            row["perturbed_gene_summary"],
            row["gene_monitored_rn_summaries"],
            row["potential_genes"],
        )
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT + THINK_BRIEF_DUAL},
            {"role": "user",   "content": dual_user},
        ]
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=True,
        )
        records.append({
            "prompt":            prompt,
            "label":             predicted_label,
            "classes":           "no|yes",
            "class_confidences": f"{1.0-mlp_probability:.3f}|{mlp_probability:.3f}",
            "gene_monitored":    row["gene_monitored"],
            "gene_perturbed":    row["gene_perturbed"],
        })
    print(f"  Phase B dataset: {len(records)} records "
          f"({n_skipped} skipped, Phase A unparseable)")
    return records


def _generate_dual_batch(model, tokenizer, rows, gen: GenConfig):
    """`rows` items must have keys: gene_perturbed, answer_str,
    perturbed_gene_summary, gene_monitored_rn_summaries, potential_genes."""
    chat_prompts = [
        tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT + THINK_BRIEF_DUAL},
             {"role": "user",   "content": build_dual_prompt(
                 r["gene_perturbed"], r["answer_str"],
                 r["perturbed_gene_summary"],
                 r["gene_monitored_rn_summaries"],
                 r["potential_genes"])}],
            tokenize=False, add_generation_prompt=True, enable_thinking=True,
        )
        for r in rows
    ]
    texts = _batched_generate(model, tokenizer, chat_prompts,
                              gen.max_new_tokens_dual, gen)
    return [re.sub(r'<tool_call>.*', '', t, flags=re.DOTALL).strip() for t in texts]


def evaluate_dual_on_holdout(model, tokenizer, eval_df, answer_parser,
                             gen: GenConfig, batch_size: int = None) -> dict:
    """Dual is an identification task: pick the mysterious gene from a candidate
    pool. Only accuracy is meaningful (+ parse_rate, same rationale as primal).

    `eval_df` is the pre-built held-out set (caller has already done .head/slice).
    Two-stage per batch: primal generate to get the model's actual yes/no for
    each row, then build the dual prompts with THOSE answers, then dual generate
    in one batch, then check whether the parsed candidate matches gene_monitored.
    """
    if batch_size is None:
        batch_size = gen.infer_batch_size
    n_total = len(eval_df)
    print(f"  Dual eval on {n_total} holdout samples (batch={batch_size})...")
    model.eval()
    user_prompts = eval_df["user_prompt"].tolist()

    n_parsed, n_correct = 0, 0
    pbar = tqdm(_iter_batches(n_total, batch_size),
                total=_n_batches(n_total, batch_size),
                desc="dual-eval", unit="batch")
    for start, end in pbar:
        # Stage 1: batched primal to derive each row's yes/no answer
        primal_completions = _generate_primal_batch(
            model, tokenizer, user_prompts[start:end], gen)
        primal_answers = answer_parser.primal_batch(
            primal_completions, user_prompts[start:end])
        dual_rows = []
        for i, primal_ans in enumerate(primal_answers):
            row = eval_df.iloc[start + i]
            dual_rows.append({
                "gene_perturbed":              row["gene_perturbed"],
                "answer_str":                  "yes" if primal_ans is True else "no",
                "perturbed_gene_summary":      row["perturbed_gene_summary"],
                "gene_monitored_rn_summaries": row["gene_monitored_rn_summaries"],
                "potential_genes":             row["potential_genes"],
            })
        # Stage 2: batched dual generation, then parse the chosen candidate
        dual_completions = _generate_dual_batch(model, tokenizer, dual_rows, gen)
        dual_questions = [build_dual_prompt(r["gene_perturbed"], r["answer_str"],
                                            r["perturbed_gene_summary"],
                                            r["gene_monitored_rn_summaries"],
                                            r["potential_genes"]) for r in dual_rows]
        candidates_list = [r["potential_genes"].split("|") for r in dual_rows]
        chosen_list = answer_parser.dual_batch(dual_completions, candidates_list,
                                               dual_questions)
        for i, chosen in enumerate(chosen_list):
            if chosen is None:
                continue
            n_parsed += 1
            if chosen == eval_df.iloc[start + i]["gene_monitored"].upper():
                n_correct += 1
    model.train()

    return {
        "accuracy":   (n_correct / n_parsed) if n_parsed else 0.0,
        "parse_rate": (n_parsed / n_total)   if n_total  else 0.0,
    }


if __name__ == "__main__":
    import pandas as pd

    repo_root = Path(__file__).parent.parent
    csv_path = repo_root / "data" / "k562-train-v0.3.0.csv"

    print("Loading data...")
    gs, kg = load_kg_data()
    df_raw = pd.read_csv(csv_path).head(20)
    df = add_dual(df_raw, gs, kg)

    failures = []
    for i, row in df.iterrows():
        gene_m = row["gene_monitored"].upper()
        gene_p = row["gene_perturbed"].upper()
        candidates = row["potential_genes"].split("|")
        rn_text = row["gene_monitored_rn_summaries"]

        neighbors_m = set(fetch_rn_string(gene_m, kg)) if gene_m in kg else set()

        if candidates.count(gene_m) != 1:
            failures.append(f"Row {i}: gene_monitored '{gene_m}' count={candidates.count(gene_m)}")

        bad = [c for c in candidates if c != gene_m and c in neighbors_m]
        if bad:
            failures.append(f"Row {i}: neighbors in candidates: {bad}")

        if gene_p in candidates:
            failures.append(f"Row {i}: gene_perturbed '{gene_p}' found in candidates")

        if re.search(re.escape(gene_m), rn_text, flags=re.IGNORECASE):
            failures.append(f"Row {i}: '{gene_m}' found literally in rn_summaries")

        if not row["perturbed_gene_summary"] or row["perturbed_gene_summary"] == "No summary available.":
            failures.append(f"Row {i}: perturbed_gene_summary is empty or missing")

    sample = df.iloc[0]
    prompt = build_dual_prompt(
        sample["gene_perturbed"], "yes",
        sample["perturbed_gene_summary"],
        sample["gene_monitored_rn_summaries"],
        sample["potential_genes"],
    )
    if "here is a summary of" not in prompt:
        failures.append("build_dual_prompt missing 'here is a summary of' block")

    if failures:
        print(f"FAILED ({len(failures)} issue(s)):")
        for f in failures:
            print(f"  - {f}")
    else:
        print(f"All checks passed on {len(df)} rows.")
