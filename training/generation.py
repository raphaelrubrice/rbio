"""Batched generation, held-out evaluation, and the Phase-A prediction bridge.

Extracted from rbio_dual.py so the generation/eval helpers live in the training
package. Sampling parameters are passed in via a `GenConfig` rather than read
from module globals. Answer extraction is delegated to a parser object
(see training/parsing.py) passed by the caller.
"""

from dataclasses import dataclass
from typing import List

import torch
from tqdm.auto import tqdm

from prompts import SYSTEM_PROMPT, THINK_BRIEF_PRIMARY


@dataclass
class GenConfig:
    """Generation/sampling budget shared by eval and the Phase-A bridge.

    Mirrors the run-config knobs in rbio_dual.py (built once from `args`).
    """
    temperature: float
    top_p: float
    top_k: int
    max_new_tokens_primal: int
    max_new_tokens_dual: int
    infer_batch_size: int


def _generation_kwargs(model, max_new_tokens: int, gen: GenConfig):
    return dict(
        do_sample=True,
        temperature=gen.temperature,
        top_p=gen.top_p,
        top_k=gen.top_k,
        max_new_tokens=max_new_tokens,
        eos_token_id=model.generation_config.eos_token_id,
        pad_token_id=model.generation_config.pad_token_id,
    )


def _batched_generate(model, tokenizer, chat_prompts: List[str],
                      max_new_tokens: int, gen: GenConfig) -> List[str]:
    """Tokenize a batch of chat prompts (left-padded), generate, and decode only
    the new tokens. Returns one completion string per prompt."""
    tokenizer.padding_side = "left"
    enc = tokenizer(chat_prompts, return_tensors="pt",
                    padding=True, truncation=True).to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, **_generation_kwargs(model, max_new_tokens, gen))
    return tokenizer.batch_decode(out[:, enc["input_ids"].shape[1]:],
                                  skip_special_tokens=True)


def _generate_primal_batch(model, tokenizer, user_prompts: List[str],
                           gen: GenConfig) -> List[str]:
    chat_prompts = [
        tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT + THINK_BRIEF_PRIMARY},
             {"role": "user",   "content": u}],
            tokenize=False, add_generation_prompt=True, enable_thinking=True,
        )
        for u in user_prompts
    ]
    return _batched_generate(model, tokenizer, chat_prompts,
                             gen.max_new_tokens_primal, gen)


def _iter_batches(n_total: int, batch_size: int):
    """Yield (start, end) index pairs."""
    for start in range(0, n_total, batch_size):
        yield start, min(start + batch_size, n_total)


def _n_batches(n_total: int, batch_size: int) -> int:
    return (n_total + batch_size - 1) // batch_size


def evaluate_primal_on_holdout(model, tokenizer, eval_df, answer_parser,
                               gen: GenConfig, batch_size: int = None) -> dict:
    """Binary-classification metrics on parsed samples + parse_rate.

    `eval_df` is the pre-built held-out set (caller has already done .head/slice).
    Positive class = "yes" (1). Unparseable completions (answer is None) are
    tracked via parse_rate, NOT coerced to "no"; coercion would inflate the
    accuracy of a model that fails to format.
    """
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
    if batch_size is None:
        batch_size = gen.infer_batch_size
    n_total = len(eval_df)
    print(f"  Primal eval on {n_total} holdout samples (batch={batch_size})...")
    model.eval()
    user_prompts = eval_df["user_prompt"].tolist()

    y_true, y_pred = [], []
    pbar = tqdm(_iter_batches(n_total, batch_size),
                total=_n_batches(n_total, batch_size),
                desc="primal-eval", unit="batch")
    for start, end in pbar:
        completions = _generate_primal_batch(model, tokenizer, user_prompts[start:end], gen)
        answers = answer_parser.primal_batch(completions, user_prompts[start:end])
        for i, predicted in enumerate(answers):
            if predicted is None:
                continue
            y_pred.append(1 if predicted else 0)
            true_str = eval_df.iloc[start + i]["classes"].split("|")[eval_df.iloc[start + i]["label"]]
            y_true.append(1 if true_str.lower() == "yes" else 0)
    model.train()

    n_parsed = len(y_true)
    parse_rate = n_parsed / n_total if n_total else 0.0
    if n_parsed == 0:
        return {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0,
                "parse_rate": parse_rate}
    return {
        "accuracy":   accuracy_score(y_true, y_pred),
        "precision":  precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "recall":     recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        "f1":         f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        "parse_rate": parse_rate,
    }


def generate_phase_a_predictions(model, tokenizer, df, answer_parser,
                                 gen: GenConfig, batch_size: int = None):
    """Run primal inference on every row of `df` in batches. Returns DataFrame
    with columns [gene_perturbed, gene_monitored, predicted_answer] where
    predicted_answer in {"yes", "no", None}. None means Phase A couldn't commit;
    those rows get skipped by build_phase_b_records.
    """
    import pandas as pd
    if batch_size is None:
        batch_size = gen.infer_batch_size
    n_total = len(df)
    print(f"  Phase A bridge: predicting on {n_total} training rows (batch={batch_size})...")
    model.eval()
    user_prompts = df["user_prompt"].tolist()
    perturbed    = df["gene_perturbed"].tolist()
    monitored    = df["gene_monitored"].tolist()
    preds = []
    n_none = 0

    pbar = tqdm(_iter_batches(n_total, batch_size),
                total=_n_batches(n_total, batch_size),
                desc="bridge", unit="batch")
    for start, end in pbar:
        completions = _generate_primal_batch(model, tokenizer, user_prompts[start:end], gen)
        for ans in answer_parser.primal_batch(completions, user_prompts[start:end]):
            if ans is True:
                preds.append("yes")
            elif ans is False:
                preds.append("no")
            else:
                preds.append(None); n_none += 1
    model.train()

    print(f"  Phase A bridge: {n_none}/{n_total} unparseable rows "
          f"(will be skipped in Phase B)")
    return pd.DataFrame({
        "gene_perturbed":   perturbed,
        "gene_monitored":   monitored,
        "predicted_answer": preds,
    })
