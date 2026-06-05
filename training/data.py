"""Dataset loading + the MLP-labeled primal dataset generator.

Extracted from rbio_dual.py. Soft labels come from utils.mlp_classifier_inference,
which uses the global classifier state set by utils.load_mlp_classifier (the caller
must call load_mlp_classifier before consuming the generator).
"""

from typing import List

import numpy as np
import pandas as pd

from prompts import SYSTEM_PROMPT, THINK_BRIEF_PRIMARY
from utils import mlp_classifier_inference


def load_and_prepare_dataset(dataset_paths: List[str]) -> pd.DataFrame:
    if len(dataset_paths) == 1:
        df = pd.read_csv(dataset_paths[0])
    else:
        df = pd.concat([pd.read_csv(p) for p in dataset_paths], ignore_index=True)
    print(f"Loaded dataset with {len(df)} rows")
    return df


def create_mlp_labeled_dataset_generator(dataset_df: pd.DataFrame, tokenizer,
                                         upsample_minority: bool = True):
    """Yield primal-task training examples labeled on-the-fly by the MLP.

    When `upsample_minority=True`, the minority class is oversampled with
    replacement to match the majority class count, giving an exact 1:1 balance
    in the yielded stream. MLP inference runs once per unique row.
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
            "prompt":            prompt,
            "label":             predicted_label,
            "classes":           "no|yes",
            "class_confidences": f"{1.0-mlp_probability:.3f}|{mlp_probability:.3f}",
            "keywords":          row["keywords"],
            "task":              row["task"],
            "system_prompt":     SYSTEM_PROMPT,
            "user_prompt":       row["user_prompt"],
        }
