#!/usr/bin/env python
"""Diagnose mode-collapse hypotheses for rbio_dual.

Tests:
  (1) length_bonus_from_think shape: does a 30-token think outscore
      a 200-token think and the stated target (224)?
  (2) reward_answer_against_label class asymmetry: under the 50/50
      upsampled stream, does an "always-no" policy earn more answer
      reward on average than "always-yes"?
"""
import os
import sys
from pathlib import Path

PATH = Path(__file__).resolve().parent.parent   # analysis/ -> repo root
sys.path.insert(0, str(PATH / "training"))

import math
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# (1) length_bonus shape
# ---------------------------------------------------------------------------
from rewards import length_bonus_from_think  as lb

PRIMAL_TARGET = 224
DUAL_TARGET   = 384
LENGTH_WEIGHT = 0.35

print("=" * 70)
print("(1) length_bonus_from_think shape")
print("=" * 70)
print(f"  formula: exp(-n_tokens / target_tokens)")
print(f"  primal target = {PRIMAL_TARGET}, dual target = {DUAL_TARGET}\n")

# Use a closed-form check (count_tokens_in_think needs a tokenizer); the
# formula is the only thing we care about for the shape diagnosis.
def lb(n, target):
    if n == 0:
        return 0.0
    target = max(target, 1)
    if n <= target:
        return math.exp(-1 * (target - n) / target)
    return math.exp(-2 * (n - target) / target)


ns = [1, 10, 30, 50, 100, 150, 200, 224, 300, 357, 500]
print(f"  {'n_tokens':>10}  {'primal bonus':>14}  {'dual bonus':>14}  "
      f"{'primal × 0.35':>16}")
for n in ns:
    bp = lb(n, PRIMAL_TARGET)
    bd = lb(n, DUAL_TARGET)
    print(f"  {n:>10}  {bp:>14.3f}  {bd:>14.3f}  {bp*LENGTH_WEIGHT:>16.3f}")

bp30  = lb(30,  PRIMAL_TARGET)
bp200 = lb(200, PRIMAL_TARGET)
bp224 = lb(224, PRIMAL_TARGET)
bp357 = lb(357, PRIMAL_TARGET)
print(f"\n  ratio bonus(30) / bonus(224 [target]) = {bp30 / bp224:.2f}×")
print(f"  ratio bonus(30) / bonus(357 [initial avg]) = {bp30 / bp357:.2f}×")
print(f"  → brevity {'OVER-' if bp30 > bp224 else 'UNDER-'}rewarded "
      f"vs the stated target.")

# ---------------------------------------------------------------------------
# (2) class asymmetry in reward_answer_against_label
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("(2) reward_answer_against_label class asymmetry")
print("=" * 70)

os.environ["TRANSFORMERS_NO_TORCHVISION"] = "1"
import torch  # noqa: E402
from utils import (  # noqa: E402
    load_mlp_classifier,
    mlp_classifier_inference,
    MLPClassifier,
)

MLP_MODEL_PATH = str(PATH / "data" / "mlp_model.pt")
EMBEDDING_FILE = str(PATH / "data" / "esm_embedding_dictionary_filled.pkl")
DATASET_PATH   = str(PATH / "data" / "k562-train-v0.3.0.csv")

print(f"Loading MLP from {MLP_MODEL_PATH}...")
load_mlp_classifier(MLP_MODEL_PATH, EMBEDDING_FILE, MLPClassifier)

print(f"Loading dataset {DATASET_PATH}...")
df = pd.read_csv(DATASET_PATH)
print(f"  full dataset: {len(df)} rows")

# Match the seed=62 train_subset sampling: train/test split + .sample(n=4000)
from sklearn.model_selection import train_test_split  # noqa: E402
train_df, _ = train_test_split(df, test_size=0.2, random_state=42)
train_df = train_df.reset_index(drop=True)
SUBSET_N = min(4000, len(train_df))
train_subset = train_df.sample(n=SUBSET_N, random_state=62).reset_index(drop=True)
print(f"  reproducing seed=62 train_subset: {len(train_subset)} rows\n")

# Run MLP on every row to get the confidence distribution
SYSTEM_PROMPT = "x"  # not used by mlp_classifier_inference, only keywords are
probs = np.empty(len(train_subset), dtype=np.float32)
for i in range(len(train_subset)):
    row = train_subset.iloc[i]
    probs[i] = mlp_classifier_inference({
        "system_prompt": SYSTEM_PROMPT,
        "user_prompt":   row["user_prompt"],
        "keywords":      row["keywords"],
    })

mlp_yes_mask = probs > 0.5
mlp_no_mask  = ~mlp_yes_mask
n_yes = int(mlp_yes_mask.sum())
n_no  = int(mlp_no_mask.sum())
print(f"  MLP-predicted yes rows: {n_yes}  ({n_yes / len(probs):.1%})")
print(f"  MLP-predicted no  rows: {n_no}   ({n_no  / len(probs):.1%})")

# class_confidences are (1 - prob | prob) per the generator at rbio_dual.py:198
conf_no_on_no_rows   = 1.0 - probs[mlp_no_mask]    # "no" answer reward on no rows
conf_yes_on_yes_rows = probs[mlp_yes_mask]          # "yes" answer reward on yes rows
conf_no_on_yes_rows  = 1.0 - probs[mlp_yes_mask]    # "no" answer reward on yes rows
conf_yes_on_no_rows  = probs[mlp_no_mask]           # "yes" answer reward on no rows

print(f"\n  MLP confidence on no-labeled rows (mlp_prob<0.5):")
print(f"    mean conf for 'no'  answer = {conf_no_on_no_rows.mean():.3f}  "
      f"(median {np.median(conf_no_on_no_rows):.3f})")
print(f"    mean conf for 'yes' answer = {conf_yes_on_no_rows.mean():.3f}")

print(f"\n  MLP confidence on yes-labeled rows (mlp_prob>0.5):")
print(f"    mean conf for 'yes' answer = {conf_yes_on_yes_rows.mean():.3f}  "
      f"(median {np.median(conf_yes_on_yes_rows):.3f})")
print(f"    mean conf for 'no'  answer = {conf_no_on_yes_rows.mean():.3f}")

# Simulate the upsampled training stream: 50/50 yes/no after balancing.
# Expected answer reward under a fixed policy.
exp_no_policy_no_rows   = conf_no_on_no_rows.mean()      # answer "no" on no rows
exp_no_policy_yes_rows  = conf_no_on_yes_rows.mean()     # answer "no" on yes rows
exp_yes_policy_no_rows  = conf_yes_on_no_rows.mean()     # answer "yes" on no rows
exp_yes_policy_yes_rows = conf_yes_on_yes_rows.mean()    # answer "yes" on yes rows

# Balanced 50/50 stream (matches upsample_minority=True):
E_no_policy  = 0.5 * exp_no_policy_no_rows  + 0.5 * exp_no_policy_yes_rows
E_yes_policy = 0.5 * exp_yes_policy_no_rows + 0.5 * exp_yes_policy_yes_rows

print(f"\n  Expected raw_answer reward on the 50/50 upsampled stream:")
print(f"    always-no  policy: {E_no_policy:.3f}")
print(f"    always-yes policy: {E_yes_policy:.3f}")
print(f"    asymmetry (no - yes): {E_no_policy - E_yes_policy:+.3f}")

# Final-reward contribution under the observed collapse pattern: short think
# (n~30), format ~ 1, mention varies. Length bonus is gated by answer reward.
length_bonus_30 = lb(30, PRIMAL_TARGET)
contrib_answer_no  = 2.0 * E_no_policy
contrib_answer_yes = 2.0 * E_yes_policy
contrib_length_no  = LENGTH_WEIGHT * length_bonus_30 * E_no_policy
contrib_length_yes = LENGTH_WEIGHT * length_bonus_30 * E_yes_policy
print(f"\n  Expected reward components for a 30-token-think policy:")
print(f"    always-no : 2*answer = {contrib_answer_no:.3f}, "
      f"length*answer = {contrib_length_no:.3f}, "
      f"subtotal (answer + length) = {contrib_answer_no + contrib_length_no:.3f}")
print(f"    always-yes: 2*answer = {contrib_answer_yes:.3f}, "
      f"length*answer = {contrib_length_yes:.3f}, "
      f"subtotal (answer + length) = {contrib_answer_yes + contrib_length_yes:.3f}")
print(f"    advantage of always-no over always-yes: "
      f"{(contrib_answer_no + contrib_length_no) - (contrib_answer_yes + contrib_length_yes):+.3f}")
