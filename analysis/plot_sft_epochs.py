#!/usr/bin/env python
"""Cross-condition plots for the SFT-epochs sweep produced by submit_sft_epochs_sweep.sh.

Reads the *per-seed* metrics under ``<exp_root>/sft_epochs_<N>/seed_*/results/metrics.json``
for each epoch value N in {1, 2, 3, 5, 10} and renders grouped bar plots comparing held-out
performance across epoch counts, with the two training conditions (No Dual, Dual) side by side
and error bars = 1 SD across the 5 seeds.

Primal task: F1, Precision, Recall (one figure each + a combined 3-panel figure).
Dual task:   Accuracy.
Plus a tidy ``summary_stats.csv`` (mean / std / n per metric x condition x sft_epochs).

Reuses ``discover_runs`` and ``build_metric_frames`` from aggregate_seeds.py so the per-seed
reading (and missing-seed tolerance) stays identical to the standard cross-seed aggregation.
"""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from aggregate_seeds import discover_runs, build_metric_frames


# SFT-epochs grid (kept in sync with EPOCHS in slurm_sft_epochs_array.sh).
EPOCHS = [1, 2, 3, 5, 10]

# Primal metrics to show (drop accuracy per the request). Keys match the "metric"
# column emitted by build_metric_frames; labels match its "Metric" column.
PRIMAL_METRICS = [("f1", "F1"), ("precision", "Precision"), ("recall", "Recall")]


def collect(exp_root: Path):
    """Concatenate per-seed primal/dual frames across all sft_epochs_<N> conditions.

    Returns (df_primal, df_dual), each with an added integer ``sft_epochs`` column.
    Conditions with no discovered runs are skipped (with a warning)."""
    prim_parts, dual_parts = [], []
    for n in EPOCHS:
        cond_dir = exp_root / f"sft_epochs_{n}"
        runs = discover_runs(cond_dir, "seed_*")
        if not runs:
            print(f"  WARN: no per-seed runs under {cond_dir}, skipping sft_epochs={n}")
            continue
        df_primal, df_dual, _ = build_metric_frames(runs)
        n_seeds = len({r["seed"] for r in runs})
        print(f"  sft_epochs={n}: {n_seeds} seed(s)")
        if not df_primal.empty:
            df_primal = df_primal.copy()
            df_primal["sft_epochs"] = n
            prim_parts.append(df_primal)
        if not df_dual.empty:
            df_dual = df_dual.copy()
            df_dual["sft_epochs"] = n
            dual_parts.append(df_dual)

    df_primal = pd.concat(prim_parts, ignore_index=True) if prim_parts else pd.DataFrame()
    df_dual = pd.concat(dual_parts, ignore_index=True) if dual_parts else pd.DataFrame()
    return df_primal, df_dual


def _epoch_cat(series: pd.Series) -> pd.Categorical:
    """Ordered categorical so bars render 1,2,3,5,10 left-to-right (not string-sorted)."""
    present = [n for n in EPOCHS if n in set(series)]
    return pd.Categorical(series, categories=present, ordered=True)


def draw_bars(ax, data: pd.DataFrame, title: str, ylabel: str, palette) -> None:
    sns.barplot(data=data, x="sft_epochs", y="value", hue="condition",
                palette=palette, errorbar="sd", capsize=0.10, ax=ax)
    ax.set_ylim(0, 1)
    ax.set_title(title)
    ax.set_xlabel("SFT epochs")
    ax.set_ylabel(ylabel)
    ax.legend(title="Condition")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp_root", required=True,
                        help="Sweep root containing sft_epochs_<N>/seed_*/results dirs.")
    parser.add_argument("--out_dir", default=None,
                        help="Where to write plots (default: <exp_root>/comparison).")
    args = parser.parse_args()

    exp_root = Path(args.exp_root).resolve()
    out_dir = Path(args.out_dir) if args.out_dir else exp_root / "comparison"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Collecting per-seed metrics under {exp_root} ...")
    df_primal, df_dual = collect(exp_root)
    if df_primal.empty and df_dual.empty:
        raise SystemExit(f"No metrics discovered under {exp_root}/sft_epochs_*/seed_*/results")

    # Match house style: whitegrid + Set2, No Dual/Dual pinned to Set2[0]/Set2[1].
    sns.set_theme(style="whitegrid", palette="Set2")
    _SET2 = sns.color_palette("Set2")
    condition_palette = {"No Dual": _SET2[0], "Dual": _SET2[1]}

    if not df_primal.empty:
        df_primal["sft_epochs"] = _epoch_cat(df_primal["sft_epochs"])
    if not df_dual.empty:
        df_dual["sft_epochs"] = _epoch_cat(df_dual["sft_epochs"])

    # ---- Primal: one figure per metric ----
    for key, label in PRIMAL_METRICS:
        sub = df_primal[df_primal["metric"] == key] if not df_primal.empty else pd.DataFrame()
        if sub.empty:
            print(f"  (no data for primal {label}, skipping)")
            continue
        fig, ax = plt.subplots(figsize=(7, 4.5))
        draw_bars(ax, sub, f"Primal {label} vs SFT epochs (mean +/- 1 SD across seeds)",
                  label, condition_palette)
        fig.tight_layout()
        out_path = out_dir / f"barplot_primal_{key}.pdf"
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {out_path}")

    # ---- Primal: combined 3-panel figure ----
    if not df_primal.empty:
        present = [(k, l) for k, l in PRIMAL_METRICS if (df_primal["metric"] == k).any()]
        if present:
            fig, axes = plt.subplots(1, len(present), figsize=(6 * len(present), 4.5),
                                     sharey=True)
            axes = np.atleast_1d(axes).ravel()
            for ax, (key, label) in zip(axes, present):
                draw_bars(ax, df_primal[df_primal["metric"] == key], f"Primal {label}",
                          label, condition_palette)
            fig.suptitle("Primal held-out metrics vs SFT epochs (mean +/- 1 SD across seeds)",
                         fontsize=14)
            fig.tight_layout(rect=[0, 0, 1, 0.96])
            out_path = out_dir / "barplot_primal_all.pdf"
            fig.savefig(out_path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            print(f"Saved: {out_path}")

    # ---- Dual: accuracy ----
    if not df_dual.empty:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        draw_bars(ax, df_dual, "Dual held-out accuracy vs SFT epochs (mean +/- 1 SD across seeds)",
                  "Accuracy", condition_palette)
        fig.tight_layout()
        out_path = out_dir / "barplot_dual_accuracy.pdf"
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {out_path}")

    # ---- Summary statistics ----
    records = []
    if not df_primal.empty:
        tmp = df_primal.rename(columns={"Metric": "metric_label"})
        tmp["task"] = "primal"
        records.append(tmp[["task", "metric_label", "condition", "sft_epochs", "value"]])
    if not df_dual.empty:
        tmp = df_dual.copy()
        tmp["task"] = "dual"
        tmp["metric_label"] = "Accuracy"
        records.append(tmp[["task", "metric_label", "condition", "sft_epochs", "value"]])
    long = pd.concat(records, ignore_index=True)
    long["sft_epochs"] = long["sft_epochs"].astype(int)
    summary = (long.groupby(["task", "metric_label", "condition", "sft_epochs"], sort=True)["value"]
               .agg(mean="mean", std="std", n="size").reset_index())
    summary_path = out_dir / "summary_stats.csv"
    summary.to_csv(summary_path, index=False)
    print(f"Saved: {summary_path}")

    print(f"\nAll cross-condition plots written to {out_dir}")


if __name__ == "__main__":
    main()
