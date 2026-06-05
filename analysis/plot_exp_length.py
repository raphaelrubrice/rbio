#!/usr/bin/env python
"""Aggregate the length-parameter sweep produced by slurm_exp_length.sh.

Reads every ``$EXP_ROOT/*/results/metrics.json`` written by rbio_dual.py and
renders, for each tracked held-out evaluation metric, a heatmap whose rows are
the 6 grid configurations (length_m x length_w) and whose columns are the two
training conditions (No-Dual, Dual). Higher is better for every metric, so the
colormap runs red (worst) to green (best) on a fixed 0..1 scale.

Rows are ordered by (length_w, length_m) so the decoupled vs coupled pair sits
adjacent at each weight, making the primary contrast easy to read down a column.
"""

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


# (display label, condition_key, sub_task, metric_key)
# condition_key in {"no_dual", "dual"}; sub_task in {"primal", "dual"}.
METRICS = [
    ("Primal Accuracy",   "primal", "accuracy"),
    ("Primal Precision",  "primal", "precision"),
    ("Primal Recall",     "primal", "recall"),
    ("Primal F1",         "primal", "f1"),
    ("Primal Parse-rate", "primal", "parse_rate"),
    ("Dual Accuracy",     "dual",   "accuracy"),
    ("Dual Parse-rate",   "dual",   "parse_rate"),
]

CONDITIONS = [("No-Dual", "no_dual"), ("Dual", "dual")]


def load_payloads(exp_root: str) -> list:
    """Load every metrics.json under exp_root/*/results/metrics.json."""
    pattern = os.path.join(exp_root, "*", "results", "metrics.json")
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise SystemExit(f"No metrics.json found under {pattern}")
    payloads = []
    for p in paths:
        with open(p) as f:
            payloads.append(json.load(f))
        print(f"  loaded {p}")
    print(f"Loaded {len(payloads)} config(s).")
    return payloads


def config_label(payload: dict) -> str:
    return f"{payload['length_m']} | w={payload['length_w']:g}"


def sort_key(payload: dict):
    # Group by mode (all coupled, then all decoupled), ascending weight within.
    return (payload["length_m"], float(payload["length_w"]))


def build_table(payloads: list, sub_task: str, metric_key: str) -> pd.DataFrame:
    """One metric -> DataFrame indexed by config label, columns = conditions."""
    ordered = sorted(payloads, key=sort_key)
    rows = {}
    for payload in ordered:
        label = config_label(payload)
        rows[label] = {
            col_label: payload[cond_key][sub_task][metric_key]
            for col_label, cond_key in CONDITIONS
        }
    df = pd.DataFrame.from_dict(rows, orient="index")
    return df[[c for c, _ in CONDITIONS]]  # enforce column order


def build_long(payloads: list) -> pd.DataFrame:
    """Tidy one-row-per-observation frame: metric, length_m, length_w, condition, value."""
    records = []
    for payload in sorted(payloads, key=sort_key):
        for label, sub_task, metric_key in METRICS:
            for col_label, cond_key in CONDITIONS:
                records.append({
                    "metric": label,
                    "length_m": payload["length_m"],
                    "length_w": float(payload["length_w"]),
                    "condition": col_label,
                    "value": payload[cond_key][sub_task][metric_key],
                })
    return pd.DataFrame.from_records(records)


def summarize(long: pd.DataFrame) -> pd.DataFrame:
    """Per-metric marginal stats. Parameter groupings keep the condition distinction."""
    groupings = [
        ("condition", ["condition"]),
        ("length_w", ["length_w", "condition"]),
        ("length_m", ["length_m", "condition"]),
    ]
    out = []
    for grouping, keys in groupings:
        agg = (
            long.groupby(["metric"] + keys, sort=False)["value"]
            .agg(avg="mean", std="std", n="size")
            .reset_index()
        )
        param = keys[0]
        agg["grouping"] = grouping
        agg["group_value"] = agg[param].astype(str)
        if grouping == "condition":
            agg["condition"] = agg["group_value"]
        out.append(agg[["metric", "grouping", "group_value", "condition", "avg", "std", "n"]])
    return pd.concat(out, ignore_index=True)


def draw_summary_barplot(ax, data: pd.DataFrame, x: str, hue: str, title: str,
                         palette=None) -> None:
    sns.barplot(data=data, x=x, y="value", hue=hue, palette=palette,
                errorbar="sd", capsize=0.10, ax=ax)
    ax.set_ylim(0.0, 1.0)
    ax.set_title(title)
    ax.set_ylabel("metric value (mean +/- sd)")
    ax.legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", borderaxespad=0.0)


def draw_heatmap(ax, df: pd.DataFrame, title: str, metric: str) -> None:
    sns.heatmap(
        df, ax=ax, cmap="RdYlGn", vmin=0.0, vmax=1.0,
        annot=True, fmt=".3f", linewidths=0.5, linecolor="white",
        cbar_kws={"label": metric.upper()},
    )
    ax.set_title(title)
    ax.set_xlabel("Condition")
    ax.set_ylabel("Config (length_m | length_w)")
    ax.tick_params(axis="y", rotation=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp_root", required=True,
                        help="Sweep root containing <config>/results/metrics.json dirs.")
    parser.add_argument("--out_dir", default=None,
                        help="Where to write plots (default: <exp_root>/plots).")
    args = parser.parse_args()

    out_dir = args.out_dir or os.path.join(args.exp_root, "plots")
    os.makedirs(out_dir, exist_ok=True)

    payloads = load_payloads(args.exp_root)
    # Match rbio_dual.py: whitegrid + Set2, with No-Dual/Dual pinned to Set2[0]/Set2[1].
    sns.set_theme(style="whitegrid", palette="Set2")
    _SET2 = sns.color_palette("Set2")
    condition_palette = {"No-Dual": _SET2[0], "Dual": _SET2[1]}

    # ---- One figure per metric ----
    tables = {}
    for label, sub_task, metric_key in METRICS:
        df = build_table(payloads, sub_task, metric_key)
        tables[label] = df
        fig, ax = plt.subplots(figsize=(6.5, 0.6 * len(df) + 2))
        draw_heatmap(ax, df, label, metric_key)
        fig.tight_layout()
        slug = label.lower().replace(" ", "_").replace("-", "_")
        out_path = os.path.join(out_dir, f"heatmap_{slug}.pdf")
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {out_path}")

    # ---- Combined multi-panel figure ----
    n = len(METRICS)
    ncols = 3
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.5 * ncols, (0.6 * 6 + 2) * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax, (label, sub_task, metric_key) in zip(axes, METRICS):
        draw_heatmap(ax, tables[label], label, metric_key)
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle("Length-parameter sweep - held-out metrics (red=worst, green=best)",
                 fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    combined = os.path.join(out_dir, "heatmap_all_metrics.pdf")
    fig.savefig(combined, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {combined}")

    # ---- Summary statistics ----
    long = build_long(payloads)
    summary = summarize(long)
    summary_path = os.path.join(out_dir, "summary_stats.csv")
    summary.to_csv(summary_path, index=False)
    print(f"Saved: {summary_path}")

    # ---- Summary barplots ----
    # Condition grouping: all metrics together.
    fig, ax = plt.subplots(figsize=(8, 5))
    draw_summary_barplot(ax, long, "condition", "metric", "By condition")
    fig.tight_layout()
    cond_path = os.path.join(out_dir, "barplot_by_condition.pdf")
    fig.savefig(cond_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {cond_path}")

    # Parameter groupings: one figure per metric, condition as hue.
    for label, sub_task, metric_key in METRICS:
        sub = long[long.metric == label]
        slug = label.lower().replace(" ", "_").replace("-", "_")
        for param in ("length_w", "length_m"):
            fig, ax = plt.subplots(figsize=(6, 4.5))
            draw_summary_barplot(ax, sub, param, "condition", f"{label} by {param}",
                                 palette=condition_palette)
            fig.tight_layout()
            out_path = os.path.join(out_dir, f"barplot_by_{param}_{slug}.pdf")
            fig.savefig(out_path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            print(f"Saved: {out_path}")

    print(f"\nAll heatmaps written to {out_dir}")


if __name__ == "__main__":
    main()
