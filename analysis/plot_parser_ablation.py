#!/usr/bin/env python
"""Compare two rbio_dual runs that differ only in the answer parser (regex vs
xfinder), holding seed and device fixed. Reads each run's results dir and emits:

  timing_comparison.pdf            - wall-clock per section + total, regex vs xfinder
  heldout_metrics_comparison.pdf   - held-out metrics, faceted task × branch, hue=parser
  reward_decomposition_comparison.pdf - per-component reward curves, regex vs xfinder per branch
  parser_ablation_summary.csv      - tidy table of every value with delta = xfinder - regex

Each results dir is the `RESULTS_PATH` produced by rbio_dual.py (i.e.
parent_of(--log)/results), containing metrics.json, timing.json and
reward_components.json.

Usage:
  python plot_parser_ablation.py \
      --regex_results   .../results_parser_ablation/regex/results \
      --xfinder_results .../results_parser_ablation/xfinder/results \
      --out             .../results_parser_ablation
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


# Diagnostic (non-reward) columns in reward_components.json. Kept OFF the reward
# axis (think tokens are order ~100, rewards order ~1); think tokens get their
# own think_tokens_comparison.pdf.
_DIAG_COLS = {"primal_think_tokens", "dual_think_tokens", "primal_frac_yes",
              "dual_ans_t10", "dual_ans_t05", "dual_ans_t02", "dual_ans_t00"}
_THINK_COLS = [("primal_think_tokens", "primal think"),
               ("dual_think_tokens", "dual think")]


def _load_json(results_dir: Path, name: str):
    path = results_dir / name
    if not path.exists():
        print(f"[warn] missing {path}")
        return None
    with open(path) as f:
        return json.load(f)


def _parser_label(meta, results_dir: Path, fallback: str) -> str:
    """Self-describing parser name, else fall back to the dir name / supplied default."""
    if isinstance(meta, dict) and meta.get("parser"):
        return meta["parser"]
    for cand in (results_dir.name, results_dir.parent.name):
        if cand in ("regex", "xfinder"):
            return cand
    return fallback


# Section order as emitted by rbio_dual._SECTION_TIMES, plus the synthetic TOTAL.
_SECTION_ORDER = ["Imports", "Data prep", "No-dual loop", "Dual loop", "Plotting", "TOTAL"]
_BRANCHES      = [("no_dual", "No Dual"), ("dual", "Dual")]
_PRIMAL_METRICS = ["accuracy", "precision", "recall", "f1", "parse_rate"]
_DUAL_METRICS   = ["accuracy", "parse_rate"]
_METRIC_LABEL   = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall",
                   "f1": "F1", "parse_rate": "Parse rate"}


def build_timing_df(runs):
    rows = []
    for parser, _, timing, _ in runs:
        if not timing:
            continue
        secs = dict(timing.get("sections", {}))
        secs["TOTAL"] = timing.get("total", float("nan"))
        for name in _SECTION_ORDER:
            if name in secs:
                rows.append({"section": name, "parser": parser, "seconds": secs[name]})
    return pd.DataFrame(rows)


def build_metrics_df(runs):
    rows = []
    for parser, metrics, _, _ in runs:
        if not metrics:
            continue
        for branch_key, branch_lbl in _BRANCHES:
            branch = metrics.get(branch_key, {})
            for task_key, task_lbl, mlist in (("primal", "Primal", _PRIMAL_METRICS),
                                              ("dual", "Dual", _DUAL_METRICS)):
                task_metrics = branch.get(task_key, {})
                for m in mlist:
                    if m in task_metrics:
                        rows.append({"branch": branch_lbl, "task": task_lbl,
                                     "metric": m, "Metric": _METRIC_LABEL[m],
                                     "parser": parser, "value": task_metrics[m]})
    return pd.DataFrame(rows)


def build_decomp_df(runs):
    rows = []
    for parser, _, _, decomp in runs:
        if not decomp:
            continue
        for cond in ("No Dual", "Dual"):
            for entry in decomp.get(cond, []):
                step = entry.get("step")
                for comp, val in entry.items():
                    if comp == "step" or comp.endswith("_std") or comp in _DIAG_COLS:
                        continue
                    rows.append({"branch": cond, "parser": parser, "step": step,
                                 "component": comp, "value": val})
    return pd.DataFrame(rows)


def build_think_df(runs):
    """Think-token series (order ~100), kept separate from the reward axis."""
    rows = []
    for parser, _, _, decomp in runs:
        if not decomp:
            continue
        for cond in ("No Dual", "Dual"):
            for entry in decomp.get(cond, []):
                step = entry.get("step")
                for col, lbl in _THINK_COLS:
                    if col in entry and entry[col] is not None:
                        rows.append({"branch": cond, "parser": parser, "step": step,
                                     "series": lbl, "value": entry[col]})
    return pd.DataFrame(rows)


def plot_timing(df, out: Path, palette):
    if df.empty:
        print("[warn] no timing data; skipping timing_comparison.pdf")
        return
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.barplot(data=df, x="section", y="seconds", hue="parser",
                order=[s for s in _SECTION_ORDER if s in set(df["section"])],
                palette=palette, ax=ax)
    ax.set_title("Computation time: regex vs xFinder parser (one seed, same GPU)")
    ax.set_xlabel(""); ax.set_ylabel("Seconds")
    ax.legend(title="Parser")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.0f", fontsize=7, padding=2)
    fig.tight_layout()
    fig.savefig(out / "timing_comparison.pdf", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out / 'timing_comparison.pdf'}")


def plot_heldout(df, out: Path, palette):
    if df.empty:
        print("[warn] no metrics data; skipping heldout_metrics_comparison.pdf")
        return
    tasks    = ["Primal", "Dual"]
    branches = ["No Dual", "Dual"]
    fig, axes = plt.subplots(len(tasks), len(branches),
                             figsize=(12, 7), squeeze=False)
    for i, task in enumerate(tasks):
        for j, branch in enumerate(branches):
            ax = axes[i][j]
            sub = df[(df["task"] == task) & (df["branch"] == branch)]
            if sub.empty:
                ax.set_visible(False)
                continue
            sns.barplot(data=sub, x="Metric", y="value", hue="parser",
                        palette=palette, ax=ax)
            ax.set_title(f"{task} held-out - {branch} branch")
            ax.set_xlabel(""); ax.set_ylabel("Score"); ax.set_ylim(0, 1)
            ax.legend(title="Parser", fontsize=8)
            for container in ax.containers:
                ax.bar_label(container, fmt="%.2f", fontsize=7, padding=2)
    fig.suptitle("Held-out metrics across dual / no-dual branches (regex vs xFinder)")
    fig.tight_layout()
    fig.savefig(out / "heldout_metrics_comparison.pdf", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out / 'heldout_metrics_comparison.pdf'}")


def plot_decomp(df, out: Path):
    if df.empty:
        print("[warn] no reward-decomposition data; skipping reward_decomposition_comparison.pdf")
        return
    branches = ["No Dual", "Dual"]
    fig, axes = plt.subplots(1, len(branches), figsize=(14, 5), squeeze=False)
    for j, branch in enumerate(branches):
        ax = axes[0][j]
        sub = df[df["branch"] == branch]
        if sub.empty:
            ax.set_title(f"{branch} (no data)")
            continue
        sns.lineplot(data=sub, x="step", y="value", hue="component",
                     style="parser", ax=ax)
        ax.set_title(f"{branch} reward decomposition")
        ax.set_xlabel("Training step"); ax.set_ylabel("Mean component value")
        ax.legend(fontsize=7, ncol=2)
    fig.suptitle("Reward decomposition over training: regex vs xFinder "
                 "(color = component, line style = parser)")
    fig.tight_layout()
    fig.savefig(out / "reward_decomposition_comparison.pdf", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out / 'reward_decomposition_comparison.pdf'}")


def plot_think(df, out: Path):
    if df.empty:
        print("[warn] no think-token data; skipping think_tokens_comparison.pdf")
        return
    branches = ["No Dual", "Dual"]
    fig, axes = plt.subplots(1, len(branches), figsize=(14, 5), squeeze=False, sharey=True)
    for j, branch in enumerate(branches):
        ax = axes[0][j]
        sub = df[df["branch"] == branch]
        if sub.empty:
            ax.set_title(f"{branch} (no data)")
            continue
        sns.lineplot(data=sub, x="step", y="value", hue="series",
                     style="parser", ax=ax)
        ax.set_title(f"{branch} think-token length")
        ax.set_xlabel("Training step"); ax.set_ylabel("Think tokens")
        ax.legend(fontsize=7, ncol=2)
    fig.suptitle("Think-token length over training: regex vs xFinder "
                 "(color = series, line style = parser)")
    fig.tight_layout()
    fig.savefig(out / "think_tokens_comparison.pdf", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out / 'think_tokens_comparison.pdf'}")


def write_summary(timing_df, metrics_df, decomp_df, runs, out: Path):
    parsers = [r[0] for r in runs]
    if len(parsers) != 2:
        print("[warn] expected exactly 2 runs for delta; writing without delta")
    p_regex   = "regex" if "regex" in parsers else parsers[0]
    p_xfinder = "xfinder" if "xfinder" in parsers else parsers[-1]

    def _delta_rows(long_df, group_cols, value_col="value"):
        wide = long_df.pivot_table(index=group_cols, columns="parser",
                                   values=value_col, aggfunc="first").reset_index()
        if p_regex in wide and p_xfinder in wide:
            wide["delta_xfinder_minus_regex"] = wide[p_xfinder] - wide[p_regex]
        return wide

    rows = []

    # Held-out metrics
    if not metrics_df.empty:
        m = _delta_rows(metrics_df, ["branch", "task", "metric"])
        for _, r in m.iterrows():
            rows.append({"group": "heldout", "branch": r["branch"], "key": f"{r['task']}/{r['metric']}",
                         "regex": r.get(p_regex), "xfinder": r.get(p_xfinder),
                         "delta": r.get("delta_xfinder_minus_regex")})

    # Timing
    if not timing_df.empty:
        t = _delta_rows(timing_df, ["section"], value_col="seconds")
        for _, r in t.iterrows():
            rows.append({"group": "timing_seconds", "branch": "", "key": r["section"],
                         "regex": r.get(p_regex), "xfinder": r.get(p_xfinder),
                         "delta": r.get("delta_xfinder_minus_regex")})

    # Final-step reward components (last step per branch/parser/component)
    if not decomp_df.empty:
        idx = decomp_df.groupby(["branch", "parser", "component"])["step"].idxmax()
        final = decomp_df.loc[idx]
        d = _delta_rows(final, ["branch", "component"])
        for _, r in d.iterrows():
            rows.append({"group": "reward_component_final", "branch": r["branch"], "key": r["component"],
                         "regex": r.get(p_regex), "xfinder": r.get(p_xfinder),
                         "delta": r.get("delta_xfinder_minus_regex")})

    summary = pd.DataFrame(rows, columns=["group", "branch", "key", "regex", "xfinder", "delta"])
    summary.to_csv(out / "parser_ablation_summary.csv", index=False)
    print(f"Saved: {out / 'parser_ablation_summary.csv'}")
    print("\nSummary:")
    with pd.option_context("display.max_rows", None, "display.width", 120):
        print(summary.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description="Compare regex vs xFinder rbio_dual runs.")
    ap.add_argument("--regex_results", required=True, type=Path,
                    help="RESULTS_PATH of the --parser regex run.")
    ap.add_argument("--xfinder_results", required=True, type=Path,
                    help="RESULTS_PATH of the --parser xfinder run.")
    ap.add_argument("--out", required=True, type=Path, help="Directory for the comparison outputs.")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    runs = []   # list of (parser_label, metrics, timing, decomp)
    for results_dir, fallback in ((args.regex_results, "regex"),
                                  (args.xfinder_results, "xfinder")):
        metrics = _load_json(results_dir, "metrics.json")
        timing  = _load_json(results_dir, "timing.json")
        decomp  = _load_json(results_dir, "reward_components.json")
        label   = _parser_label(metrics or timing or decomp, results_dir, fallback)
        runs.append((label, metrics, timing, decomp))
        print(f"Loaded {results_dir} as parser='{label}'")

    sns.set_theme(style="whitegrid", palette="Set2")
    _SET2 = sns.color_palette("Set2")
    palette = {"regex": _SET2[0], "xfinder": _SET2[1]}

    timing_df  = build_timing_df(runs)
    metrics_df = build_metrics_df(runs)
    decomp_df  = build_decomp_df(runs)
    think_df   = build_think_df(runs)

    plot_timing(timing_df, args.out, palette)
    plot_heldout(metrics_df, args.out, palette)
    plot_decomp(decomp_df, args.out)
    plot_think(think_df, args.out)
    write_summary(timing_df, metrics_df, decomp_df, runs, args.out)

    print(f"\nAll comparison artifacts written to {args.out}")


if __name__ == "__main__":
    main()
