#!/usr/bin/env python
"""Multi-seed SFT vs No-SFT comparison for rbio_dual.

Generalizes plot_sft_comparison.py to several seeds per arm. Each arm is a parent
dir holding per-seed runs (`seed_*/results/`, as produced by the seed array). For
every metric/timing/component we keep a `seed` column so seaborn renders mean +/- SD
across seeds, and the summary CSV's delta is computed on cross-seed means.

Reward components (order ~1) and think-token series (order ~100) are drawn on
SEPARATE figures so the reward axis is not flattened.

Outputs (to --out):
  timing_comparison.pdf               wall-clock per section, No SFT vs SFT (mean +/- SD)
  heldout_metrics_comparison.pdf      held-out metrics, task × branch facets, hue=arm
  reward_decomposition_comparison.pdf reward components only, per branch, style=arm
  think_tokens_comparison.pdf         primal/dual think tokens, per branch, style=arm
  sft_comparison_summary.csv          tidy table, delta = mean(sft) - mean(no_sft)

Usage:
  python aggregate_sft_comparison.py \
      --no_sft_parent .../no_sft --sft_parent .../sft --out .../comparison
"""
import argparse
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from aggregate_seeds import discover_runs, _load_json, _DIAG_COLS

# Arm labels (also the hue / column values used throughout).
_NO_SFT = "No SFT"
_SFT    = "SFT"
_ARMS   = [_NO_SFT, _SFT]

_SECTION_ORDER = ["Imports", "Data prep", "No-dual loop", "Dual loop", "Plotting", "TOTAL"]
_BRANCHES      = [("no_dual", "No Dual"), ("dual", "Dual")]
_PRIMAL_METRICS = ["accuracy", "precision", "recall", "f1", "parse_rate"]
_DUAL_METRICS   = ["accuracy", "parse_rate"]
_METRIC_LABEL   = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall",
                   "f1": "F1", "parse_rate": "Parse rate"}
_THINK_COLS = [("primal_think_tokens", "primal think"),
               ("dual_think_tokens", "dual think")]


def load_arm(parent: Path, glob: str, arm: str):
    """Return a list of per-seed dicts for one arm, with timing.json loaded too."""
    runs = discover_runs(parent, glob)
    for r in runs:
        r["arm"] = arm
        r["timing"] = _load_json(r["dir"] / "timing.json")
    print(f"  arm '{arm}': {len(runs)} seed(s) {[r['seed'] for r in runs]} under {parent}")
    return runs


# ---------------------------------------------------------------------------
# Tidy frames (one row per seed -> seaborn errorbar='sd')
# ---------------------------------------------------------------------------

def build_timing_df(runs):
    rows = []
    for r in runs:
        timing = r["timing"]
        if not timing:
            continue
        secs = dict(timing.get("sections", {}))
        secs["TOTAL"] = timing.get("total", float("nan"))
        for name in _SECTION_ORDER:
            if name in secs:
                rows.append({"section": name, "arm": r["arm"], "seed": r["seed"],
                             "seconds": secs[name]})
    return pd.DataFrame(rows)


def build_metrics_df(runs):
    rows = []
    for r in runs:
        metrics = r["metrics"]
        if not metrics:
            continue
        for branch_key, branch_lbl in _BRANCHES:
            branch = metrics.get(branch_key, {})
            for task_key, task_lbl, mlist in (("primal", "Primal", _PRIMAL_METRICS),
                                              ("dual", "Dual", _DUAL_METRICS)):
                task_metrics = branch.get(task_key, {})
                for m in mlist:
                    if m in task_metrics and task_metrics[m] is not None:
                        rows.append({"branch": branch_lbl, "task": task_lbl,
                                     "metric": m, "Metric": _METRIC_LABEL[m],
                                     "arm": r["arm"], "seed": r["seed"],
                                     "value": task_metrics[m]})
    return pd.DataFrame(rows)


def build_decomp_df(runs):
    rows = []
    for r in runs:
        decomp = r["components"]
        if not decomp:
            continue
        for cond in ("No Dual", "Dual"):
            for entry in decomp.get(cond, []):
                step = entry.get("step")
                for comp, val in entry.items():
                    if comp == "step" or comp.endswith("_std") or comp in _DIAG_COLS:
                        continue
                    rows.append({"branch": cond, "arm": r["arm"], "seed": r["seed"],
                                 "step": step, "component": comp, "value": val})
    return pd.DataFrame(rows)


def build_think_df(runs):
    rows = []
    for r in runs:
        decomp = r["components"]
        if not decomp:
            continue
        for cond in ("No Dual", "Dual"):
            for entry in decomp.get(cond, []):
                step = entry.get("step")
                for col, lbl in _THINK_COLS:
                    if col in entry and entry[col] is not None:
                        rows.append({"branch": cond, "arm": r["arm"], "seed": r["seed"],
                                     "step": step, "series": lbl, "value": entry[col]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_timing(df, out: Path, palette):
    if df.empty:
        print("[warn] no timing data; skipping timing_comparison.pdf")
        return
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.barplot(data=df, x="section", y="seconds", hue="arm",
                order=[s for s in _SECTION_ORDER if s in set(df["section"])],
                hue_order=_ARMS, palette=palette, errorbar="sd", capsize=0.08, ax=ax)
    ax.set_title("Computation time: no SFT vs SFT warm-start (mean $\\pm$ SD across seeds)")
    ax.set_xlabel(""); ax.set_ylabel("Seconds")
    ax.legend(title="Arm")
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
    fig, axes = plt.subplots(len(tasks), len(branches), figsize=(12, 7), squeeze=False)
    for i, task in enumerate(tasks):
        for j, branch in enumerate(branches):
            ax = axes[i][j]
            sub = df[(df["task"] == task) & (df["branch"] == branch)]
            if sub.empty:
                ax.set_visible(False)
                continue
            sns.barplot(data=sub, x="Metric", y="value", hue="arm",
                        hue_order=_ARMS, palette=palette, errorbar="sd",
                        capsize=0.10, ax=ax)
            ax.set_title(f"{task} held-out - {branch} branch")
            ax.set_xlabel(""); ax.set_ylabel("Score"); ax.set_ylim(0, 1)
            ax.legend(title="Arm", fontsize=8)
    fig.suptitle("Held-out metrics across dual / no-dual branches "
                 "(no SFT vs SFT, mean $\\pm$ SD across seeds)")
    fig.tight_layout()
    fig.savefig(out / "heldout_metrics_comparison.pdf", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out / 'heldout_metrics_comparison.pdf'}")


def _branch_lineplot(df, out: Path, fname, value_label, suptitle, hue_col):
    if df.empty:
        print(f"[warn] no data; skipping {fname}")
        return
    branches = ["No Dual", "Dual"]
    fig, axes = plt.subplots(1, len(branches), figsize=(14, 5), squeeze=False)
    for j, branch in enumerate(branches):
        ax = axes[0][j]
        sub = df[df["branch"] == branch]
        if sub.empty:
            ax.set_title(f"{branch} (no data)")
            continue
        sns.lineplot(data=sub, x="step", y="value", hue=hue_col,
                     style="arm", style_order=_ARMS, errorbar="sd", ax=ax)
        ax.set_title(f"{branch}")
        ax.set_xlabel("Training step"); ax.set_ylabel(value_label)
        ax.legend(fontsize=7, ncol=2)
    fig.suptitle(suptitle)
    fig.tight_layout()
    fig.savefig(out / fname, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out / fname}")


def write_summary(timing_df, metrics_df, decomp_df, out: Path):
    def _delta_rows(long_df, group_cols, value_col="value"):
        wide = long_df.pivot_table(index=group_cols, columns="arm",
                                   values=value_col, aggfunc="mean").reset_index()
        if _NO_SFT in wide and _SFT in wide:
            wide["delta_sft_minus_no_sft"] = wide[_SFT] - wide[_NO_SFT]
        return wide

    rows = []
    if not metrics_df.empty:
        m = _delta_rows(metrics_df, ["branch", "task", "metric"])
        for _, r in m.iterrows():
            rows.append({"group": "heldout", "branch": r["branch"],
                         "key": f"{r['task']}/{r['metric']}",
                         "no_sft": r.get(_NO_SFT), "sft": r.get(_SFT),
                         "delta": r.get("delta_sft_minus_no_sft")})
    if not timing_df.empty:
        t = _delta_rows(timing_df, ["section"], value_col="seconds")
        for _, r in t.iterrows():
            rows.append({"group": "timing_seconds", "branch": "", "key": r["section"],
                         "no_sft": r.get(_NO_SFT), "sft": r.get(_SFT),
                         "delta": r.get("delta_sft_minus_no_sft")})
    if not decomp_df.empty:
        # Final-step reward components: per (branch, arm, component) take the rows
        # at the max step, then mean across seeds via the pivot's aggfunc.
        mx = decomp_df.groupby(["branch", "arm", "component"])["step"].transform("max")
        final = decomp_df[decomp_df["step"] == mx]
        d = _delta_rows(final, ["branch", "component"])
        for _, r in d.iterrows():
            rows.append({"group": "reward_component_final", "branch": r["branch"],
                         "key": r["component"],
                         "no_sft": r.get(_NO_SFT), "sft": r.get(_SFT),
                         "delta": r.get("delta_sft_minus_no_sft")})

    summary = pd.DataFrame(rows, columns=["group", "branch", "key", "no_sft", "sft", "delta"])
    summary.to_csv(out / "sft_comparison_summary.csv", index=False)
    print(f"Saved: {out / 'sft_comparison_summary.csv'}")
    print("\nSummary (cross-seed means):")
    with pd.option_context("display.max_rows", None, "display.width", 120):
        print(summary.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(
        description="Aggregate multi-seed no-SFT vs SFT-warm-start rbio_dual runs.")
    ap.add_argument("--no_sft_parent", required=True, type=Path,
                    help="Parent dir of the no-SFT arm (contains seed_*/results).")
    ap.add_argument("--sft_parent", required=True, type=Path,
                    help="Parent dir of the SFT arm (contains seed_*/results).")
    ap.add_argument("--out", required=True, type=Path,
                    help="Directory for the comparison outputs.")
    ap.add_argument("--glob", default="seed_*",
                    help="Glob for per-seed subdirs under each parent (default: seed_*).")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    print("Discovering per-seed runs:")
    runs = (load_arm(args.no_sft_parent.resolve(), args.glob, _NO_SFT)
            + load_arm(args.sft_parent.resolve(), args.glob, _SFT))
    if not runs:
        raise SystemExit("No per-seed runs found under either arm.")

    sns.set_theme(style="whitegrid", palette="Set2")
    _SET2 = sns.color_palette("Set2")
    palette = {_NO_SFT: _SET2[0], _SFT: _SET2[1]}

    timing_df  = build_timing_df(runs)
    metrics_df = build_metrics_df(runs)
    decomp_df  = build_decomp_df(runs)
    think_df   = build_think_df(runs)

    plot_timing(timing_df, args.out, palette)
    plot_heldout(metrics_df, args.out, palette)
    _branch_lineplot(decomp_df, args.out, "reward_decomposition_comparison.pdf",
                     "Mean component value",
                     "Reward decomposition over training: no SFT vs SFT "
                     "(color = component, line style = arm; mean $\\pm$ SD)",
                     hue_col="component")
    _branch_lineplot(think_df, args.out, "think_tokens_comparison.pdf",
                     "Think tokens",
                     "Think-token length over training: no SFT vs SFT "
                     "(color = series, line style = arm; mean $\\pm$ SD)",
                     hue_col="series")
    write_summary(timing_df, metrics_df, decomp_df, args.out)

    print(f"\nAll comparison artifacts written to {args.out}")


if __name__ == "__main__":
    main()
