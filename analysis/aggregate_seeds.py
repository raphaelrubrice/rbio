#!/usr/bin/env python
"""Cross-seed aggregator for rbio_dual per-seed runs.

When the seeds of a single rbio_dual configuration are run as separate jobs (one
seed per SLURM array task, to stay inside the 1-day gpu_normal limit), each run
writes its own ``results/`` dir. This script reads those per-seed dirs and
reproduces every plot rbio_dual.py makes in-process, but as mean +/- SD ACROSS
seeds, plus a combined metrics.json in the same schema.

Inputs per seed dir (``<parent>/seed_<seed>/results/``):
  - metrics.json            held-out metrics (for a single seed, the saved mean is
                            that seed's value)
  - reward_components.json  serialized per-step reward decomposition (== the
                            _REWARD_DECOMP dict rbio_dual plots from)
  - run_config.json         resolved config (gives class_weight_yes, length_w,
                            think-token targets needed by the plots)

Note: the reward CURVE here is sourced from reward_components "total" per step
(the un-normalized reward GRPO actually saw, at every step) rather than the TRL
log_history used inside rbio_dual.py. It is finer-grained and not persisted by
the trainer otherwise; the post-hoc normalization ceilings are identical.

Usage:
  python aggregate_seeds.py --parent results_4B_long_3seed
  python aggregate_seeds.py --parent <dir> --out <dir>/aggregated --glob 'seed_*'
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


# Diagnostic (non-reward) columns in reward_components.json. These are kept off
# the reward-component axes (think tokens are order ~100, rewards order ~1) and
# get their own plots. Shared so the comparison scripts import one definition.
_DIAG_COLS = {"primal_think_tokens", "dual_think_tokens", "primal_frac_yes",
              "dual_ans_t10", "dual_ans_t05", "dual_ans_t02", "dual_ans_t00"}


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def _load_json(path: Path):
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def _seed_from_dir(results_dir: Path, run_config) -> int:
    """Seed label for a run: prefer the run_config, fall back to the dir name."""
    if run_config and run_config.get("seeds"):
        return int(run_config["seeds"][0])
    name = results_dir.parent.name           # e.g. "seed_62"
    digits = "".join(ch for ch in name if ch.isdigit())
    return int(digits) if digits else -1


def discover_runs(parent: Path, globpat: str):
    """Return a list of (seed, metrics, components, run_config) for each per-seed
    results dir found under `parent`, sorted by seed."""
    runs = []
    for results_dir in sorted(parent.glob(f"{globpat}/results")):
        metrics    = _load_json(results_dir / "metrics.json")
        components = _load_json(results_dir / "reward_components.json")
        run_config = _load_json(results_dir / "run_config.json")
        if metrics is None and components is None:
            continue
        seed = _seed_from_dir(results_dir, run_config)
        runs.append({"seed": seed, "dir": results_dir, "metrics": metrics,
                     "components": components, "run_config": run_config})
    runs.sort(key=lambda r: r["seed"])
    return runs


# ---------------------------------------------------------------------------
# Held-out metric frames (one observation per seed)  -> seaborn errorbar="sd"
# ---------------------------------------------------------------------------

_PRIMAL_METRICS = ["accuracy", "precision", "recall", "f1"]
_PRIMAL_LABELS  = {"accuracy": "Accuracy", "precision": "Precision",
                   "recall": "Recall", "f1": "F1"}
# (condition label shown in plots, key inside metrics.json)
_COND_KEYS = [("No Dual", "no_dual"), ("Dual", "dual")]


def build_metric_frames(runs):
    prim_rows, dual_rows, parse_rows = [], [], []
    for r in runs:
        m = r["metrics"]
        if m is None:
            continue
        seed = r["seed"]
        for cond, key in _COND_KEYS:
            primal = m[key]["primal"]
            dual   = m[key]["dual"]
            for metric in _PRIMAL_METRICS:
                if metric in primal:
                    prim_rows.append({"condition": cond, "seed": seed,
                                      "metric": metric, "value": primal[metric]})
            dual_rows.append({"condition": cond, "seed": seed,
                              "value": dual["accuracy"]})
            parse_rows.append({"task": "Primal", "condition": cond, "seed": seed,
                               "value": primal["parse_rate"]})
            parse_rows.append({"task": "Dual", "condition": cond, "seed": seed,
                               "value": dual["parse_rate"]})
    df_primal = pd.DataFrame(prim_rows)
    if not df_primal.empty:
        df_primal["Metric"] = df_primal["metric"].map(_PRIMAL_LABELS)
    return df_primal, pd.DataFrame(dual_rows), pd.DataFrame(parse_rows)


# ---------------------------------------------------------------------------
# Reward-curve frame from reward_components "total" (one row per seed per step)
# ---------------------------------------------------------------------------

_REWARD_CONDS = [("No Dual", "No Dual"), ("Dual", "Dual (combined)")]


def build_reward_frame(runs):
    rows = []
    for r in runs:
        comp = r["components"]
        if comp is None:
            continue
        for key, cond_name in _REWARD_CONDS:
            for entry in comp.get(key, []):
                tot = entry.get("total")
                if tot is None or (isinstance(tot, float) and math.isnan(tot)):
                    continue
                rows.append({"step": entry["step"], "reward": tot,
                             "seed": r["seed"], "condition": cond_name})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Cross-seed decomposition frames: per condition, mean & SD across seeds per step
# ---------------------------------------------------------------------------

def build_decomp_frames(runs):
    """For each condition return a DataFrame indexed by step where each base
    component column holds the cross-seed mean and `<col>_std` the cross-seed SD.
    This matches the column convention the ported _draw/_series helpers expect,
    so the only change vs rbio_dual is that the band is the seed spread."""
    out = {}
    for key in ("No Dual", "Dual"):
        frames = []
        for r in runs:
            comp = r["components"]
            if comp is None or not comp.get(key):
                continue
            frames.append(pd.DataFrame(comp[key]))
        if not frames:
            out[key] = pd.DataFrame()
            continue
        allcat = pd.concat(frames, ignore_index=True)
        # Base components = columns that are not 'step' and not a within-batch std.
        base_cols = [c for c in allcat.columns
                     if c != "step" and not c.endswith("_std")]
        grouped = allcat.groupby("step")
        agg = pd.DataFrame({"step": sorted(allcat["step"].unique())}).set_index("step")
        for c in base_cols:
            agg[c] = grouped[c].mean()                  # NaN-skipping (warmup safe)
            agg[f"{c}_std"] = grouped[c].std(ddof=0).fillna(0.0)
        out[key] = agg.reset_index()
    return out


# ---------------------------------------------------------------------------
# Combined metrics.json (cross-seed mean) in rbio_dual's schema
# ---------------------------------------------------------------------------

def build_combined_metrics(runs):
    metrics_list = [r["metrics"] for r in runs if r["metrics"] is not None]
    if not metrics_list:
        return None
    first = metrics_list[0]

    def mean_leaf(key, sub, metric):
        vals = [m[key][sub][metric] for m in metrics_list
                if metric in m[key][sub]]
        return float(np.mean(vals)) if vals else None

    def block(key):
        return {
            "primal": {mtr: mean_leaf(key, "primal", mtr)
                       for mtr in _PRIMAL_METRICS + ["parse_rate"]},
            "dual":   {mtr: mean_leaf(key, "dual", mtr)
                       for mtr in ["accuracy", "parse_rate"]},
        }

    return {
        "parser":   first.get("parser"),
        "length_w": first.get("length_w"),
        "length_m": first.get("length_m"),
        "seeds":    sorted(r["seed"] for r in runs),
        "no_dual":  block("no_dual"),
        "dual":     block("dual"),
    }


# ---------------------------------------------------------------------------
# Plotting (ported from rbio_dual.py, sourcing cross-seed frames)
# ---------------------------------------------------------------------------

def make_plots(runs, df_primal_rewards, df_primal_metrics, df_dual_metrics,
               df_parse_rate, decomp, out_dir, cfg):
    n_runs = len({r["seed"] for r in runs})
    class_w   = cfg["class_weight_yes"]
    length_w  = cfg["length_w"]
    think_p   = cfg["think_target_tokens_primal"]
    think_d   = cfg["think_target_tokens_dual"]

    sns.set_theme(style="whitegrid", palette="Set2")
    _SET2 = sns.color_palette("Set2")
    CONDITION_PALETTE = {
        "No Dual":         _SET2[0],
        "Dual":            _SET2[1],
        "Dual (combined)": _SET2[1],
    }

    # ---- Post-hoc normalization ceilings (identical to rbio_dual) ----
    _EXPECTED_CLASS_W = 0.5 * 1.0 + 0.5 * class_w
    _PRIMAL_CEILING   = 2.0 + 2.0 + length_w
    _DUAL_CEILING     = 4.0 + length_w
    _COMBINED_CEILING = 2.0 + 2.0 * _EXPECTED_CLASS_W + length_w + _DUAL_CEILING
    print(f"[plot-norm] primal ceiling = {_PRIMAL_CEILING:.2f},  "
          f"combined ceiling = {_COMBINED_CEILING:.2f}  (E[class_w]={_EXPECTED_CLASS_W:.2f})")

    if not df_primal_rewards.empty:
        df_primal_rewards = df_primal_rewards.copy()
        df_primal_rewards["reward_raw"] = df_primal_rewards["reward"]
        _denom = df_primal_rewards["condition"].map({
            "No Dual":         _PRIMAL_CEILING,
            "Dual (combined)": _COMBINED_CEILING,
        })
        df_primal_rewards["reward"] = df_primal_rewards["reward_raw"] / _denom

    # --- Plot 1: reward curves ---
    fig, ax = plt.subplots(figsize=(8, 4))
    if not df_primal_rewards.empty:
        sns.lineplot(data=df_primal_rewards, x="step", y="reward",
                     hue="condition", palette=CONDITION_PALETTE,
                     errorbar="sd", ax=ax)
    ax.set_title("Training Reward (primal + dual combined for Dual condition)")
    ax.set_xlabel("Training Step"); ax.set_ylabel("Mean Reward (normalized)")
    fig.suptitle(f"Training Reward (mean $\\pm$ 1 SD, n={n_runs} seeds; normalized post-hoc)")
    fig.tight_layout()
    fig.savefig(out_dir / "plot_reward_curves.pdf", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: plot_reward_curves.pdf")

    # --- Plot 2: primal held-out classification metrics ---
    if not df_primal_metrics.empty:
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.barplot(data=df_primal_metrics, x="Metric", y="value",
                    hue="condition", palette=CONDITION_PALETTE,
                    errorbar="sd", capsize=0.10, ax=ax)
        ax.set_title(f"Primal Held-out Metrics ({n_runs} seeds, mean $\\pm$ 1 SD)")
        ax.set_ylabel("Score"); ax.set_ylim(0, 1); ax.legend(title="Condition")
        fig.tight_layout()
        fig.savefig(out_dir / "plot_metrics_primal.pdf", dpi=150, bbox_inches="tight")
        plt.close()
        print("Saved: plot_metrics_primal.pdf")

    # --- Plot 3: dual held-out accuracy ---
    if not df_dual_metrics.empty:
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.barplot(data=df_dual_metrics, x="condition", y="value",
                    hue="condition", palette=CONDITION_PALETTE,
                    errorbar="sd", capsize=0.10, ax=ax, legend=False)
        ax.set_title(f"Dual Held-out Accuracy ({n_runs} seeds, mean $\\pm$ 1 SD)")
        ax.set_ylabel("Accuracy"); ax.set_ylim(0, 1)
        fig.tight_layout()
        fig.savefig(out_dir / "plot_metrics_dual.pdf", dpi=150, bbox_inches="tight")
        plt.close()
        print("Saved: plot_metrics_dual.pdf")

    # --- Plot 4: parse_rate ---
    if not df_parse_rate.empty:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.barplot(data=df_parse_rate, x="task", y="value",
                    hue="condition", palette=CONDITION_PALETTE,
                    errorbar="sd", capsize=0.10, ax=ax)
        ax.set_title(f"Parse Rate ({n_runs} seeds, mean $\\pm$ 1 SD)")
        ax.set_ylabel("Fraction parseable"); ax.set_ylim(0, 1)
        ax.legend(title="Condition")
        fig.tight_layout()
        fig.savefig(out_dir / "plot_parse_rate.pdf", dpi=150, bbox_inches="tight")
        plt.close()
        print("Saved: plot_parse_rate.pdf")

    # --- Plot 5: reward distribution, final 20% of steps ---
    fig, ax = plt.subplots(figsize=(6, 4))
    if not df_primal_rewards.empty:
        mx = df_primal_rewards["step"].max()
        sns.boxplot(data=df_primal_rewards[df_primal_rewards["step"] >= mx * 0.8],
                    x="condition", y="reward",
                    hue="condition", palette=CONDITION_PALETTE,
                    ax=ax, legend=False)
    ax.set_title("Final 20% reward (normalized)")
    ax.set_ylabel("Reward (normalized)")
    fig.tight_layout()
    fig.savefig(out_dir / "plot_reward_distribution.pdf", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: plot_reward_distribution.pdf")

    # ===================================================================
    # Reward decomposition (mean +/- cross-seed std)
    # ===================================================================
    DECOMP_DIR = out_dir / "reward_decomposition"
    DECOMP_DIR.mkdir(parents=True, exist_ok=True)
    _BRANCH_COLOR = {"No Dual": _SET2[0], "Dual": _SET2[1]}
    _BRANCH_SLUG  = {"No Dual": "nodual", "Dual": "dual"}

    def _draw(ax, cond, aspect, color, label, lw=1.5, zorder=2):
        df = decomp.get(cond)
        if df is None or df.empty or aspect not in df.columns:
            return False
        m = df[aspect].to_numpy(dtype=float)
        if np.all(np.isnan(m)):
            return False
        x = df["step"].to_numpy()
        s = (df[f"{aspect}_std"].to_numpy(dtype=float)
             if f"{aspect}_std" in df.columns else np.zeros_like(m))
        ax.plot(x, m, color=color, label=label, lw=lw, zorder=zorder)
        ax.fill_between(x, m - s, m + s, color=color, alpha=0.18, zorder=zorder - 1)
        return True

    def _comp_cols(cond):
        df = decomp.get(cond)
        if df is None or df.empty:
            return []
        return [c for c in df.columns
                if c != "step" and not c.endswith("_std") and c not in _DIAG_COLS]

    _SHARED = ["format", "mention", "answer", "length_bonus"]
    _REST_ORDER = ["total", "primal_total", "dual_total",
                   "dual_format", "dual_mention", "dual_answer", "dual_length"]

    for comp in _SHARED:
        fig, (axL, axR) = plt.subplots(1, 2, sharey=True, figsize=(11, 4))
        for ax, cond in ((axL, "No Dual"), (axR, "Dual")):
            drew = _draw(ax, cond, comp, _BRANCH_COLOR[cond], cond)
            ax.set_title(f"{cond}" + ("" if drew else " (n/a)"))
            ax.set_xlabel("Training step")
        axL.set_ylabel("mean $\\pm$ std")
        fig.suptitle(f"Reward component: {comp} (shared)")
        fig.tight_layout()
        fig.savefig(DECOMP_DIR / f"shared_{comp}.pdf", dpi=150, bbox_inches="tight")
        plt.close()
    print(f"Saved: {len(_SHARED)} shared_*.pdf to {DECOMP_DIR}")

    _n_rest = 0
    for cond in ("No Dual", "Dual"):
        remaining = [c for c in _REST_ORDER if c in _comp_cols(cond)]
        for comp in remaining:
            fig, ax = plt.subplots(figsize=(7, 4))
            drew = _draw(ax, cond, comp, _BRANCH_COLOR[cond], comp)
            if not drew:
                plt.close(); continue
            ax.set_title(f"{cond} - {comp} (mean $\\pm$ std)")
            ax.set_xlabel("Training step"); ax.set_ylabel("Component value")
            fig.tight_layout()
            fig.savefig(DECOMP_DIR / f"{_BRANCH_SLUG[cond]}_{comp}.pdf",
                        dpi=150, bbox_inches="tight")
            plt.close(); _n_rest += 1
    print(f"Saved: {_n_rest} per-branch component PDFs to {DECOMP_DIR}")

    for cond in ("No Dual", "Dual"):
        cols = _comp_cols(cond)
        if not cols:
            continue
        others = [c for c in cols if c != "total"]
        fig, ax = plt.subplots(figsize=(9, 5))
        palette = sns.color_palette("husl", max(len(others), 1))
        for color, comp in zip(palette, others):
            _draw(ax, cond, comp, color, comp, lw=1.3)
        _draw(ax, cond, "total", "black", "total (reward)", lw=2.6, zorder=5)
        ax.set_title(f"{cond}: reward learning curve + components (mean $\\pm$ std)")
        ax.set_xlabel("Training step"); ax.set_ylabel("Value")
        ax.legend(fontsize=8, ncol=2)
        fig.tight_layout()
        fig.savefig(DECOMP_DIR / f"overview_{_BRANCH_SLUG[cond]}.pdf",
                    dpi=150, bbox_inches="tight")
        plt.close()
    print(f"Saved: overview_nodual.pdf, overview_dual.pdf to {DECOMP_DIR}")

    # ===================================================================
    # Diagnostics
    # ===================================================================
    DIAG_DIR = out_dir / "diagnostics"
    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    _dual_df   = decomp.get("Dual", pd.DataFrame())
    _nodual_df = decomp.get("No Dual", pd.DataFrame())

    def _series(df, col):
        if df is None or df.empty or col not in df.columns:
            return None
        m = df[col].to_numpy(dtype=float)
        mask = ~np.isnan(m)
        if not mask.any():
            return None
        x = df["step"].to_numpy()[mask]
        s = (df[f"{col}_std"].to_numpy(dtype=float)[mask]
             if f"{col}_std" in df.columns else np.zeros(int(mask.sum())))
        return x, m[mask], s

    # 1) Think-token length over training vs targets.
    fig, ax = plt.subplots(figsize=(8, 4.5))
    _drew_any = False
    for _df, _col, _color, _label in (
        (_dual_df,   "dual_think_tokens",   _SET2[1], "Dual run - dual think"),
        (_dual_df,   "primal_think_tokens", _SET2[2], "Dual run - primal think"),
        (_nodual_df, "primal_think_tokens", _SET2[0], "No-Dual - primal think"),
    ):
        _ser = _series(_df, _col)
        if _ser is None:
            continue
        _x, _m, _s = _ser
        ax.plot(_x, _m, color=_color, label=_label, lw=1.8)
        ax.fill_between(_x, _m - _s, _m + _s, color=_color, alpha=0.15)
        _drew_any = True
    ax.axhline(think_p, ls="--", color="grey", lw=1, label=f"primal target ({think_p})")
    ax.axhline(think_d, ls=":", color="black", lw=1, label=f"dual target ({think_d})")
    ax.set_title("Think-token length over training (mean $\\pm$ std)")
    ax.set_xlabel("Training step"); ax.set_ylabel("Think tokens")
    if _drew_any:
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(DIAG_DIR / "diag_think_tokens.pdf", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: diagnostics/diag_think_tokens.pdf")

    # 2) dual_answer tier composition over training.
    _tier_cols = ["dual_ans_t10", "dual_ans_t05", "dual_ans_t02", "dual_ans_t00"]
    if (not _dual_df.empty and all(c in _dual_df.columns for c in _tier_cols)
            and not _dual_df[_tier_cols].isna().all().all()):
        _d = _dual_df.dropna(subset=_tier_cols)
        if not _d.empty:
            fig, ax = plt.subplots(figsize=(8, 4.5))
            _x = _d["step"].to_numpy()
            _bands = [_d[c].to_numpy(dtype=float) for c in _tier_cols]
            ax.stackplot(_x, *_bands,
                         labels=["1.0 (in <answer>)", "0.5 (after </think>)",
                                 "0.2 (mentioned)", "0.0 (absent)"],
                         colors=[_SET2[1], _SET2[2], _SET2[5], "lightgrey"], alpha=0.85)
            ax.set_title("dual_answer tier composition over training")
            ax.set_xlabel("Training step"); ax.set_ylabel("Fraction of batch")
            ax.set_ylim(0, 1); ax.margins(x=0)
            ax.legend(fontsize=8, loc="upper right")
            fig.tight_layout()
            fig.savefig(DIAG_DIR / "diag_dual_answer_tiers.pdf", dpi=150, bbox_inches="tight")
            plt.close()
            print("Saved: diagnostics/diag_dual_answer_tiers.pdf")

    # 3) Primal yes-fraction vs dual_answer mean.
    _sy_d = _series(_dual_df, "primal_frac_yes")
    _sa   = _series(_dual_df, "dual_answer")
    if _sy_d is not None and _sa is not None:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        _x, _m, _ = _sy_d
        ax.plot(_x, _m, color=_SET2[1], lw=1.8, label="Dual run - primal frac 'yes'")
        _sy_n = _series(_nodual_df, "primal_frac_yes")
        if _sy_n is not None:
            _xn, _mn, _ = _sy_n
            ax.plot(_xn, _mn, color=_SET2[0], lw=1.5, ls="--", label="No-Dual - primal frac 'yes'")
        ax.axhline(0.5, ls=":", color="grey", lw=1)
        ax.set_xlabel("Training step"); ax.set_ylabel("Primal fraction 'yes'")
        ax.set_ylim(0, 1)
        ax2 = ax.twinx()
        _xa, _ma, _sa_s = _sa
        ax2.plot(_xa, _ma, color="black", lw=2.2, label="Dual run - dual_answer (mean)")
        ax2.fill_between(_xa, _ma - _sa_s, _ma + _sa_s, color="black", alpha=0.10)
        ax2.set_ylabel("dual_answer (mean)")
        _h1, _l1 = ax.get_legend_handles_labels()
        _h2, _l2 = ax2.get_legend_handles_labels()
        ax.legend(_h1 + _h2, _l1 + _l2, fontsize=8, loc="best")
        ax.set_title("Primal yes-rate vs dual_answer (collapse coupling)")
        fig.tight_layout()
        fig.savefig(DIAG_DIR / "diag_primal_yes_vs_dual_answer.pdf", dpi=150, bbox_inches="tight")
        plt.close()
        print("Saved: diagnostics/diag_primal_yes_vs_dual_answer.pdf")


# ---------------------------------------------------------------------------
# Config resolution for plot constants (run_config preferred, sane fallbacks)
# ---------------------------------------------------------------------------

def resolve_plot_cfg(runs):
    rc = next((r["run_config"] for r in runs if r["run_config"]), None)
    metr = next((r["metrics"] for r in runs if r["metrics"]), {})
    def get(key, default):
        if rc and key in rc and rc[key] is not None:
            return rc[key]
        return default
    return {
        "class_weight_yes":           float(get("class_weight_yes", 3.0)),
        "length_w":                   float(get("length_w", metr.get("length_w", 1.0))),
        "think_target_tokens_primal": int(get("think_target_tokens_primal", 90)),
        "think_target_tokens_dual":   int(get("think_target_tokens_dual", 150)),
    }


def main():
    ap = argparse.ArgumentParser(
        description="Aggregate per-seed rbio_dual runs into cross-seed plots + metrics.")
    ap.add_argument("--parent", required=True,
                    help="Directory containing per-seed subdirs (each with results/).")
    ap.add_argument("--out", default=None,
                    help="Output directory (default: <parent>/aggregated).")
    ap.add_argument("--glob", default="seed_*",
                    help="Glob for per-seed subdirs under --parent (default: seed_*).")
    args = ap.parse_args()

    parent = Path(args.parent).resolve()
    out_dir = Path(args.out).resolve() if args.out else parent / "aggregated"
    out_dir.mkdir(parents=True, exist_ok=True)

    runs = discover_runs(parent, args.glob)
    if not runs:
        raise SystemExit(f"No per-seed runs found under {parent}/{args.glob}/results")
    seeds = [r["seed"] for r in runs]
    print(f"Found {len(runs)} seed run(s): {seeds}")
    for r in runs:
        have = [n for n, k in (("metrics", "metrics"), ("components", "components"),
                               ("config", "run_config")) if r[k] is not None]
        print(f"  seed {r['seed']:>5}  {r['dir']}  [{', '.join(have)}]")

    cfg = resolve_plot_cfg(runs)

    df_primal_metrics, df_dual_metrics, df_parse_rate = build_metric_frames(runs)
    df_primal_rewards = build_reward_frame(runs)
    decomp = build_decomp_frames(runs)

    if not df_primal_metrics.empty:
        print("\nPrimal metrics summary (across seeds):")
        print(df_primal_metrics.groupby(["condition", "metric"])["value"].describe().round(3))

    make_plots(runs, df_primal_rewards, df_primal_metrics, df_dual_metrics,
               df_parse_rate, decomp, out_dir, cfg)

    combined = build_combined_metrics(runs)
    if combined is not None:
        with open(out_dir / "metrics.json", "w") as f:
            json.dump(combined, f, indent=2)
        print(f"\nSaved cross-seed metrics.json to {out_dir / 'metrics.json'}")

    print(f"\nAll aggregated outputs written to {out_dir}")


if __name__ == "__main__":
    main()
