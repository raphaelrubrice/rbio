#!/bin/bash
#SBATCH --job-name=rbio_sft_epochs_agg
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --nice=1000
#SBATCH --time=00:30:00
#SBATCH --mem=32G
#SBATCH --partition=gpu_p
#SBATCH --qos=gpu_priority
#SBATCH --constraint="a100_80gb|a100_40gb|h100_80gb"
# No --output/--error: defaults to slurm-%j.out in the submit dir (exp_root only
# known at runtime). The GPU is requested only to get the enroot container's
# pandas/seaborn/matplotlib; the aggregation itself is CPU-only and quick.

# Per-condition cross-seed aggregation (aggregate_seeds.py) for each
# <exp_root>/sft_epochs_* dir, then the cross-condition grouped bar plots +
# summary_stats.csv (plot_sft_epochs.py). Run after the condition array finishes:
#   sbatch --dependency=afterok:<arrayjobid> slurm_sft_epochs_agg.sh --exp_root <dir>

# --- repo root + local cluster paths -------------------------------------
# Resolve the repo root from this script's own location (scripts/ sits one
# level below the repo root), then load untracked cluster-specific paths from
# env.local.sh: CONTAINER_IMAGE, CONTAINER_VENV, CONTAINER_APP_DIR (see
# env.local.sh.example). This keeps absolute cluster paths out of git.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RBIO_DIR="$(dirname "$SCRIPT_DIR")"
source "$RBIO_DIR/env.local.sh"
set -e

EXP_ROOT=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --exp_root)   EXP_ROOT="$2"; shift 2 ;;
    --exp_root=*) EXP_ROOT="${1#*=}"; shift ;;
    *)            echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

if [[ -z "$EXP_ROOT" ]]; then
  echo "ERROR: --exp_root <dir> is required." >&2
  exit 1
fi
echo "Aggregating SFT-epochs sweep under: $EXP_ROOT"

CONTAINER="rbio1_${SLURM_JOB_ID}"
SCRATCH="/localscratch/$USER/enroot_${SLURM_JOB_ID}"
mkdir -p "$SCRATCH/tmp"
export ENROOT_DATA_PATH="$SCRATCH/data"
mkdir -p "$ENROOT_DATA_PATH"

if enroot list | grep -qx "$CONTAINER"; then
    echo "Container $CONTAINER already exists, reusing."
else
    echo "Creating container $CONTAINER..."
    enroot create --name "$CONTAINER" "$CONTAINER_IMAGE"
fi

enroot start --root --rw --env RBIO_DIR="$RBIO_DIR" --env CONTAINER_APP_DIR="$CONTAINER_APP_DIR" --env CONTAINER_VENV="$CONTAINER_VENV" \
  --env EXP_ROOT="$EXP_ROOT" \
  --mount "$HOME:$HOME" "$CONTAINER" -- bash -ce '
  source "$CONTAINER_VENV"
  cp $RBIO_DIR/analysis/aggregate_seeds.py $CONTAINER_APP_DIR/.
  cp $RBIO_DIR/analysis/plot_sft_epochs.py $CONTAINER_APP_DIR/.
  # Per-condition standard plots (mean +/- SD across seeds), one per sft_epochs dir.
  for COND in "$EXP_ROOT"/sft_epochs_*; do
    [ -d "$COND" ] || continue
    echo "=== aggregate_seeds for $COND ==="
    python $CONTAINER_APP_DIR/aggregate_seeds.py --parent "$COND" || echo "WARN: aggregate_seeds failed for $COND"
  done
  # Cross-condition grouped bar plots + summary_stats.csv.
  echo "=== plot_sft_epochs across conditions ==="
  python $CONTAINER_APP_DIR/plot_sft_epochs.py --exp_root "$EXP_ROOT" --out_dir "$EXP_ROOT/comparison"
  echo "AGG_EXIT_CODE=$?"
'

echo "Enroot returned: $?"
echo "Running cleanup..."
enroot remove -f "$CONTAINER" 2>/dev/null
rm -rf "$SCRATCH"
echo "Cleanup done. SFT-epochs aggregation job ending."
exit 0
