#!/bin/bash
#SBATCH --job-name=rbio_exp_length
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --nice=1000
#SBATCH --time=24:00:00
#SBATCH --mem=128G
#SBATCH --partition=gpu_p
#SBATCH --qos=gpu_normal
#SBATCH --constraint="a100_80gb|a100_40gb|h100_80gb"
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err

# Length-parameter sweep for rbio_dual.
#
# Runs the full grid {decoupled, coupled} x {0.35, 0.5, 1.0} = 6 configs
# STRICTLY SEQUENTIALLY inside a single job on a SINGLE GPU, so the parameter
# effect is isolated (no two runs ever share the device, and every run sees the
# identical device). After each config the checkpoints are deleted to save disk,
# then plot_exp_length.py aggregates all metrics.json into per-metric heatmaps.
#
# Submit with:  sbatch slurm_exp_length.sh
# NOTE: results_exp_length/ must exist for the SBATCH --output/--error paths;
#       this script also mkdir -p's it defensively below.

# --- repo root + local cluster paths -------------------------------------
# Resolve the repo root from this script's own location (scripts/ sits one
# level below the repo root), then load untracked cluster-specific paths from
# env.local.sh: CONTAINER_IMAGE, CONTAINER_VENV, CONTAINER_APP_DIR (see
# env.local.sh.example). This keeps absolute cluster paths out of git.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RBIO_DIR="$(dirname "$SCRIPT_DIR")"
source "$RBIO_DIR/env.local.sh"
EXP_ROOT="$RBIO_DIR/results_exp_length"
mkdir -p "$EXP_ROOT"

echo "Experiment root: $EXP_ROOT"

# Create required temporary directories
mkdir -p /localscratch/$USER/enroot/tmp

if enroot list | grep -qx rbio1; then
    echo "Container rbio1 already exists, reusing."
else
    echo "Creating container rbio1..."
    enroot create --name rbio1 "$CONTAINER_IMAGE"
fi

enroot start --root --rw --env RBIO_DIR="$RBIO_DIR" --env CONTAINER_APP_DIR="$CONTAINER_APP_DIR" --env CONTAINER_VENV="$CONTAINER_VENV" \
  --env EXP_ROOT="$EXP_ROOT" \
  --mount "$HOME:$HOME" rbio1 -- bash -ce '
  source "$CONTAINER_VENV"

  # ---- Same-GPU guarantee ---------------------------------------------------
  # --gres=gpu:1 already exposes exactly one device. enroot makes it visible
  # WITHOUT setting CUDA_VISIBLE_DEVICES, so we must NOT blindly export it: an
  # empty value hides every GPU (torch then reports CUDA: False). Only pin to the
  # first id when SLURM actually provided a non-empty list (multi-GPU defense).
  if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES%%,*}"
  fi
  echo "Using GPU: CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset: all allocated visible>}"

  modes=(decoupled coupled)
  weights=(0.35 1.0)

  for mode in "${modes[@]}"; do
    for w in "${weights[@]}"; do
      CFG_DIR="$EXP_ROOT/${mode}_lw${w}"
      mkdir -p "$CFG_DIR"
      echo ""
      echo "======================================================================"
      echo "CONFIG  mode=$mode  length_w=$w   (GPU $CUDA_VISIBLE_DEVICES)   $(date)"
      echo "======================================================================"

      # --log parent rule: RESULTS_PATH = parent(--log)/results, so metrics land
      # in $CFG_DIR/results/metrics.json and per-config plots stay separated.
      python "$RBIO_DIR/rbio_dual.py" \
        --log "$CFG_DIR/run" \
        --length_m "$mode" \
        --length_w "$w"
      echo "PYTHON_EXIT_CODE=$?  (mode=$mode w=$w)"

      # Free disk: drop the full-finetune checkpoints once metrics are saved.
      rm -rf "$CFG_DIR/results/checkpoints"
      echo "Removed checkpoints for mode=$mode w=$w"
    done
  done

  echo ""
  echo "=== Aggregating sweep into heatmaps ==="
  python "$RBIO_DIR/analysis/plot_exp_length.py" --exp_root "$EXP_ROOT"
  echo "AGGREGATE_EXIT_CODE=$?"
'

echo "Enroot returned: $?"

# Cleanup
echo "Running cleanup..."
rm -rf /localscratch/$USER/enroot
enroot remove -f rbio1 2>/dev/null
echo "Cleanup done."

echo "Script ending now."
exit 0
