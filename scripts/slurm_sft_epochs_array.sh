#!/bin/bash
#SBATCH --job-name=rbio_sft_epochs
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --nice=1000
#SBATCH --time=24:00:00
#SBATCH --mem=128G
#SBATCH --partition=gpu_p
#SBATCH --qos=gpu_normal
#SBATCH --constraint="a100_80gb|a100_40gb|h100_80gb"
#SBATCH --array=0-4
# Condition-wise parallelization for the SFT-epochs sweep.
#
# One array task per SFT-epochs value in EPOCHS=(1 2 3 5 10). Each task runs all
# of its seeds *sequentially* inside a single GPU job (so 5 tasks => 5 concurrent
# jobs, well inside the gpu_normal 16-run cap, unlike 5x5=25 seed-level tasks).
#
# Per-seed results land in <exp_root>/sft_epochs_<N>/seed_<seed>/results and are
# combined afterward by aggregate_seeds.py (per condition) + plot_sft_epochs.py
# (across conditions). See slurm_sft_epochs_agg.sh / submit_sft_epochs_sweep.sh.
#
# Usage:
#   sbatch slurm_sft_epochs_array.sh --config <abs path to SFT config> --exp_root <dir> [extra rbio_dual flags]
#
# The config supplies model/steps/eval/seeds and "use_sft": 1; --sft_epochs is
# added per task (CLI beats config in rbio_dual's resolver).

# --- repo root + local cluster paths -------------------------------------
# Resolve the repo root from this script's own location (scripts/ sits one
# level below the repo root), then load untracked cluster-specific paths from
# env.local.sh: CONTAINER_IMAGE, CONTAINER_VENV, CONTAINER_APP_DIR (see
# env.local.sh.example). This keeps absolute cluster paths out of git.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RBIO_DIR="$(dirname "$SCRIPT_DIR")"
source "$RBIO_DIR/env.local.sh"
set -e

CONFIG="$RBIO_DIR/configs/SFT_no_length_bonus.json"   # default; override with --config
EXP_ROOT=""                                            # required; set with --exp_root

EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)     CONFIG="$2"; shift 2 ;;
    --config=*)   CONFIG="${1#*=}"; shift ;;
    --exp_root)   EXP_ROOT="$2"; shift 2 ;;
    --exp_root=*) EXP_ROOT="${1#*=}"; shift ;;
    *)            EXTRA_ARGS+=("$1"); shift ;;
  esac
done

if [[ -z "$EXP_ROOT" ]]; then
  echo "ERROR: --exp_root <dir> is required." >&2
  exit 1
fi
if [[ ! -f "$CONFIG" ]]; then
  echo "ERROR: config not found: $CONFIG" >&2
  exit 1
fi

# SFT-epochs grid: one value per array task (must match --array range).
EPOCHS=(1 2 3 5 10)
SFT_EPOCHS="${EPOCHS[$SLURM_ARRAY_TASK_ID]}"
if [[ -z "$SFT_EPOCHS" ]]; then
  echo "ERROR: no SFT-epochs value for array task $SLURM_ARRAY_TASK_ID (grid: ${EPOCHS[*]}). Check --array vs the grid size." >&2
  exit 1
fi

# Seeds: default (62 123 7), overridden by the config's "seeds" field if present.
DEFAULT_SEEDS=(62 123 7)
if jq -e '.seeds' "$CONFIG" >/dev/null 2>&1; then
  SEEDS=($(jq -r '.seeds[]' "$CONFIG"))
else
  SEEDS=("${DEFAULT_SEEDS[@]}")
fi

COND_ROOT="$EXP_ROOT/sft_epochs_$SFT_EPOCHS"

echo "Array task $SLURM_ARRAY_TASK_ID  |  sft_epochs=$SFT_EPOCHS"
echo "  config : $CONFIG"
echo "  seeds  : ${SEEDS[*]}"
echo "  out    : $COND_ROOT/seed_<seed>/results"
echo "  extra  : ${EXTRA_ARGS[*]}"

# Per-task container + scratch so concurrent array tasks never collide.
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

# One container per job; the seed loop runs *inside* it so create/copy/remove
# happens once per condition (not once per seed). SEEDS is passed as a single
# space-joined string and re-split inside the container.
enroot start --root --rw --env RBIO_DIR="$RBIO_DIR" --env CONTAINER_APP_DIR="$CONTAINER_APP_DIR" --env CONTAINER_VENV="$CONTAINER_VENV" \
  --env CONFIG="$CONFIG" --env COND_ROOT="$COND_ROOT" \
  --env SFT_EPOCHS="$SFT_EPOCHS" --env SEEDS_STR="${SEEDS[*]}" \
  --mount "$HOME:$HOME" "$CONTAINER" -- bash -ce '
  source "$CONTAINER_VENV"
  echo "Copying to $CONTAINER_APP_DIR..."
  cp $RBIO_DIR/rbio_dual.py $CONTAINER_APP_DIR/.
  cp -r $RBIO_DIR/training $CONTAINER_APP_DIR/.
  cp -r $RBIO_DIR/data $CONTAINER_APP_DIR/.
  cp -r $RBIO_DIR/PerturbQA $CONTAINER_APP_DIR/.
  cp -r $RBIO_DIR/sft_traces $CONTAINER_APP_DIR/.
  cp $RBIO_DIR/*.py $CONTAINER_APP_DIR/.
  echo "Done copying."
  for SEED in $SEEDS_STR; do
    LOG_DIR="$COND_ROOT/seed_$SEED/run.py"
    RES="$COND_ROOT/seed_$SEED/results"
    if [ -f "$RES/metrics.json" ]; then
      echo "=== sft_epochs=$SFT_EPOCHS seed=$SEED: metrics.json exists, skipping (resumable) ==="
      continue
    fi
    mkdir -p "$RES"
    echo "=== sft_epochs=$SFT_EPOCHS seed=$SEED: training ==="
    set +e
    python $CONTAINER_APP_DIR/rbio_dual.py --log "$LOG_DIR" --config "$CONFIG" \
        --seeds "$SEED" --sft_epochs "$SFT_EPOCHS" "$@"
    echo "PYTHON_EXIT_CODE=$? (sft_epochs=$SFT_EPOCHS seed=$SEED)"
    set -e
  done
' bash "${EXTRA_ARGS[@]}"

echo "Enroot returned: $?"

echo "Running cleanup..."
enroot remove -f "$CONTAINER" 2>/dev/null
rm -rf "$SCRATCH"
echo "Cleanup done. sft_epochs=$SFT_EPOCHS task ending."
exit 0
