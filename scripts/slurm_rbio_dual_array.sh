#!/bin/bash
#SBATCH --job-name=rbio_seed_array
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --nice=1000
#SBATCH --time=24:00:00
#SBATCH --mem=128G
#SBATCH --partition=gpu_p
#SBATCH --qos=gpu_normal
#SBATCH --constraint="a100_80gb|a100_40gb|h100_80gb"
#SBATCH --array=0-2
# NOTE: no --output/--error here so they default to slurm-%A_%a.out in the
# submit directory (the parent dir is only known at runtime, not at directive
# time). Override on the command line with `sbatch --output=...` if you prefer.
# The --array=0-2 directive is the fallback for a direct `sbatch` of this script
# (matches the 3-seed default). submit_seed_sweep.sh overrides it with
# --array=0-<n-1> to match the seed count it resolves from the config.

# One seed per array task, each well inside the gpu_normal 1-day cap (no
# preemption risk). Per-seed results land in <parent>/seed_<seed>/results and are
# combined afterward by aggregate_seeds.py (see slurm_aggregate_seeds.sh /
# submit_seed_sweep.sh).
#
# Usage:
#   sbatch slurm_rbio_dual_array.sh --config <abs path to *_3seed.json> --parent <dir> [extra rbio_dual flags]
#
# The 3-seed config supplies model/steps/eval; --seeds (below) overrides its seed
# list to a single seed per task (CLI beats config in rbio_dual's resolver).

# --- repo root + local cluster paths -------------------------------------
# Resolve the repo root from this script's own location (scripts/ sits one
# level below the repo root), then load untracked cluster-specific paths from
# env.local.sh: CONTAINER_IMAGE, CONTAINER_VENV, CONTAINER_APP_DIR (see
# env.local.sh.example). This keeps absolute cluster paths out of git.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RBIO_DIR="$(dirname "$SCRIPT_DIR")"
source "$RBIO_DIR/env.local.sh"
set -e

CONFIG="$RBIO_DIR/configs/4B_long_3seed.json"   # default; override with --config
PARENT=""                                        # required; set with --parent

EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)   CONFIG="$2"; shift 2 ;;
    --config=*) CONFIG="${1#*=}"; shift ;;
    --parent)   PARENT="$2"; shift 2 ;;
    --parent=*) PARENT="${1#*=}"; shift ;;
    *)          EXTRA_ARGS+=("$1"); shift ;;
  esac
done

if [[ -z "$PARENT" ]]; then
  echo "ERROR: --parent <dir> is required." >&2
  exit 1
fi
if [[ ! -f "$CONFIG" ]]; then
  echo "ERROR: config not found: $CONFIG" >&2
  exit 1
fi

# Seeds: default (62 123 7), overridden by the config's "seeds" field if present.
DEFAULT_SEEDS=(62 123 7)
if jq -e '.seeds' "$CONFIG" >/dev/null 2>&1; then
  SEEDS=($(jq -r '.seeds[]' "$CONFIG"))
else
  SEEDS=("${DEFAULT_SEEDS[@]}")
fi
SEED="${SEEDS[$SLURM_ARRAY_TASK_ID]}"
if [[ -z "$SEED" ]]; then
  echo "ERROR: no seed for array task $SLURM_ARRAY_TASK_ID (resolved ${#SEEDS[@]} seeds: ${SEEDS[*]}). Check --array vs the config's seed count." >&2
  exit 1
fi
LOG_DIR="$PARENT/seed_$SEED/run.py"   # rbio_dual writes results next to this -> seed_<seed>/results
RESULTS_DIR="$PARENT/seed_$SEED/results"
mkdir -p "$RESULTS_DIR"

echo "Array task $SLURM_ARRAY_TASK_ID  |  seed=$SEED"
echo "  config : $CONFIG"
echo "  log dir: $LOG_DIR"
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

# CONFIG/SEED/LOG_DIR exported into the container; CONFIG is an absolute path under
# $HOME, which is bind-mounted, so rbio_dual reads it directly (no CFG_DIR copy).
enroot start --root --rw --env RBIO_DIR="$RBIO_DIR" --env CONTAINER_APP_DIR="$CONTAINER_APP_DIR" --env CONTAINER_VENV="$CONTAINER_VENV" \
  --env LOG_DIR="$LOG_DIR" --env CONFIG="$CONFIG" --env SEED="$SEED" \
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
  python $CONTAINER_APP_DIR/rbio_dual.py --log "$LOG_DIR" --config "$CONFIG" --seeds "$SEED" "$@"
  echo "PYTHON_EXIT_CODE=$?"
' bash "${EXTRA_ARGS[@]}"

echo "Enroot returned: $?"

# Optional: free disk by dropping the (large, esp. 4B) checkpoints. Commented out
# by default so the trained model is kept.
# rm -rf "$RESULTS_DIR/checkpoints"

echo "Running cleanup..."
enroot remove -f "$CONTAINER" 2>/dev/null
rm -rf "$SCRATCH"
echo "Cleanup done. Seed $SEED task ending."
exit 0
