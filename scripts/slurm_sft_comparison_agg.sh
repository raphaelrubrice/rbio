#!/bin/bash
#SBATCH --job-name=rbio_sft_agg
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --nice=1000
#SBATCH --time=00:30:00
#SBATCH --mem=32G
#SBATCH --partition=gpu_p
#SBATCH --qos=gpu_priority
#SBATCH --constraint="a100_80gb|a100_40gb|h100_80gb"
# No --output/--error: defaults to slurm-%j.out in the submit dir. The GPU is
# only for the enroot container's pandas/seaborn/matplotlib; work is CPU-only.

# Post-training aggregation for the multi-seed SFT vs No-SFT sweep. Given a base
# dir with arms <base>/no_sft and <base>/sft (each containing seed_*/results),
# produces per-arm cross-seed plots and the cross-arm comparison. Run after both
# seed arrays finish, e.g.
#   sbatch --dependency=afterok:<no_sft_jid>:<sft_jid> slurm_sft_comparison_agg.sh --base <dir>

# --- repo root + local cluster paths -------------------------------------
# Resolve the repo root from this script's own location (scripts/ sits one
# level below the repo root), then load untracked cluster-specific paths from
# env.local.sh: CONTAINER_IMAGE, CONTAINER_VENV, CONTAINER_APP_DIR (see
# env.local.sh.example). This keeps absolute cluster paths out of git.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RBIO_DIR="$(dirname "$SCRIPT_DIR")"
source "$RBIO_DIR/env.local.sh"
set -e

BASE=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --base)   BASE="$2"; shift 2 ;;
    --base=*) BASE="${1#*=}"; shift ;;
    *)        echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

if [[ -z "$BASE" ]]; then
  echo "ERROR: --base <dir> is required." >&2
  exit 1
fi
echo "Aggregating SFT vs No-SFT sweep under: $BASE"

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
  --env BASE="$BASE" \
  --mount "$HOME:$HOME" "$CONTAINER" -- bash -ce '
  source "$CONTAINER_VENV"
  cp $RBIO_DIR/*.py $CONTAINER_APP_DIR/.
  cp "$RBIO_DIR"/analysis/*.py "$CONTAINER_APP_DIR"/.
  echo "=== per-arm cross-seed aggregation (no_sft) ==="
  python $CONTAINER_APP_DIR/aggregate_seeds.py --parent "$BASE/no_sft"
  echo "=== per-arm cross-seed aggregation (sft) ==="
  python $CONTAINER_APP_DIR/aggregate_seeds.py --parent "$BASE/sft"
  echo "=== cross-arm SFT vs No-SFT comparison ==="
  python $CONTAINER_APP_DIR/aggregate_sft_comparison.py \
      --no_sft_parent "$BASE/no_sft" --sft_parent "$BASE/sft" --out "$BASE/comparison"
  echo "AGG_EXIT_CODE=$?"
'

echo "Enroot returned: $?"
echo "Running cleanup..."
enroot remove -f "$CONTAINER" 2>/dev/null
rm -rf "$SCRATCH"
echo "Cleanup done. SFT aggregation job ending."
exit 0
