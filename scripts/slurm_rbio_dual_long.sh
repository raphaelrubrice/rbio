#!/bin/bash
#SBATCH --job-name=enroot_rbio_long_job
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --nice=1000
#SBATCH --time=72:00:00
#SBATCH --mem=128G
#SBATCH --partition=gpu_p
#SBATCH --qos=gpu_normal
#SBATCH --constraint="a100_80gb|a100_40gb|h100_80gb"
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err

# Print every command for debugging
# set -x

# --- repo root + local cluster paths -------------------------------------
# Resolve the repo root from this script's own location (scripts/ sits one
# level below the repo root), then load untracked cluster-specific paths from
# env.local.sh: CONTAINER_IMAGE, CONTAINER_VENV, CONTAINER_APP_DIR (see
# env.local.sh.example). This keeps absolute cluster paths out of git.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RBIO_DIR="$(dirname "$SCRIPT_DIR")"
source "$RBIO_DIR/env.local.sh"
LOG_DIR="$RBIO_DIR/results_long"
CFG_DIR="$RBIO_DIR/configs"
EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --log)    LOG_DIR="$2"; shift 2 ;;
    --log=*)  LOG_DIR="${1#*=}"; shift ;;
    *)        EXTRA_ARGS+=("$1"); shift ;;
  esac
done
echo "Using log/output directory: $LOG_DIR"
echo "Extra args forwarded to Python: ${EXTRA_ARGS[*]}"

# Create required temporary directories
mkdir -p /localscratch/$USER/enroot/tmp

if enroot list | grep -qx rbio1; then
    echo "Container rbio1 already exists, reusing."
else
    echo "Creating container rbio1..."
    enroot create --name rbio1 "$CONTAINER_IMAGE"
fi
enroot start --root --rw --env RBIO_DIR="$RBIO_DIR" --env CONTAINER_APP_DIR="$CONTAINER_APP_DIR" --env CONTAINER_VENV="$CONTAINER_VENV" --env LOG_DIR="$LOG_DIR" --mount "$HOME:$HOME" rbio1 -- bash -ce '
  source "$CONTAINER_VENV"
  echo "Copying to $CONTAINER_APP_DIR..."
  cp $RBIO_DIR/rbio_dual.py $CONTAINER_APP_DIR/.
  cp -r $RBIO_DIR/training $CONTAINER_APP_DIR/.
  cp -r $RBIO_DIR/data $CONTAINER_APP_DIR/.
  cp -r $RBIO_DIR/PerturbQA $CONTAINER_APP_DIR/.
  cp -r $RBIO_DIR/sft_traces $CONTAINER_APP_DIR/.
  cp $RBIO_DIR/*.py $CONTAINER_APP_DIR/.
  echo "Done copying."
  python $CONTAINER_APP_DIR/rbio_dual.py --log "$LOG_DIR" --config "$CFG_DIR/4B_long_3seed.json" $@"
  echo "PYTHON_EXIT_CODE=$?"
' bash "${EXTRA_ARGS[@]}"

echo "Enroot returned: $?"

# Cleanup
echo "Running cleanup..."
rm -rf /localscratch/$USER/enroot
enroot remove -f rbio1 2>/dev/null
echo "Cleanup done."

echo "Script ending now."
exit 0