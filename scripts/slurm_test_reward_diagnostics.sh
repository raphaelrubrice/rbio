#!/bin/bash
#SBATCH --job-name=rbio_test_enroot_job
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --nice=1000
#SBATCH --time=1:00:00
#SBATCH --mem=128G
#SBATCH --partition=gpu_p
#SBATCH --qos=gpu_normal
#SBATCH --constraint="a100_80gb|a100_40gb|h100_80gb"
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err

# Print every command for debugging
# set -x 

# Create required temporary directories
# --- repo root + local cluster paths -------------------------------------
# Resolve the repo root from this script's own location (scripts/ sits one
# level below the repo root), then load untracked cluster-specific paths from
# env.local.sh: CONTAINER_IMAGE, CONTAINER_VENV, CONTAINER_APP_DIR (see
# env.local.sh.example). This keeps absolute cluster paths out of git.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RBIO_DIR="$(dirname "$SCRIPT_DIR")"
source "$RBIO_DIR/env.local.sh"
mkdir -p /localscratch/$USER/enroot/tmp

if enroot list | grep -qx rbio1_test; then
    echo "Container rbio1_test already exists, reusing."
else
    echo "Creating container rbio1_test..."
    enroot create --name rbio1_test "$CONTAINER_IMAGE"
fi
enroot start --root --rw --env RBIO_DIR="$RBIO_DIR" --env CONTAINER_APP_DIR="$CONTAINER_APP_DIR" --env CONTAINER_VENV="$CONTAINER_VENV" --mount "$HOME:$HOME" rbio1_test -- bash -ce '
  source "$CONTAINER_VENV"
  python $RBIO_DIR/analysis/test_reward_diagnostics.py
  echo "PYTHON_EXIT_CODE=$?"
'

echo "Enroot returned: $?"

# Cleanup
echo "Running cleanup..."
rm -rf /localscratch/$USER/enroot
enroot remove -f rbio1_test 2>/dev/null
echo "Cleanup done."

echo "Script ending now."
exit 0