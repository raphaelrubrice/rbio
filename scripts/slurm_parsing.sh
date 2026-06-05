#!/bin/bash
#SBATCH --job-name=rbio_parsing
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --nice=1000
#SBATCH --time=04:00:00
#SBATCH --mem=64G
#SBATCH --partition=gpu_p
#SBATCH --qos=gpu_normal
#SBATCH --constraint="a100_80gb|a100_40gb|h100_80gb"
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err

# Parsing comparison: current regex parsers vs xFinder on simulated completions.
#
# Runs compare_parsing_xfinder.py inside the rbio1 enroot container on a SINGLE
# GPU (the 0.5B xFinder is light; the GPU just speeds up extraction). The first
# run downloads the xFinder weights from HuggingFace into a persisted HF cache
# under $HOME so re-runs are offline-fast.
#
# Submit with:  sbatch slurm_parsing.sh

# --- repo root + local cluster paths -------------------------------------
# Resolve the repo root from this script's own location (scripts/ sits one
# level below the repo root), then load untracked cluster-specific paths from
# env.local.sh: CONTAINER_IMAGE, CONTAINER_VENV, CONTAINER_APP_DIR (see
# env.local.sh.example). This keeps absolute cluster paths out of git.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RBIO_DIR="$(dirname "$SCRIPT_DIR")"
source "$RBIO_DIR/env.local.sh"
RESULTS_DIR="$RBIO_DIR/results_parsing_xfinder"
mkdir -p "$RESULTS_DIR"

echo "Results dir: $RESULTS_DIR"

# Create required temporary directories
mkdir -p /localscratch/$USER/enroot/tmp

if enroot list | grep -qx rbio1; then
    echo "Container rbio1 already exists, reusing."
else
    echo "Creating container rbio1..."
    enroot create --name rbio1 "$CONTAINER_IMAGE"
fi

enroot start --root --rw --env RBIO_DIR="$RBIO_DIR" --env CONTAINER_APP_DIR="$CONTAINER_APP_DIR" --env CONTAINER_VENV="$CONTAINER_VENV" \
  --env HF_HOME="$HOME/.cache/huggingface" \
  --env TRANSFORMERS_CACHE="$HOME/.cache/huggingface" \
  --mount "$HOME:$HOME" rbio1 -- bash -ce '
  source "$CONTAINER_VENV"
  echo "Copying to $CONTAINER_APP_DIR..."
  cp $RBIO_DIR/rbio_dual.py $CONTAINER_APP_DIR/.
  cp -r $RBIO_DIR/training $CONTAINER_APP_DIR/.
  cp -r $RBIO_DIR/data $CONTAINER_APP_DIR/.
  cp -r $RBIO_DIR/PerturbQA $CONTAINER_APP_DIR/.
  cp -r $RBIO_DIR/sft_traces $CONTAINER_APP_DIR/.
  cp $RBIO_DIR/*.py $CONTAINER_APP_DIR/.
  echo "Done copying."
  mkdir -p "$HF_HOME"

  python "$RBIO_DIR/analysis/compare_parsing_xfinder.py" --n 200
  echo "PYTHON_EXIT_CODE=$?"
'

echo "Enroot returned: $?"

# Cleanup
echo "Running cleanup..."
rm -rf /localscratch/$USER/enroot
enroot remove -f rbio1 2>/dev/null
echo "Cleanup done."

echo "Script ending now."
exit 0
