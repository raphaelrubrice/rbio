#!/bin/bash
#SBATCH --job-name=enroot_rbio_parser_ablation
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


# Parser ablation: run rbio_dual TWICE in one job (same GPU, same seed) with the
# regex parser then the xFinder parser, then plot the comparison. Both runs write
# into separate result dirs under $BASE so their metrics.json / timing.json /
# reward_components.json do not collide.
#
# Usage (set sbatch out/err to a file under $BASE):
#   BASE=$RBIO_DIR/results_parser_ablation
#   mkdir -p $BASE
#   sbatch --output=$BASE/slurm.out --error=$BASE/slurm.err \
#          slurm_rbio_parser_ablation.sh --log $BASE
# Any extra flags (e.g. --use_sft, --length_w 0.5) are forwarded to BOTH runs.

# set -x

# --- repo root + local cluster paths -------------------------------------
# Resolve the repo root from this script's own location (scripts/ sits one
# level below the repo root), then load untracked cluster-specific paths from
# env.local.sh: CONTAINER_IMAGE, CONTAINER_VENV, CONTAINER_APP_DIR (see
# env.local.sh.example). This keeps absolute cluster paths out of git.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RBIO_DIR="$(dirname "$SCRIPT_DIR")"
source "$RBIO_DIR/env.local.sh"
BASE="$RBIO_DIR/results_parser_ablation"
EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --log)    BASE="$2"; shift 2 ;;
    --log=*)  BASE="${1#*=}"; shift ;;
    *)        EXTRA_ARGS+=("$1"); shift ;;
  esac
done
echo "Using ablation base directory: $BASE"
echo "Extra args forwarded to BOTH runs: ${EXTRA_ARGS[*]}"

mkdir -p "$BASE/regex" "$BASE/xfinder"

# Create required temporary directories
mkdir -p /localscratch/$USER/enroot/tmp

if enroot list | grep -qx rbio1; then
    echo "Container rbio1 already exists, reusing."
else
    echo "Creating container rbio1..."
    enroot create --name rbio1 "$CONTAINER_IMAGE"
fi
enroot start --root --rw --env RBIO_DIR="$RBIO_DIR" --env CONTAINER_APP_DIR="$CONTAINER_APP_DIR" --env CONTAINER_VENV="$CONTAINER_VENV" --env BASE="$BASE" --mount "$HOME:$HOME" rbio1 -- bash -ce '
  source "$CONTAINER_VENV"
  echo "Copying to $CONTAINER_APP_DIR..."
  cp $RBIO_DIR/rbio_dual.py $CONTAINER_APP_DIR/.
  cp -r $RBIO_DIR/training $CONTAINER_APP_DIR/.
  cp -r $RBIO_DIR/data $CONTAINER_APP_DIR/.
  cp -r $RBIO_DIR/PerturbQA $CONTAINER_APP_DIR/.
  cp -r $RBIO_DIR/sft_traces $CONTAINER_APP_DIR/.
  cp $RBIO_DIR/*.py $CONTAINER_APP_DIR/.
  cp "$RBIO_DIR"/analysis/*.py "$CONTAINER_APP_DIR"/.
  echo "Done copying."

  echo "=== RUN 1/2: parser=regex ==="
  python $CONTAINER_APP_DIR/rbio_dual.py --log "$BASE/regex/results/" --parser regex "$@"
  echo "REGEX_EXIT_CODE=$?"
  # Free disk: drop the full-finetune checkpoints once metrics are saved.
  rm -rf "$BASE/regex/results/checkpoints"
  echo "Removed checkpoints for regex"

  echo "=== RUN 2/2: parser=xfinder ==="
  python $CONTAINER_APP_DIR/rbio_dual.py --log "$BASE/xfinder/results/" --parser xfinder "$@"
  echo "XFINDER_EXIT_CODE=$?"
  # Free disk: drop the full-finetune checkpoints once metrics are saved.
  rm -rf "$BASE/xfinder/results/checkpoints"
  echo "Removed checkpoints for xfinder"

  echo "=== Comparison plots ==="
  python $CONTAINER_APP_DIR/plot_parser_ablation.py \
      --regex_results   "$BASE/regex/results" \
      --xfinder_results "$BASE/xfinder/results" \
      --out             "$BASE"
  echo "PLOT_EXIT_CODE=$?"
' bash "${EXTRA_ARGS[@]}"

echo "Enroot returned: $?"

# Cleanup
echo "Running cleanup..."
rm -rf /localscratch/$USER/enroot
enroot remove -f rbio1 2>/dev/null
echo "Cleanup done."

echo "Script ending now."
exit 0
