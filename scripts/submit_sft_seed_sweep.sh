#!/bin/bash
# Launch the multi-seed SFT vs No-SFT experiment + automatic aggregation.
#
# Submits two seed arrays (one per arm; the SFT arm just adds --use_sft), then a
# single aggregation job gated on BOTH arrays (afterok). Everything runs on the
# safe gpu_normal QoS (no preemption).
#
# Usage:
#   ./submit_sft_seed_sweep.sh --config <abs path to *_3seed.json> --base <dir> [extra rbio_dual flags]
#
# Example:
#   ./submit_sft_seed_sweep.sh \
#     --config $RBIO_DIR/configs/0.6B_short_3seed.json \
#     --base   $RBIO_DIR/results_sft_seedsweep
#
# Layout produced:
#   <base>/no_sft/seed_*/results , <base>/no_sft/aggregated
#   <base>/sft/seed_*/results    , <base>/sft/aggregated
#   <base>/comparison            (SFT vs No-SFT cross-seed plots + summary CSV)

# --- repo root + local cluster paths -------------------------------------
# Resolve the repo root from this script's own location (scripts/ sits one
# level below the repo root), then load untracked cluster-specific paths from
# env.local.sh: CONTAINER_IMAGE, CONTAINER_VENV, CONTAINER_APP_DIR (see
# env.local.sh.example). This keeps absolute cluster paths out of git.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RBIO_DIR="$(dirname "$SCRIPT_DIR")"
source "$RBIO_DIR/env.local.sh"
set -e

CONFIG="$RBIO_DIR/configs/0.6B_short_3seed.json"
BASE=""

EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)   CONFIG="$2"; shift 2 ;;
    --config=*) CONFIG="${1#*=}"; shift ;;
    --base)     BASE="$2"; shift 2 ;;
    --base=*)   BASE="${1#*=}"; shift ;;
    *)          EXTRA_ARGS+=("$1"); shift ;;
  esac
done

if [[ -z "$BASE" ]]; then
  echo "ERROR: --base <dir> is required." >&2
  exit 1
fi
if [[ ! -f "$CONFIG" ]]; then
  echo "ERROR: config not found: $CONFIG" >&2
  exit 1
fi
mkdir -p "$BASE/no_sft" "$BASE/sft" "$BASE/comparison"

echo "Config : $CONFIG"
echo "Base   : $BASE"
echo "Extra  : ${EXTRA_ARGS[*]}"

# 1) No-SFT arm.
JID_NO=$(sbatch --parsable \
  --output "$BASE/no_sft/slurm-%A_%a.out" --error "$BASE/no_sft/slurm-%A_%a.err" \
  "$SCRIPT_DIR/slurm_rbio_dual_array.sh" \
  --config "$CONFIG" --parent "$BASE/no_sft" "${EXTRA_ARGS[@]}")
echo "Submitted no_sft array: job $JID_NO"

# 2) SFT arm (same config + seeds, plus --use_sft forwarded to every seed task).
JID_SFT=$(sbatch --parsable \
  --output "$BASE/sft/slurm-%A_%a.out" --error "$BASE/sft/slurm-%A_%a.err" \
  "$SCRIPT_DIR/slurm_rbio_dual_array.sh" \
  --config "$CONFIG" --parent "$BASE/sft" --use_sft "${EXTRA_ARGS[@]}")
echo "Submitted sft array:    job $JID_SFT"

# 3) Aggregation, gated on both arms completing OK.
AGG_JID=$(sbatch --parsable \
  --output "$BASE/comparison/slurm-%j.out" --error "$BASE/comparison/slurm-%j.err" \
  --dependency=afterok:"$JID_NO":"$JID_SFT" \
  "$SCRIPT_DIR/slurm_sft_comparison_agg.sh" --base "$BASE")
echo "Submitted aggregation:  job $AGG_JID  (afterok:$JID_NO:$JID_SFT)"

echo
echo "When done: per-arm plots in <base>/{no_sft,sft}/aggregated,"
echo "           SFT vs No-SFT comparison in $BASE/comparison"
