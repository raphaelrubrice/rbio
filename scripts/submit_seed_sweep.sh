#!/bin/bash
# Launch a per-seed rbio_dual sweep + automatic cross-seed aggregation.
#
# Submits the seed array (one seed per task, gpu_normal, no preemption), then
# submits the aggregation job with afterok on the whole array so it fires only
# once every seed has finished successfully.
#
# Usage:
#   ./submit_seed_sweep.sh --config <abs path to *_3seed.json> --parent <dir> [extra rbio_dual flags]
#
# Example:
#   ./submit_seed_sweep.sh \
#     --config $RBIO_DIR/configs/4B_long_3seed.json \
#     --parent $RBIO_DIR/results_4B_long_3seed
#
# Extra flags (e.g. --use_sft) are forwarded to every seed task.

# --- repo root + local cluster paths -------------------------------------
# Resolve the repo root from this script's own location (scripts/ sits one
# level below the repo root), then load untracked cluster-specific paths from
# env.local.sh: CONTAINER_IMAGE, CONTAINER_VENV, CONTAINER_APP_DIR (see
# env.local.sh.example). This keeps absolute cluster paths out of git.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RBIO_DIR="$(dirname "$SCRIPT_DIR")"
source "$RBIO_DIR/env.local.sh"
set -e

CONFIG="$RBIO_DIR/configs/test_3seed.json"
PARENT=""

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
mkdir -p "$PARENT"

# Seeds: default (62 123 7), overridden by the config's "seeds" field if present.
# The array is sized to match so a 1-seed config runs one task, 3-seed runs three.
DEFAULT_SEEDS=(62 123 7)
if jq -e '.seeds' "$CONFIG" >/dev/null 2>&1; then
  SEEDS=($(jq -r '.seeds[]' "$CONFIG"))
else
  SEEDS=("${DEFAULT_SEEDS[@]}")
fi
N_SEEDS=${#SEEDS[@]}

echo "Config : $CONFIG"
echo "Parent : $PARENT"
echo "Seeds  : ${SEEDS[*]}  (n=$N_SEEDS)"
echo "Extra  : ${EXTRA_ARGS[*]}"

# 1) Seed array. --parsable prints just the (array) job id. --array sized to the
# resolved seed count, overriding the script's default --array=0-2 directive.
ARRAY_JID=$(sbatch --parsable --array=0-$((N_SEEDS-1)) --error "$PARENT/%j.err" --output "$PARENT/%j.out" "$SCRIPT_DIR/slurm_rbio_dual_array.sh" \
  --config "$CONFIG" --parent "$PARENT" "${EXTRA_ARGS[@]}")
echo "Submitted seed array: job $ARRAY_JID"

# 2) Aggregation, gated on the whole array completing OK.
AGG_JID=$(sbatch --parsable --error "$PARENT/$ARRAY_JID.err" --output "$PARENT/$ARRAY_JID.out" --dependency=afterok:"$ARRAY_JID" \
  "$SCRIPT_DIR/slurm_aggregate_seeds.sh" --parent "$PARENT")
echo "Submitted aggregation: job $AGG_JID  (afterok:$ARRAY_JID)"

echo
echo "When done, cross-seed plots + metrics.json will be in: $PARENT/aggregated"
