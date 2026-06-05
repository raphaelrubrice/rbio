#!/bin/bash
# Launch the SFT-epochs sweep (condition-wise) + automatic cross-condition plots.
#
# Submits one array job with one task per SFT-epochs value in {1,2,3,5,10}; each
# task runs all 5 seeds sequentially within a single GPU job (5 concurrent jobs,
# inside the gpu_normal 16-run cap). Then submits the aggregation+plot job with
# afterok on the whole array so it fires only once every condition finishes.
#
# Usage:
#   ./submit_sft_epochs_sweep.sh --config <abs path to SFT config> --exp_root <dir> [extra rbio_dual flags]
#
# Example:
#   ./submit_sft_epochs_sweep.sh \
#     --config $RBIO_DIR/configs/SFT_no_length_bonus.json \
#     --exp_root $RBIO_DIR/results_sft_epochs_sweep
#
# Extra flags are forwarded to every rbio_dual run. The SFT-epochs grid lives in
# slurm_sft_epochs_array.sh (EPOCHS=(1 2 3 5 10)); keep --array in sync with it.

# --- repo root + local cluster paths -------------------------------------
# Resolve the repo root from this script's own location (scripts/ sits one
# level below the repo root), then load untracked cluster-specific paths from
# env.local.sh: CONTAINER_IMAGE, CONTAINER_VENV, CONTAINER_APP_DIR (see
# env.local.sh.example). This keeps absolute cluster paths out of git.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RBIO_DIR="$(dirname "$SCRIPT_DIR")"
source "$RBIO_DIR/env.local.sh"
set -e

CONFIG="$RBIO_DIR/configs/SFT_no_length_bonus.json"
EXP_ROOT=""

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
mkdir -p "$EXP_ROOT"

# SFT-epochs grid (kept in sync with EPOCHS in slurm_sft_epochs_array.sh).
EPOCHS=(1 2 3 5 10)
N_COND=${#EPOCHS[@]}

# Seeds: default (62 123 7), overridden by the config's "seeds" field if present.
DEFAULT_SEEDS=(62 123 7)
if jq -e '.seeds' "$CONFIG" >/dev/null 2>&1; then
  SEEDS=($(jq -r '.seeds[]' "$CONFIG"))
else
  SEEDS=("${DEFAULT_SEEDS[@]}")
fi

echo "Config   : $CONFIG"
echo "Exp root : $EXP_ROOT"
echo "Epochs   : ${EPOCHS[*]}  (n=$N_COND conditions, one job each)"
echo "Seeds    : ${SEEDS[*]}  (run sequentially within each condition job)"
echo "Extra    : ${EXTRA_ARGS[*]}"

# 1) Condition array. --parsable prints just the (array) job id. --array sized to
# the epoch grid, overriding the script's default --array=0-4 directive.
ARRAY_JID=$(sbatch --parsable --array=0-$((N_COND-1)) --error "$EXP_ROOT/%A_%a.err" --output "$EXP_ROOT/%A_%a.out" "$SCRIPT_DIR/slurm_sft_epochs_array.sh" \
  --config "$CONFIG" --exp_root "$EXP_ROOT" "${EXTRA_ARGS[@]}")
echo "Submitted condition array: job $ARRAY_JID"

# 2) Aggregation + cross-condition plots, gated on the whole array completing OK.
AGG_JID=$(sbatch --parsable --error "$EXP_ROOT/$ARRAY_JID.err" --output "$EXP_ROOT/$ARRAY_JID.out" --dependency=afterok:"$ARRAY_JID" \
  "$SCRIPT_DIR/slurm_sft_epochs_agg.sh" --exp_root "$EXP_ROOT")
echo "Submitted aggregation: job $AGG_JID  (afterok:$ARRAY_JID)"

echo
echo "When done, cross-condition plots + summary_stats.csv will be in: $EXP_ROOT/comparison"
