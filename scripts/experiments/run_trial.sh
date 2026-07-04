#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

MODEL_VARIANT="${MODEL_VARIANT:?Set MODEL_VARIANT}"
GROUP="${GROUP:-ungrouped}"
DATA_ROOT="${DATA_ROOT:-./data/real_augmented_v2}"
EPOCHS="${EPOCHS:-15}"
BATCH_SIZE="${BATCH_SIZE:-16}"
LR="${LR:-1e-4}"
AUGMENT_POLICY="${AUGMENT_POLICY:-explicit}"
BASE_LOG_ROOT="${BASE_LOG_ROOT:-./experiments/runs_hmct_paper}"
BASE_REPORT_ROOT="${BASE_REPORT_ROOT:-./reports/paper_experiments}"

LOG_ROOT="${LOG_ROOT:-${BASE_LOG_ROOT}/${GROUP}/${MODEL_VARIANT}}"
REPORT_DIR="${REPORT_DIR:-${BASE_REPORT_ROOT}/raw_metrics/${GROUP}/${MODEL_VARIANT}}"
RUN_LOG="${RUN_LOG:-${REPORT_DIR}/${MODEL_VARIANT}.run.log}"

mkdir -p "$LOG_ROOT" "$REPORT_DIR"

python scripts/experiments/train_variant.py \
  --model_variant "$MODEL_VARIANT" \
  --data_root "$DATA_ROOT" \
  --log_root "$LOG_ROOT" \
  --epochs "$EPOCHS" \
  --batch_size "$BATCH_SIZE" \
  --lr "$LR" \
  --augment_policy "$AUGMENT_POLICY" 2>&1 | tee "$RUN_LOG"

LATEST_EXP="$(find "$LOG_ROOT" -maxdepth 1 -type d -name 'exp_*' | sort -V | tail -n 1)"
CHECKPOINT="${LATEST_EXP}/best_model.pth"

python scripts/experiments/evaluate_checkpoint.py \
  --checkpoint "$CHECKPOINT" \
  --data_root "$DATA_ROOT/test" \
  --name "$MODEL_VARIANT" \
  --model_variant "$MODEL_VARIANT" \
  --pos_label 1 \
  --batch_size "$BATCH_SIZE" \
  --output "$REPORT_DIR/${MODEL_VARIANT}_metrics.json" \
  --csv_output "$REPORT_DIR/test_summary.csv"
