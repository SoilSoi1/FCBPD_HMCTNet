#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

TABLE7_VARIANTS=(
  hmct_no_hcmorph
  hmct_no_center
  hmct_net
  hmct_no_axis
  hmct_no_gate
)

TABLE8_VARIANTS=(
  hmct_no_swin
  hmct_swin_s3
  hmct_swin_s23
  hmct_swin_s234
  hmct_swin_dense
)

TABLE9_VARIANTS=(
  hmct_w3
  hmct_w5
  hmct_w7
  hmct_w9
  hmct_w11
)

run_group() {
  local group="$1"
  shift
  for variant in "$@"; do
    echo "===== ${group}: ${variant} ====="
    GROUP="$group" MODEL_VARIANT="$variant" bash scripts/experiments/run_trial.sh
  done
}

case "${1:-all}" in
  table7) run_group table7 "${TABLE7_VARIANTS[@]}" ;;
  table8) run_group table8 "${TABLE8_VARIANTS[@]}" ;;
  table9) run_group table9 "${TABLE9_VARIANTS[@]}" ;;
  all)
    run_group table7 "${TABLE7_VARIANTS[@]}"
    run_group table8 "${TABLE8_VARIANTS[@]}"
    run_group table9 "${TABLE9_VARIANTS[@]}"
    ;;
  *)
    echo "Usage: bash scripts/experiments/run_paper_suite.sh [all|table7|table8|table9]" >&2
    exit 2
    ;;
esac
