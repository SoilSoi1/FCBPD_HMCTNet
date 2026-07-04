#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

MODEL_VARIANT="${MODEL_VARIANT:-hmct_net}"
RUN_DIR="${RUN_DIR:-./experiments/runs_hmct_net/exp_1}"
CHECKPOINT="${CHECKPOINT:-./artifacts/checkpoints/hmct_net_best.pth}"
EPOCH_LOG="${EPOCH_LOG:-${RUN_DIR}/log.csv}"
BATCH_LOG="${BATCH_LOG:-${RUN_DIR}/batch_log.csv}"
DATA_ROOT="${DATA_ROOT:-./data/real_augmented_v2/test}"
FIGURE_DIR="${FIGURE_DIR:-./reports/paper_experiments/figures/hmct_net}"
GRAD_CAM_DIR="${GRAD_CAM_DIR:-./reports/paper_experiments/grad_cam/hmct_net}"
GRAD_CAM_STAGE3_DIR="${GRAD_CAM_STAGE3_DIR:-./reports/paper_experiments/grad_cam/hmct_net_stage3}"

python scripts/experiments/plot_training_curves.py \
  --batch_log "$BATCH_LOG" \
  --epoch_log "$EPOCH_LOG" \
  --output_dir "$FIGURE_DIR" \
  --prefix hmct_net

python scripts/experiments/paper_grad_cam.py \
  --checkpoint "$CHECKPOINT" \
  --model_variant "$MODEL_VARIANT" \
  --data_root "$DATA_ROOT" \
  --output_dir "$GRAD_CAM_DIR" \
  --target_stage 2 \
  --target_class pred \
  --max_per_group 2 \
  --max_scan_per_class 0 \
  --alpha 0.45 \
  --smooth_sigma 1.5 \
  --base_mode gray \
  --manual_case tight_as_leak:data/real_augmented_v2/test/tight/tight_00018_v08_bottom_center.jpg \
  --manual_case tight_as_leak:data/real_augmented_v2/test/tight/tight_00012_v02_flip_center.jpg

python scripts/experiments/paper_grad_cam.py \
  --checkpoint "$CHECKPOINT" \
  --model_variant "$MODEL_VARIANT" \
  --data_root "$DATA_ROOT" \
  --output_dir "$GRAD_CAM_STAGE3_DIR" \
  --target_stage 3 \
  --target_class pred \
  --max_per_group 2 \
  --max_scan_per_class 0 \
  --alpha 0.45 \
  --smooth_sigma 2.0 \
  --base_mode gray \
  --manual_case tight_as_leak:data/real_augmented_v2/test/tight/tight_00018_v08_bottom_center.jpg \
  --manual_case tight_as_leak:data/real_augmented_v2/test/tight/tight_00012_v02_flip_center.jpg

cp "$GRAD_CAM_STAGE3_DIR/hmct_net_grad_cam_panel.png" \
  "$GRAD_CAM_STAGE3_DIR/hmct_net_grad_cam_stage3_panel.png"
cp "$GRAD_CAM_STAGE3_DIR/hmct_net_grad_cam_panel.pdf" \
  "$GRAD_CAM_STAGE3_DIR/hmct_net_grad_cam_stage3_panel.pdf"
