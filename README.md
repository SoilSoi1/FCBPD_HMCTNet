# HMCT-Net

This repository contains the code for HMCT-Net, a standalone height-map
CNN-Transformer classifier for binary leakage detection.

Large artifacts are intentionally not tracked in Git. The dataset, checkpoints,
raw experiment outputs, and paper materials should be stored separately.

## Active Model

Paper name: **HMCT-Net**

Implementation variant: `hmct_net`

Architecture:

```text
512x512 height-map RGB image
-> Height Differential Stem
-> HC-Morph local stages with center-surround, adaptive branch gate, and axis context
-> Stage-3 Swin token mixing, window size 5
-> Surface Pyramid Fusion Neck
-> SPP Classification Head
-> tight/leak logits
```

The final model uses the adaptive HC-Morph branch gate. The no-gate version is
kept only as the `hmct_no_gate` design-ablation variant.

## Dataset Layout

Default root:

```text
./data/real_augmented_v2
```

Expected layout:

```text
data/real_augmented_v2/
  train/
    tight/
    leak/
  val/
    tight/
    leak/
  test/
    tight/
    leak/
```

Labels:

```text
tight -> 0
leak  -> 1
```

## Train Final HMCT-Net

```bash
python train.py \
  --data_root ./data/real_augmented_v2 \
  --batch_size 16 \
  --epochs 15 \
  --lr 1e-4
```

The default config already uses these settings.

Outputs are written to:

```text
experiments/runs_hmct_net/exp_*/
```

The trainer saves:

```text
best_model.pth
last_checkpoint.pth
epoch_10_checkpoint.pth
log.csv
batch_log.csv
```

## Evaluate A Checkpoint

```bash
python scripts/experiments/evaluate_checkpoint.py \
  --checkpoint ./experiments/runs_hmct_net/exp_1/best_model.pth \
  --data_root ./data/real_augmented_v2/test \
  --model_variant hmct_net \
  --name hmct_net \
  --pos_label 1 \
  --output ./reports/paper_experiments/raw_metrics/main/hmct_net_metrics.json \
  --csv_output ./reports/paper_experiments/raw_metrics/main/test_summary.csv
```

## Inference

Place the final checkpoint under:

```text
artifacts/checkpoints/hmct_net_best.pth
```

Run inference on a file or directory:

```bash
python test.py \
  -c ./artifacts/checkpoints/hmct_net_best.pth \
  -i ./data/real_augmented_v2/test/leak
```

## Reproduce Paper Ablations

Run one group:

```bash
bash scripts/experiments/run_paper_suite.sh table7
bash scripts/experiments/run_paper_suite.sh table8
bash scripts/experiments/run_paper_suite.sh table9
```

Run all paper ablations:

```bash
bash scripts/experiments/run_paper_suite.sh all
```

Variant mapping:

```text
Table 7:
  hmct_net           -> HMCT-Net
  hmct_no_hcmorph    -> w/o HC-Morph
  hmct_no_center     -> w/o center-surround
  hmct_no_axis       -> w/o axis context
  hmct_no_gate       -> w/o branch gate

Table 8:
  hmct_no_swin       -> w/o Swin stages
  hmct_swin_s3       -> Swin at stage 3, W5
  hmct_swin_s23      -> Swin at stages 2-3, W5
  hmct_swin_s234     -> Swin at stages 2-4, W5
  hmct_swin_dense    -> Dense all-stage Swin, W5

Table 9:
  hmct_w3 / hmct_w5 / hmct_w7 / hmct_w9 / hmct_w11
```

## Collect Tables

```bash
python scripts/experiments/collect_results.py
```

When raw experiment metrics are available locally, tables are written to:

```text
reports/paper_experiments/tables/
```

## FLOPs

```bash
python scripts/experiments/profile_model_flops.py \
  --variants hmct_net hmct_no_hcmorph hmct_no_center hmct_no_axis hmct_no_gate \
  --output reports/paper_experiments/tables/flops_profile.csv
```

FLOPs are estimated with `torch.profiler(with_flops=True)` for one
512x512 forward pass.

## Paper Figures

After a fresh training run, generate training curves and Grad-CAM locally:

```bash
RUN_DIR=./experiments/runs_hmct_net/exp_1 \
CHECKPOINT=./experiments/runs_hmct_net/exp_1/best_model.pth \
bash scripts/experiments/build_paper_assets.sh
```

The generated figures are written under:

```text
reports/paper_experiments/figures/hmct_net/
reports/paper_experiments/grad_cam/hmct_net/
```

## What Is Not Tracked

The following materials are deliberately excluded from Git:

```text
data/real_augmented_v2/
artifacts/checkpoints/*.pth
reports/
papers/
experiments/
```

They are expected to be archived and restored separately when needed.
