# Clean HMCT-Net Branch Guide

This branch is a clean Stage2 workspace for the final HMCT-Net paper model.

## Active Model

Use `hmct_net` from:

```python
from scripts.experiments.hmct_variants import build_variant_model
model = build_variant_model("hmct_net", num_classes=2)
```

Do not reintroduce the old ResNet+ViT dual-branch pipeline as a default path.

## Task

Binary image classification:

- `tight -> 0`
- `leak -> 1`

Input is a 512x512 RGB tensor converted from a height-map image. The model
returns class logits.

## Main Files

- `models.py` - HMCT-Net components and backbone implementation.
- `dataset.py` - single-input height-map dataset and transforms.
- `train.py` - trains final `hmct_net`.
- `test.py` - file or directory inference for final `hmct_net`.
- `scripts/experiments/hmct_variants.py` - final model and paper ablation variants.
- `scripts/experiments/run_paper_suite.sh` - Table 7/8/9 experiment queues.
- `papers/hmct_net_w5_experiments.tex` - current experiment section.

## Notes

- Keep default decisions at fixed argmax unless threshold calibration is
  explicitly requested.
- Keep new experiments under `experiments/` and paper outputs under
  `reports/paper_experiments/`.
- Avoid adding exploratory historical variants back into this clean branch.
