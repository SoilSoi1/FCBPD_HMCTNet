# Checkpoint Placement

Place HMCT-Net checkpoint files here after restoring them from the separately
archived weight package. The `.pth` files are intentionally ignored by Git.

Source run:

```text
/root/autodl-tmp/FCBPD_stage2/experiments/runs_hmct_story/w5_gate_clean_20260704_141354/hmct_w5_final/exp_1/
```

Files:

```text
hmct_net_best.pth
  sha256: 47a9f500c6ec431e7e5fdd10f93d579535d465ca21d7d420e572d797128dd16d
  source: best_model.pth

hmct_net_epoch10_checkpoint.pth
  sha256: 481644176c817d5d17ef367059b40548a0cebba5ead93056bd69742e64d86cfd
  source: epoch_10_checkpoint.pth
```

Corresponding test metrics are archived under:

```text
reports/paper_experiments/raw_metrics/table7/hmct_net/
```
