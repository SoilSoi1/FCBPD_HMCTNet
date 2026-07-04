import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


def read_csv(path):
    with Path(path).open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def to_float(rows, key):
    return [float(row[key]) for row in rows]


def plot_batch_curves(batch_log, epoch_log, output_dir, prefix):
    batch_rows = read_csv(batch_log)
    epoch_rows = read_csv(epoch_log) if epoch_log else []
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    steps = to_float(batch_rows, "global_step")
    batch_loss = to_float(batch_rows, "batch_loss")
    batch_acc = to_float(batch_rows, "batch_acc")
    running_loss = to_float(batch_rows, "running_loss")
    running_acc = to_float(batch_rows, "running_acc")

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    axes[0].plot(steps, batch_loss, color="#b7c7e8", linewidth=0.7, label="batch loss")
    axes[0].plot(steps, running_loss, color="#1f5aa6", linewidth=1.6, label="running loss")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.25)
    axes[0].legend(frameon=False)

    axes[1].plot(steps, batch_acc, color="#f4c7a1", linewidth=0.7, label="batch acc")
    axes[1].plot(steps, running_acc, color="#c45a11", linewidth=1.6, label="running acc")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_xlabel("Global training step")
    axes[1].set_ylim(-0.02, 1.02)
    axes[1].grid(alpha=0.25)
    axes[1].legend(frameon=False)

    if epoch_rows:
        train_steps = []
        val_acc = []
        val_loss = []
        batches_per_epoch = max(1, len(batch_rows) // len(epoch_rows))
        for row in epoch_rows:
            epoch = int(row["epoch"])
            train_steps.append((epoch + 1) * batches_per_epoch - 1)
            val_acc.append(float(row["val_acc"]))
            val_loss.append(float(row["val_loss"]))
        ax_loss = axes[0].twinx()
        ax_loss.plot(train_steps, val_loss, color="#4f7f37", marker="o", linewidth=1.2, label="val loss")
        ax_loss.set_ylabel("Val loss")
        ax_acc = axes[1].twinx()
        ax_acc.plot(train_steps, val_acc, color="#2e7d6d", marker="o", linewidth=1.2, label="val acc")
        ax_acc.set_ylabel("Val acc")

    fig.suptitle("HC-MorphSwin-T Training Curves")
    fig.tight_layout()
    png_path = output_dir / f"{prefix}_batch_curves.png"
    pdf_path = output_dir / f"{prefix}_batch_curves.pdf"
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(png_path)
    print(pdf_path)


def parse_args():
    parser = argparse.ArgumentParser(description="Plot batch-level training curves.")
    parser.add_argument("--batch_log", required=True)
    parser.add_argument("--epoch_log", default=None)
    parser.add_argument("--output_dir", default="./reports/hmct_story/paper_experiments/figures")
    parser.add_argument("--prefix", default="hc_morph_swin_t")
    return parser.parse_args()


def main():
    args = parse_args()
    plot_batch_curves(args.batch_log, args.epoch_log, args.output_dir, args.prefix)


if __name__ == "__main__":
    main()
