import argparse
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from dataset import CLASS_TO_IDX, IDX_TO_CLASS, get_inference_transform
from scripts.experiments.hmct_variants import (
    build_variant_model,
    variant_choices,
    variant_name,
)


class FolderDataset(Dataset):
    def __init__(self, root, transform):
        self.samples = []
        self.transform = transform
        for cls_name, label in CLASS_TO_IDX.items():
            cls_dir = Path(root) / cls_name
            if not cls_dir.is_dir():
                continue
            for path in sorted(cls_dir.rglob("*")):
                if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                    self.samples.append((path, label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        image = Image.open(path).convert("RGB")
        return self.transform(image), label, str(path)


def load_checkpoint(path, device):
    checkpoint = torch.load(path, map_location=device)
    if not isinstance(checkpoint, dict):
        return checkpoint, {}
    state_dict = checkpoint.get("state_dict") or checkpoint.get("model_state_dict") or checkpoint
    meta = {
        "epoch": checkpoint.get("epoch"),
        "best_val_acc": checkpoint.get("best_val_acc"),
        "config": checkpoint.get("config", {}),
        "class_mapping": checkpoint.get("class_mapping"),
        "model_name": checkpoint.get("model_name"),
    }
    return {k.replace("module.", ""): v for k, v in state_dict.items()}, meta


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def build_eval_model(model_variant, num_classes):
    return build_variant_model(model_variant, num_classes=num_classes)


def evaluate(args):
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    state_dict, meta = load_checkpoint(args.checkpoint, device)
    model = build_eval_model(args.model_variant, num_classes=2).to(device)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    model.eval()

    transform = get_inference_transform(image_size=args.image_size)
    dataset = FolderDataset(args.data_root, transform)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    labels_all, preds_all, probs_all, paths_all = [], [], [], []
    n_batches = 0
    n_images = 0
    if device.type == "cuda":
        torch.cuda.synchronize()
    start_time = time.perf_counter()
    with torch.no_grad():
        for images, labels, paths in loader:
            images = images.to(device)
            logits = model(images)
            probs = torch.softmax(logits, dim=1)
            preds = probs.argmax(dim=1).cpu().tolist()
            labels_all.extend(labels.tolist())
            preds_all.extend(preds)
            probs_all.extend(probs.cpu().tolist())
            paths_all.extend(paths)
            n_batches += 1
            n_images += labels.size(0)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_sec = time.perf_counter() - start_time

    pos_label = args.pos_label
    acc = accuracy_score(labels_all, preds_all)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels_all,
        preds_all,
        average="binary",
        pos_label=pos_label,
        zero_division=0,
    )
    per_precision, per_recall, per_f1, per_support = precision_recall_fscore_support(
        labels_all,
        preds_all,
        labels=[0, 1],
        average=None,
        zero_division=0,
    )
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        labels_all,
        preds_all,
        labels=[0, 1],
        average="macro",
        zero_division=0,
    )
    cm = confusion_matrix(labels_all, preds_all, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    balanced_acc = (per_recall[0] + per_recall[1]) / 2.0
    total_params, trainable_params = count_parameters(model)
    avg_ms_per_image = (elapsed_sec / n_images * 1000.0) if n_images else 0.0
    avg_ms_per_batch = (elapsed_sec / n_batches * 1000.0) if n_batches else 0.0
    per_class = {
        IDX_TO_CLASS[idx]: {
            "precision": float(per_precision[idx]),
            "recall": float(per_recall[idx]),
            "f1": float(per_f1[idx]),
            "support": int(per_support[idx]),
        }
        for idx in [0, 1]
    }
    errors = [
        {
            "path": path,
            "true": IDX_TO_CLASS[int(y)],
            "pred": IDX_TO_CLASS[int(p)],
            "prob_tight": probs[0],
            "prob_leak": probs[1],
        }
        for path, y, p, probs in zip(paths_all, labels_all, preds_all, probs_all)
        if y != p
    ]

    result = {
        "name": args.name,
        "checkpoint": args.checkpoint,
        "data_root": args.data_root,
        "model_name": "HMCT-Net" if args.model_variant == "hmct_net" else variant_name(args.model_variant),
        "model_variant": args.model_variant,
        "pos_label": pos_label,
        "pos_class": IDX_TO_CLASS[pos_label],
        "total": len(labels_all),
        "label_dist": dict(Counter(labels_all)),
        "pred_dist": dict(Counter(preds_all)),
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "balanced_accuracy": balanced_acc,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "error_counts": {
            "tight_as_leak": int(fp),
            "leak_as_tight": int(fn),
        },
        "model_profile": {
            "total_params": int(total_params),
            "trainable_params": int(trainable_params),
            "total_params_m": total_params / 1_000_000.0,
            "trainable_params_m": trainable_params / 1_000_000.0,
            "elapsed_sec": elapsed_sec,
            "avg_ms_per_image": avg_ms_per_image,
            "avg_ms_per_batch": avg_ms_per_batch,
        },
        "errors": errors,
        "missing_keys": missing,
        "unexpected_keys": unexpected,
        "checkpoint_meta": meta,
    }

    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.csv_output:
        write_summary_csv(args, result, per_class, cm, total_params, avg_ms_per_image)


def write_summary_csv(args, result, per_class, cm, total_params, avg_ms_per_image):
    csv_path = Path(args.csv_output)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "name", "checkpoint", "data_root", "pos_class", "total",
        "accuracy", "balanced_accuracy", "macro_f1",
        "precision", "recall", "f1",
        "tight_precision", "tight_recall", "tight_f1",
        "leak_precision", "leak_recall", "leak_f1",
        "tight_as_leak", "leak_as_tight",
        "params_m", "avg_ms_per_image",
        "cm_tight_tight", "cm_tight_leak", "cm_leak_tight", "cm_leak_leak",
    ]
    row = {
        "name": args.name,
        "checkpoint": args.checkpoint,
        "data_root": args.data_root,
        "pos_class": result["pos_class"],
        "total": result["total"],
        "accuracy": result["accuracy"],
        "balanced_accuracy": result["balanced_accuracy"],
        "macro_f1": result["macro_f1"],
        "precision": result["precision"],
        "recall": result["recall"],
        "f1": result["f1"],
        "tight_precision": per_class["tight"]["precision"],
        "tight_recall": per_class["tight"]["recall"],
        "tight_f1": per_class["tight"]["f1"],
        "leak_precision": per_class["leak"]["precision"],
        "leak_recall": per_class["leak"]["recall"],
        "leak_f1": per_class["leak"]["f1"],
        "tight_as_leak": result["error_counts"]["tight_as_leak"],
        "leak_as_tight": result["error_counts"]["leak_as_tight"],
        "params_m": total_params / 1_000_000.0,
        "avg_ms_per_image": avg_ms_per_image,
        "cm_tight_tight": cm[0, 0],
        "cm_tight_leak": cm[0, 1],
        "cm_leak_tight": cm[1, 0],
        "cm_leak_leak": cm[1, 1],
    }

    rows = []
    if csv_path.exists():
        with csv_path.open("r", newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        rows = [old_row for old_row in rows if old_row.get("name") != args.name]
    rows.append(row)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for saved_row in rows:
            writer.writerow({key: saved_row.get(key, "") for key in fieldnames})


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate an HMCT-Net checkpoint.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data_root", default="./data/real_augmented_v2/test")
    parser.add_argument("--name", default="hmct_net")
    parser.add_argument(
        "--model_variant",
        choices=["hmct_net"] + variant_choices(),
        default="hmct_net",
        help="Evaluation architecture. Default is the current adapted HMCT-Net.",
    )
    parser.add_argument("--pos_label", type=int, default=1, choices=[0, 1])
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--image_size", type=int, default=512)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--csv_output", default=None)
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
