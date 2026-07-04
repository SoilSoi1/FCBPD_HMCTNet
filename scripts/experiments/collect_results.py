import argparse
import csv
import json
from pathlib import Path


GROUPS = {
    "table3": [
        "resnet50_scratch",
        "efficientnet_b0_scratch",
        "mobilenet_v3_large_scratch",
        "convnext_tiny_scratch",
        "swin_t_scratch",
        "yolo11n_cls_scratch",
        "patchcore_r18",
        "padim_r18",
        "hmct_net",
    ],
    "table7": [
        "hmct_net",
        "hmct_no_hcmorph",
        "hmct_no_center",
        "hmct_no_axis",
        "hmct_no_gate",
    ],
    "table8": [
        "hmct_no_swin",
        "hmct_swin_s3",
        "hmct_swin_s23",
        "hmct_swin_s234",
        "hmct_swin_dense",
    ],
    "table9": [
        "hmct_w3",
        "hmct_w5",
        "hmct_w7",
        "hmct_w9",
        "hmct_w11",
    ],
}


DISPLAY_NAMES = {
    "resnet50_scratch": "ResNet-50",
    "efficientnet_b0_scratch": "EfficientNet-B0",
    "mobilenet_v3_large_scratch": "MobileNetV3-Large",
    "convnext_tiny_scratch": "ConvNeXt-Tiny",
    "swin_t_scratch": "Swin-T",
    "yolo11n_cls_scratch": "YOLO11n-cls",
    "patchcore_r18": "PatchCore-R18",
    "padim_r18": "PaDiM-R18",
    "hmct_net": "HMCT-Net",
    "hmct_no_hcmorph": "w/o HC-Morph",
    "hmct_no_center": "w/o center-surround",
    "hmct_no_axis": "w/o axis context",
    "hmct_no_gate": "w/o branch gate",
    "hmct_no_swin": "w/o Swin stages",
    "hmct_swin_s3": "Swin at stage 3",
    "hmct_swin_s23": "Swin at stages 2-3",
    "hmct_swin_s234": "Swin at stages 2-4",
    "hmct_swin_dense": "Dense all-stage Swin",
    "hmct_w3": "Stage-3 Swin W3",
    "hmct_w5": "Stage-3 Swin W5",
    "hmct_w7": "Stage-3 Swin W7",
    "hmct_w9": "Stage-3 Swin W9",
    "hmct_w11": "Stage-3 Swin W11",
}


FIELDS = [
    "group",
    "variant",
    "model",
    "status",
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "leak_precision",
    "leak_recall",
    "leak_f1",
    "tight_as_leak",
    "leak_as_tight",
    "params_m",
    "avg_ms_per_image",
    "source",
]


LEGACY_METRICS = {
    "hmct_net": "table7/hmct_net/hmct_net_metrics.json",
    "hmct_no_hcmorph": "table7/hmct_w5_plain_local/hmct_w5_plain_local_metrics.json",
    "hmct_no_center": "table7/hmct_w5_no_center/hmct_w5_no_center_metrics.json",
    "hmct_no_axis": "table7/hmct_w5_no_axis/hmct_w5_no_axis_metrics.json",
    "hmct_no_gate": "table7/hmct_w5_no_gate/hmct_w5_no_gate_metrics.json",
    "hmct_no_swin": "table8/hc_morph_swin_t_no_swin/hc_morph_swin_t_no_swin_metrics.json",
    "hmct_swin_s3": "table7/hmct_net/hmct_net_metrics.json",
    "hmct_swin_s23": "table8/hc_morph_swin_t_swin_s23/hc_morph_swin_t_swin_s23_metrics.json",
    "hmct_swin_s234": "table8/hc_morph_swin_t_swin_s234/hc_morph_swin_t_swin_s234_metrics.json",
    "hmct_swin_dense": "table8/hc_morph_swin_t/hc_morph_swin_t_metrics.json",
    "hmct_w3": "table9/hc_morph_swin_t_swin_s3_w3/hc_morph_swin_t_swin_s3_w3_metrics.json",
    "hmct_w5": "table7/hmct_net/hmct_net_metrics.json",
    "hmct_w7": "table9/hc_morph_swin_t_swin_s3_w7/hc_morph_swin_t_swin_s3_w7_metrics.json",
    "hmct_w9": "table9/hc_morph_swin_t_swin_s3_w9/hc_morph_swin_t_swin_s3_w9_metrics.json",
    "hmct_w11": "table9/hc_morph_swin_t_swin_s3_w11/hc_morph_swin_t_swin_s3_w11_metrics.json",
}


def metric_path(root, group, variant):
    clean_path = root / "raw_metrics" / group / variant / f"{variant}_metrics.json"
    if clean_path.exists():
        return clean_path
    legacy = LEGACY_METRICS.get(variant)
    if legacy:
        legacy_path = root / "raw_metrics" / legacy
        return legacy_path if legacy_path.exists() else clean_path
    return clean_path


def row_from_metrics(group, variant, path):
    metrics = json.loads(path.read_text(encoding="utf-8"))
    profile = metrics.get("model_profile", {})
    errors = metrics.get("error_counts", {})
    return {
        "group": group,
        "variant": variant,
        "model": DISPLAY_NAMES[variant],
        "status": "done",
        "accuracy": metrics.get("accuracy", ""),
        "balanced_accuracy": metrics.get("balanced_accuracy", ""),
        "macro_f1": metrics.get("macro_f1", ""),
        "leak_precision": metrics.get("precision", ""),
        "leak_recall": metrics.get("recall", ""),
        "leak_f1": metrics.get("f1", ""),
        "tight_as_leak": errors.get("tight_as_leak", ""),
        "leak_as_tight": errors.get("leak_as_tight", ""),
        "params_m": profile.get("total_params_m", ""),
        "avg_ms_per_image": profile.get("avg_ms_per_image", ""),
        "source": str(path),
    }


def fmt(value):
    if value == "" or value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in FIELDS})


def write_markdown(path, rows, title):
    fields = [
        "model",
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "leak_precision",
        "leak_recall",
        "leak_f1",
        "params_m",
        "avg_ms_per_image",
    ]
    lines = [f"# {title}", ""]
    lines.append("| " + " | ".join(fields) + " |")
    lines.append("| " + " | ".join(["---"] * len(fields)) + " |")
    for row in rows:
        lines.append("| " + " | ".join(fmt(row.get(field, "")) for field in fields) + " |")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args():
    parser = argparse.ArgumentParser(description="Collect HMCT-Net paper results.")
    parser.add_argument("--root", default="./reports/paper_experiments")
    return parser.parse_args()


def main():
    root = Path(parse_args().root)
    all_rows = []
    for group, variants in GROUPS.items():
        rows = []
        for variant in variants:
            path = metric_path(root, group, variant)
            if path.exists():
                rows.append(row_from_metrics(group, variant, path))
            else:
                rows.append({"group": group, "variant": variant, "model": DISPLAY_NAMES[variant], "status": "pending"})
        all_rows.extend(rows)
        write_csv(root / "tables" / f"{group}_results.csv", rows)
        write_markdown(root / "tables" / f"{group}_results.md", rows, f"{group.upper()} Results")
    write_csv(root / "tables" / "all_results.csv", all_rows)
    print(root / "tables" / "all_results.csv")


if __name__ == "__main__":
    main()
