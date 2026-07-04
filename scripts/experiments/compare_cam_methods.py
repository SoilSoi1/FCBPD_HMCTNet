import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM, GradCAMPlusPlus, LayerCAM
from pytorch_grad_cam.utils.image import scale_cam_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from dataset import IDX_TO_CLASS, get_inference_transform
from scripts.experiments.evaluate_checkpoint import load_checkpoint
from scripts.experiments.hmct_variants import build_variant_model
from scripts.experiments.paper_grad_cam import (
    list_labeled_images,
    overlay_cam,
    parse_manual_cases,
    select_cases,
    to_gray_rgb,
)


CAM_METHODS = {
    "Grad-CAM": GradCAM,
    "Grad-CAM++": GradCAMPlusPlus,
    "LayerCAM": LayerCAM,
}


def edge_mask(image, image_size):
    gray = np.array(image.convert("L").resize((image_size, image_size))).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    return mag >= np.quantile(mag, 0.80)


def resize_cam(cam, image_size=512, interpolation="cubic"):
    interpolation_map = {
        "nearest": cv2.INTER_NEAREST,
        "linear": cv2.INTER_LINEAR,
        "cubic": cv2.INTER_CUBIC,
        "lanczos": cv2.INTER_LANCZOS4,
    }
    return cv2.resize(cam, (image_size, image_size), interpolation=interpolation_map[interpolation])


def cam_stats(cam, image, image_size=512, interpolation="cubic", smooth_sigma=1.5):
    cam_large = resize_cam(cam, image_size=image_size, interpolation=interpolation)
    if smooth_sigma > 0:
        cam_large = cv2.GaussianBlur(cam_large, (0, 0), smooth_sigma)
    cam_large = (cam_large - cam_large.min()) / (cam_large.max() - cam_large.min() + 1e-8)
    flat = cam_large.reshape(-1)
    prob = flat / (flat.sum() + 1e-8)
    entropy = -float(np.sum(prob * np.log(prob + 1e-8)) / np.log(prob.size))
    high_area = float((cam_large >= 0.5).mean())
    top_mask = cam_large >= np.quantile(cam_large, 0.80)
    edges = edge_mask(image, image_size=image_size)
    edge_overlap = float((top_mask & edges).sum() / (top_mask.sum() + 1e-8))
    return {
        "entropy": entropy,
        "high_area_ratio": high_area,
        "edge_overlap_top20": edge_overlap,
    }


def build_cam_objects(model, target_layer):
    return {
        method_name: method_cls(model=model, target_layers=[target_layer])
        for method_name, method_cls in CAM_METHODS.items()
    }


def close_cam_objects(cam_objects):
    for cam in cam_objects.values():
        cam.activations_and_grads.release()


def raw_layer_cam(cam_object, input_tensor, targets):
    input_tensor = input_tensor.to(cam_object.device)
    outputs = cam_object.activations_and_grads(input_tensor)
    cam_object.outputs = outputs
    if cam_object.uses_gradients:
        cam_object.model.zero_grad()
        loss = sum([target(output) for target, output in zip(targets, outputs)])
        loss.backward(retain_graph=True)

    activations = cam_object.activations_and_grads.activations[0].cpu().data.numpy()
    gradients = cam_object.activations_and_grads.gradients[0].cpu().data.numpy()
    cam = cam_object.get_cam_image(
        input_tensor,
        cam_object.target_layers[0],
        targets,
        activations,
        gradients,
        eigen_smooth=False,
    )
    cam = np.maximum(cam, 0)
    return scale_cam_image(cam)[0]


def save_panel(rows, output_dir):
    cols = ["Gray input", "Grad-CAM", "Grad-CAM++", "LayerCAM"]
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(10.2, 2.15 * len(rows)))
    if len(rows) == 1:
        axes = np.expand_dims(axes, 0)
    for col_idx, title in enumerate(cols):
        axes[0, col_idx].set_title(title, fontsize=11, pad=7)
    for row_idx, row in enumerate(rows):
        images = [row["gray"], row["overlays"]["Grad-CAM"], row["overlays"]["Grad-CAM++"], row["overlays"]["LayerCAM"]]
        for col_idx, image in enumerate(images):
            axes[row_idx, col_idx].imshow(image)
            axes[row_idx, col_idx].set_xticks([])
            axes[row_idx, col_idx].set_yticks([])
            for spine in axes[row_idx, col_idx].spines.values():
                spine.set_visible(True)
                spine.set_linewidth(0.6)
                spine.set_color("#444444")
        axes[row_idx, 0].set_ylabel(row["label"], fontsize=9, rotation=0, labelpad=48, va="center")
    fig.subplots_adjust(left=0.19, right=0.99, top=0.965, bottom=0.02, wspace=0.035, hspace=0.06)
    fig.savefig(output_dir / "cam_method_comparison_panel.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(output_dir / "cam_method_comparison_panel.pdf", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def write_outputs(rows, output_dir, args):
    fieldnames = [
        "group",
        "image",
        "true",
        "pred",
        "prob_tight",
        "prob_leak",
        "method",
        "entropy",
        "high_area_ratio",
        "edge_overlap_top20",
    ]
    records = []
    for row in rows:
        for method, stats in row["stats"].items():
            records.append({
                "group": row["group"],
                "image": row["path"],
                "true": row["true"],
                "pred": row["pred"],
                "prob_tight": row["prob_tight"],
                "prob_leak": row["prob_leak"],
                "method": method,
                **stats,
            })
    with (output_dir / "cam_method_stats.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
    (output_dir / "cam_method_stats.json").write_text(
        json.dumps({"args": vars(args), "records": records}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Exploratory comparison of Grad-CAM, Grad-CAM++, and LayerCAM using pytorch-grad-cam."
    )
    parser.add_argument("--checkpoint", default="./artifacts/checkpoints/hmct_net_best.pth")
    parser.add_argument("--model_variant", default="hmct_net")
    parser.add_argument("--data_root", default="./data/real_augmented_v2/test")
    parser.add_argument("--output_dir", default="./reports/exploratory/cam_methods/stage2")
    parser.add_argument("--target_stage", type=int, default=2, choices=[1, 2, 3, 4])
    parser.add_argument("--target_class", choices=["pred", "true"], default="pred")
    parser.add_argument("--max_per_group", type=int, default=2)
    parser.add_argument("--max_scan_per_class", type=int, default=0)
    parser.add_argument("--alpha", type=float, default=0.45)
    parser.add_argument("--smooth_sigma", type=float, default=1.5)
    parser.add_argument(
        "--resize_interpolation",
        choices=["nearest", "linear", "cubic", "lanczos"],
        default="cubic",
        help="Interpolation used when expanding raw CAM maps for overlays/statistics.",
    )
    parser.add_argument(
        "--raw_cam",
        action="store_true",
        help="Use raw target-layer CAM maps before pytorch-grad-cam's default input-size resize.",
    )
    parser.add_argument("--manual_case", action="append", default=[])
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))

    model = build_variant_model(args.model_variant, num_classes=2)
    state_dict, _ = load_checkpoint(args.checkpoint, device)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        print(f"missing_keys={missing}")
        print(f"unexpected_keys={unexpected}")
    model.to(device).eval()

    transform = get_inference_transform(image_size=512)
    samples = list_labeled_images(args.data_root, max_scan_per_class=args.max_scan_per_class)
    selected = select_cases(
        model,
        samples,
        transform,
        device,
        max_per_group=args.max_per_group,
        manual_cases=parse_manual_cases(args.manual_case),
    )

    cam_objects = build_cam_objects(model, model.backbone.stages[args.target_stage - 1])
    rows = []
    try:
        for item in selected:
            image = Image.open(item["path"]).convert("RGB")
            x = transform(image).unsqueeze(0).to(device)
            class_idx = item["pred"] if args.target_class == "pred" else item["true"]
            targets = [ClassifierOutputTarget(class_idx)]
            cams = {}
            for method_name, cam in cam_objects.items():
                if args.raw_cam:
                    cams[method_name] = raw_layer_cam(cam, x, targets)
                else:
                    cams[method_name] = cam(input_tensor=x, targets=targets)[0]
            overlays = {
                method_name: overlay_cam(
                    image,
                    cam,
                    alpha=args.alpha,
                    base_mode="gray",
                    smooth_sigma=args.smooth_sigma,
                    interpolation=args.resize_interpolation,
                )
                for method_name, cam in cams.items()
            }
            stem = f"{item['group']}_{Path(item['path']).stem}"
            for method_name, overlay in overlays.items():
                method_stem = method_name.lower().replace("+", "plus").replace("-", "_")
                cv2.imwrite(
                    str(output_dir / f"{stem}_{method_stem}.png"),
                    cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR),
                )
            rows.append({
                "path": str(item["path"]),
                "group": item["group"],
                "true": IDX_TO_CLASS[int(item["true"])],
                "pred": IDX_TO_CLASS[int(item["pred"])],
                "prob_tight": item["prob_tight"],
                "prob_leak": item["prob_leak"],
                "label": f"{item['group']}\n{Path(item['path']).stem}",
                "gray": np.array(to_gray_rgb(image).resize((256, 256))),
                "overlays": {
                    key: cv2.resize(value, (256, 256), interpolation=cv2.INTER_AREA)
                    for key, value in overlays.items()
                },
                "stats": {
                    key: cam_stats(
                        value,
                        image,
                        image_size=512,
                        interpolation=args.resize_interpolation,
                        smooth_sigma=args.smooth_sigma,
                    )
                    for key, value in cams.items()
                },
            })
            print(f"{item['group']}: {item['path']}")
    finally:
        close_cam_objects(cam_objects)

    save_panel(rows, output_dir)
    write_outputs(rows, output_dir, args)
    print(output_dir / "cam_method_comparison_panel.png")
    print(output_dir / "cam_method_stats.csv")


if __name__ == "__main__":
    main()
