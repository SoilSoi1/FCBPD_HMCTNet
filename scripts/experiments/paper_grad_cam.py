import argparse
import os
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from dataset import CLASS_TO_IDX, IDX_TO_CLASS, get_inference_transform
from scripts.experiments.evaluate_checkpoint import load_checkpoint
from scripts.experiments.hmct_variants import build_variant_model


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.feature_maps = None
        self.gradients = None
        self.forward_handle = target_layer.register_forward_hook(self._save_feature)
        self.backward_handle = target_layer.register_full_backward_hook(self._save_gradient)

    def close(self):
        self.forward_handle.remove()
        self.backward_handle.remove()

    def _save_feature(self, module, inputs, output):
        self.feature_maps = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def __call__(self, x, class_idx):
        outputs = self.model(x)
        target = outputs[:, class_idx].sum()
        self.model.zero_grad(set_to_none=True)
        target.backward(retain_graph=True)
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.feature_maps).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = cam.squeeze().detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam


def list_labeled_images(data_root, max_scan_per_class=0):
    samples = []
    for cls_name, label in CLASS_TO_IDX.items():
        cls_root = Path(data_root) / cls_name
        if not cls_root.is_dir():
            continue
        class_samples = []
        for path in sorted(cls_root.rglob("*")):
            if path.suffix.lower() in IMAGE_EXTS:
                class_samples.append((path, label))
                if max_scan_per_class and len(class_samples) >= max_scan_per_class:
                    break
        samples.extend(class_samples)
    return samples


def parse_manual_cases(manual_cases):
    grouped = {}
    for spec in manual_cases:
        if ":" not in spec:
            raise ValueError(f"Manual case must use group:path format, got {spec!r}")
        group, path = spec.split(":", 1)
        grouped.setdefault(group, []).append(Path(path))
    return grouped


def select_cases(model, samples, transform, device, max_per_group, manual_cases=None):
    groups = {
        "correct_tight": [],
        "correct_leak": [],
        "tight_as_leak": [],
        "leak_as_tight": [],
    }
    with torch.no_grad():
        for path, label in samples:
            image = Image.open(path).convert("RGB")
            x = transform(image).unsqueeze(0).to(device)
            probs = torch.softmax(model(x), dim=1).squeeze(0).cpu().numpy()
            pred = int(probs.argmax())
            confidence = float(probs[pred])
            if label == pred == CLASS_TO_IDX["tight"]:
                key = "correct_tight"
            elif label == pred == CLASS_TO_IDX["leak"]:
                key = "correct_leak"
            elif label == CLASS_TO_IDX["tight"] and pred == CLASS_TO_IDX["leak"]:
                key = "tight_as_leak"
            elif label == CLASS_TO_IDX["leak"] and pred == CLASS_TO_IDX["tight"]:
                key = "leak_as_tight"
            else:
                continue
            groups[key].append({
                "path": path,
                "true": label,
                "pred": pred,
                "confidence": confidence,
                "prob_tight": float(probs[0]),
                "prob_leak": float(probs[1]),
            })
    selected = []
    manual_cases = manual_cases or {}
    for key, rows in groups.items():
        if key in manual_cases:
            by_path = {Path(row["path"]).resolve(): row for row in rows}
            by_name = {Path(row["path"]).name: row for row in rows}
            chosen = []
            for requested in manual_cases[key]:
                row = by_path.get(requested.resolve()) or by_name.get(requested.name)
                if row is None:
                    raise RuntimeError(f"Manual case {requested} was not found in predicted group {key}")
                chosen.append(row)
            rows = chosen
        else:
            rows = sorted(rows, key=lambda item: item["confidence"], reverse=True)[:max_per_group]
        for row in rows:
            row["group"] = key
            selected.append(row)
    return selected


def to_gray_rgb(image):
    gray = image.convert("L")
    return Image.merge("RGB", (gray, gray, gray))


def normalize_cam(cam):
    return (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)


def overlay_cam(
    image,
    cam,
    alpha,
    base_mode="gray",
    smooth_sigma=1.5,
    interpolation="cubic",
    pre_smooth_sigma=0.0,
    cam_gamma=1.0,
):
    image = image.convert("RGB")
    width, height = image.size
    interpolation_map = {
        "nearest": cv2.INTER_NEAREST,
        "linear": cv2.INTER_LINEAR,
        "cubic": cv2.INTER_CUBIC,
        "lanczos": cv2.INTER_LANCZOS4,
    }
    if pre_smooth_sigma > 0:
        cam = cv2.GaussianBlur(cam.astype(np.float32), (0, 0), pre_smooth_sigma)
        cam = normalize_cam(cam)
    cam_resized = cv2.resize(cam, (width, height), interpolation=interpolation_map[interpolation])
    if smooth_sigma > 0:
        cam_resized = cv2.GaussianBlur(cam_resized, (0, 0), smooth_sigma)
    cam_resized = normalize_cam(cam_resized)
    if cam_gamma != 1.0:
        cam_resized = np.power(cam_resized, cam_gamma)
        cam_resized = normalize_cam(cam_resized)
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    if base_mode == "gray":
        image = to_gray_rgb(image)
    image_np = np.array(image).astype(np.float32)
    overlay = image_np * (1.0 - alpha) + heatmap.astype(np.float32) * alpha
    return np.clip(overlay, 0, 255).astype(np.uint8)


def make_panel(selected, output_dir, base_mode="gray"):
    if not selected:
        return
    group_order = ["correct_tight", "correct_leak", "tight_as_leak", "leak_as_tight"]
    group_labels = {
        "correct_tight": "Correct tight",
        "correct_leak": "Correct leak",
        "tight_as_leak": "Tight as leak",
        "leak_as_tight": "Leak as tight",
    }
    grouped = {key: [] for key in group_order}
    for item in selected:
        if item["group"] in grouped:
            grouped[item["group"]].append(item)

    rows = len(group_order)
    cols = 4
    fig, axes = plt.subplots(rows, cols, figsize=(9.4, 8.0))
    column_titles = ["Gray input 1", "Gray input 2", "Grad-CAM 1", "Grad-CAM 2"]
    for col_idx, title in enumerate(column_titles):
        axes[0, col_idx].set_title(title, fontsize=11, pad=7, loc="center")

    for row_idx, group in enumerate(group_order):
        items = grouped[group][:2]
        for pair_idx in range(2):
            if pair_idx >= len(items):
                axes[row_idx, pair_idx].axis("off")
                axes[row_idx, pair_idx + 2].axis("off")
                continue
            item = items[pair_idx]
            image = Image.open(item["path"]).convert("RGB").resize((256, 256))
            if base_mode == "gray":
                image = to_gray_rgb(image)
            overlay = Image.open(item["overlay_path"]).convert("RGB").resize((256, 256))
            axes[row_idx, pair_idx].imshow(image)
            axes[row_idx, pair_idx + 2].imshow(overlay)
            for col in (pair_idx, pair_idx + 2):
                axes[row_idx, col].set_xticks([])
                axes[row_idx, col].set_yticks([])
                for spine in axes[row_idx, col].spines.values():
                    spine.set_visible(True)
                    spine.set_linewidth(0.6)
                    spine.set_color("#444444")
        axes[row_idx, 0].set_ylabel(group_labels[group], fontsize=11, rotation=90, labelpad=14)

    fig.text(
        0.5,
        0.035,
        "Left: grayscale height-map inputs. Right: corresponding Grad-CAM overlays.",
        ha="center",
        va="center",
        fontsize=10,
    )
    fig.subplots_adjust(left=0.115, right=0.985, top=0.925, bottom=0.075, wspace=0.025, hspace=0.075)
    png_path = output_dir / "hmct_net_grad_cam_panel.png"
    pdf_path = output_dir / "hmct_net_grad_cam_panel.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(png_path)
    print(pdf_path)


def parse_args():
    parser = argparse.ArgumentParser(description="Generate paper Grad-CAM panels for HMCT variants.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--model_variant", default="hc_morph_swin_t")
    parser.add_argument("--data_root", default="./data/real_augmented_v2/test")
    parser.add_argument("--output_dir", default="./reports/hmct_story/paper_experiments/grad_cam")
    parser.add_argument("--target_stage", type=int, default=2, choices=[1, 2, 3, 4])
    parser.add_argument("--target_class", choices=["pred", "true"], default="pred")
    parser.add_argument("--max_per_group", type=int, default=1)
    parser.add_argument(
        "--max_scan_per_class",
        type=int,
        default=0,
        help="Limit scanned test images per class before selecting Grad-CAM cases; 0 scans all images.",
    )
    parser.add_argument("--alpha", type=float, default=0.45)
    parser.add_argument(
        "--smooth_sigma",
        type=float,
        default=1.5,
        help="Gaussian smoothing applied after CAM upsampling; set 0 to disable.",
    )
    parser.add_argument(
        "--pre_smooth_sigma",
        type=float,
        default=0.0,
        help="Gaussian smoothing applied on the raw low-resolution CAM before upsampling.",
    )
    parser.add_argument(
        "--resize_interpolation",
        choices=["nearest", "linear", "cubic", "lanczos"],
        default="cubic",
        help="Interpolation used when expanding CAM maps to image size.",
    )
    parser.add_argument(
        "--cam_gamma",
        type=float,
        default=1.0,
        help="Power-law display adjustment after CAM normalization; values below 1 reveal mid responses.",
    )
    parser.add_argument(
        "--manual_case",
        action="append",
        default=[],
        help="Force a displayed case with group:path, e.g. tight_as_leak:data/.../image.jpg.",
    )
    parser.add_argument("--base_mode", choices=["gray", "rgb"], default="gray")
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = build_variant_model(args.model_variant, num_classes=2)
    state_dict, _ = load_checkpoint(args.checkpoint, device)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        print(f"missing_keys={missing}")
        print(f"unexpected_keys={unexpected}")
    model.to(device)
    model.eval()

    target_layer = model.backbone.stages[args.target_stage - 1]
    grad_cam = GradCAM(model, target_layer)
    transform = get_inference_transform(image_size=512)
    samples = list_labeled_images(args.data_root, max_scan_per_class=args.max_scan_per_class)
    manual_cases = parse_manual_cases(args.manual_case)
    selected = select_cases(model, samples, transform, device, args.max_per_group, manual_cases=manual_cases)

    for item in selected:
        image = Image.open(item["path"]).convert("RGB")
        x = transform(image).unsqueeze(0).to(device)
        class_idx = item["pred"] if args.target_class == "pred" else item["true"]
        cam = grad_cam(x, class_idx=class_idx)
        overlay = overlay_cam(
            image,
            cam,
            alpha=args.alpha,
            base_mode=args.base_mode,
            smooth_sigma=args.smooth_sigma,
            interpolation=args.resize_interpolation,
            pre_smooth_sigma=args.pre_smooth_sigma,
            cam_gamma=args.cam_gamma,
        )
        stem = f"{item['group']}_{Path(item['path']).stem}"
        overlay_path = output_dir / f"{stem}_overlay.png"
        cv2.imwrite(str(overlay_path), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
        item["overlay_path"] = overlay_path
        print(f"{item['group']}: {item['path']} -> {overlay_path}")

    grad_cam.close()
    make_panel(selected, output_dir, base_mode=args.base_mode)


if __name__ == "__main__":
    main()
