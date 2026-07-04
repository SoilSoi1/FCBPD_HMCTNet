import argparse
import os
import time

import torch
from PIL import Image

from dataset import get_inference_transform
from scripts.experiments.hmct_variants import build_variant_model


CLASSES = ["tight", "leak"]


def parse_args():
    parser = argparse.ArgumentParser(description="Run inference with HMCT-Net.")
    parser.add_argument("-c", "--checkpoint", default="./artifacts/checkpoints/hmct_net_best.pth")
    parser.add_argument("-i", "--input", required=True, help="Image file or directory")
    parser.add_argument("--model_variant", default="hmct_net")
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def load_state_dict(model, checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = checkpoint.get("state_dict") or checkpoint.get("model_state_dict") or checkpoint
    state_dict = {key.replace("module.", ""): value for key, value in state_dict.items()}
    model.load_state_dict(state_dict, strict=False)


def collect_images(input_path):
    if os.path.isfile(input_path):
        return [input_path]
    if os.path.isdir(input_path):
        images = []
        for root, _, files in os.walk(input_path):
            for filename in files:
                if filename.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
                    images.append(os.path.join(root, filename))
        return sorted(images)
    raise FileNotFoundError(input_path)


def main():
    args = parse_args()
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    model = build_variant_model(args.model_variant, num_classes=2).to(device)
    load_state_dict(model, args.checkpoint, device)
    model.eval()

    transform = get_inference_transform(image_size=512)
    image_paths = collect_images(args.input)
    start = time.perf_counter()
    for path in image_paths:
        image = Image.open(path).convert("RGB")
        x = transform(image).unsqueeze(0).to(device)
        with torch.no_grad():
            probs = torch.softmax(model(x), dim=1).squeeze(0).cpu().numpy()
        pred = int(probs.argmax())
        print(
            f"{path}\tpred={CLASSES[pred]}\t"
            f"tight={probs[0]:.4f}\tleak={probs[1]:.4f}"
        )
    elapsed = time.perf_counter() - start
    if image_paths:
        print(f"images={len(image_paths)} avg_ms={elapsed / len(image_paths) * 1000:.3f}")


if __name__ == "__main__":
    main()
