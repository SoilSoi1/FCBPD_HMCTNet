import argparse
import csv
import json
import sys
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.experiments.hmct_variants import build_variant_model


def profile_variant(variant, image_size, device):
    model = build_variant_model(variant, num_classes=2).to(device).eval()
    x = torch.randn(1, 3, image_size, image_size, device=device)
    params = sum(p.numel() for p in model.parameters())
    with torch.no_grad():
        model(x)
        activities = [ProfilerActivity.CPU]
        if device.type == "cuda":
            activities.append(ProfilerActivity.CUDA)
        with profile(activities=activities, with_flops=True) as prof:
            model(x)
    flops = sum(event.flops for event in prof.key_averages() if event.flops)
    return {
        "variant": variant,
        "input_size": image_size,
        "params_m": params / 1_000_000.0,
        "flops_g": flops / 1_000_000_000.0,
        "note": "Estimated with torch.profiler(with_flops=True) for one 512x512 forward pass.",
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Profile HMCT variant FLOPs.")
    parser.add_argument("--variants", nargs="+", required=True)
    parser.add_argument("--image_size", type=int, default=512)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)
    rows = [profile_variant(variant, args.image_size, device) for variant in args.variants]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.suffix.lower() == ".json":
        output.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    else:
        with output.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print(output)


if __name__ == "__main__":
    main()
