import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from dataset import get_dataloader
from scripts.experiments.hmct_variants import (
    build_variant_model,
    variant_choices,
    variant_description,
    variant_name,
)
from train import load_model_state
from trainer import Trainer
from utils import create_exp_folder


torch.manual_seed(42)
np.random.seed(42)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


def parse_args(config):
    parser = argparse.ArgumentParser(description="Train an HMCT-Net variant.")
    parser.add_argument("--model_variant", choices=variant_choices(), required=True)
    parser.add_argument("--data_root", default=config["root"])
    parser.add_argument("--log_root", default="./experiments/runs_hmct_paper")
    parser.add_argument("--num_workers", type=int, default=config["num_workers"])
    parser.add_argument("--batch_size", type=int, default=config["batch_size"])
    parser.add_argument("--epochs", type=int, default=config["epochs"])
    parser.add_argument("--lr", type=float, default=config["lr"])
    parser.add_argument("--resume", default=None)
    parser.add_argument("--augment_policy", choices=["default", "explicit"], default=config.get("augment_policy", "explicit"))
    return parser.parse_args()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(PROJECT_ROOT / "config.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    args = parse_args(config)
    config.update(vars(args))
    config.setdefault("pin_memory", True)
    config.setdefault("num_classes", 2)
    config.setdefault("pos_label", 1)
    config["model_name"] = variant_name(config["model_variant"])
    config["variant_description"] = variant_description(config["model_variant"])

    train_loader, val_loader = get_dataloader(
        train_root=os.path.join(config["data_root"], "train"),
        val_root=os.path.join(config["data_root"], "val"),
        batch_size=config["batch_size"],
        num_workers=config["num_workers"],
        pin_memory=config["pin_memory"],
        augment_policy=config.get("augment_policy", "explicit"),
    )

    model = build_variant_model(config["model_variant"], num_classes=config["num_classes"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=0.01)
    criterion = torch.nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=20, T_mult=2, eta_min=1e-8
    )

    checkpoint = {}
    start_epoch = 0
    if config.get("resume") and os.path.exists(config["resume"]):
        checkpoint = load_model_state(model, config["resume"], device)
        if "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if checkpoint.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_epoch = checkpoint.get("epoch", -1) + 1

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        criterion=criterion,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        device=device,
        log_root=create_exp_folder(config["log_root"]),
    )
    if checkpoint:
        trainer.best_val_acc = checkpoint.get("best_val_acc", 0.0)
    trainer.fit(start_epoch=start_epoch)


if __name__ == "__main__":
    main()
