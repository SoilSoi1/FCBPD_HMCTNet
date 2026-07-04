import csv
import logging
import os

import numpy as np
import torch
import tqdm
from sklearn.metrics import f1_score, precision_score, recall_score
from torch.utils.tensorboard import SummaryWriter


class Trainer:
    def __init__(self, model, train_loader, val_loader, optimizer, scheduler, criterion, device, config, log_root):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.criterion = criterion
        self.device = device
        self.config = config
        self.log_root = log_root
        self.writer = SummaryWriter(log_dir=log_root)
        self.best_val_acc = 0.0

        self.logger = logging.getLogger("Trainer")
        self.logger.setLevel(logging.INFO)
        if not self.logger.handlers:
            fh = logging.FileHandler(os.path.join(log_root, "train.log"))
            fh.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
            self.logger.addHandler(fh)
            sh = logging.StreamHandler()
            sh.setFormatter(logging.Formatter("%(message)s"))
            self.logger.addHandler(sh)

        self.logger.info(f"Logging samples from: {self.config['data_root']}")

        self.csv_file = f"{self.log_root}/log.csv"
        with open(self.csv_file, mode="w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "epoch", "train_loss", "train_acc", "val_loss", "val_acc",
                "val_precision", "val_recall", "val_f1",
            ])

        self.batch_csv_file = f"{self.log_root}/batch_log.csv"
        with open(self.batch_csv_file, mode="w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "epoch", "batch_idx", "global_step", "batch_size", "batch_loss",
                "batch_acc", "running_loss", "running_acc", "lr",
            ])

    def train_one_epoch(self, epoch):
        self.model.train()
        train_loss = 0.0
        n_samples = 0
        correct = 0
        total = 0
        current_lr = self.optimizer.param_groups[0]["lr"]

        with open(self.batch_csv_file, mode="a", newline="") as f:
            batch_writer = csv.writer(f)
            for batch_idx, (images, labels) in enumerate(tqdm.tqdm(self.train_loader)):
                images = images.to(self.device)
                labels = labels.to(self.device)

                self.optimizer.zero_grad()
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                loss.backward()
                self.optimizer.step()

                batch_size = labels.size(0)
                train_loss += loss.item() * batch_size
                preds = outputs.argmax(dim=1)
                batch_correct = (preds == labels).sum().item()
                correct += batch_correct
                total += batch_size
                n_samples += batch_size

                batch_acc = batch_correct / batch_size if batch_size > 0 else 0.0
                running_loss = train_loss / n_samples if n_samples > 0 else 0.0
                running_acc = correct / total if total > 0 else 0.0
                global_step = epoch * len(self.train_loader) + batch_idx
                current_lr = self.optimizer.param_groups[0]["lr"]
                batch_writer.writerow([
                    epoch, batch_idx, global_step, batch_size, loss.item(),
                    batch_acc, running_loss, running_acc, current_lr,
                ])
                self.writer.add_scalar("Batch/train_loss", loss.item(), global_step)
                self.writer.add_scalar("Batch/train_acc", batch_acc, global_step)

        if self.scheduler is not None:
            self.scheduler.step()
            current_lr = self.optimizer.param_groups[0]["lr"]
            self.writer.add_scalar("LR/current", current_lr, epoch)

        train_loss /= n_samples if n_samples > 0 else 1.0
        train_acc = correct / total if total > 0 else 0.0
        self.logger.info(
            f"Epoch [{epoch + 1}/{self.config['epochs']}], "
            f"Train_Loss: {train_loss:.4f}, Train_Accuracy: {train_acc:.4f}, LR: {current_lr:.2e}"
        )
        self.writer.add_scalar("Loss/train", train_loss, epoch)
        self.writer.add_scalar("Accuracy/train", train_acc, epoch)
        return train_loss, train_acc

    def validate_one_epoch(self, epoch):
        self.model.eval()
        val_loss = 0.0
        n_samples = 0
        all_preds = []
        all_labels = []
        all_probs = []

        pos_label = self.config.get("pos_label", 1)
        num_classes = self.config.get("num_classes", 2)
        pos_idx = pos_label if num_classes == 2 else None

        with torch.no_grad():
            for images, labels in tqdm.tqdm(self.val_loader):
                images = images.to(self.device)
                labels = labels.to(self.device)
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                val_loss += loss.item() * labels.size(0)

                probs = torch.softmax(outputs, dim=1)
                preds = probs.argmax(dim=1)
                if pos_idx is not None:
                    all_probs.extend(probs[:, pos_idx].cpu().numpy())
                all_preds.extend(preds.cpu().numpy().tolist())
                all_labels.extend(labels.cpu().numpy().tolist())
                n_samples += labels.size(0)

        val_loss /= n_samples if n_samples > 0 else 1.0
        val_acc = (torch.tensor(all_preds) == torch.tensor(all_labels)).float().mean().item()
        if num_classes == 2:
            val_precision = precision_score(all_labels, all_preds, average="binary", pos_label=pos_label, zero_division=0)
            val_recall = recall_score(all_labels, all_preds, average="binary", pos_label=pos_label, zero_division=0)
            val_f1 = f1_score(all_labels, all_preds, average="binary", pos_label=pos_label, zero_division=0)
        else:
            val_precision = precision_score(all_labels, all_preds, average="macro", zero_division=0)
            val_recall = recall_score(all_labels, all_preds, average="macro", zero_division=0)
            val_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)

        if pos_idx is not None and all_probs:
            labels_np = np.array(all_labels)
            labels_binary = (labels_np == pos_label).astype(np.int64)
            try:
                self.writer.add_pr_curve(
                    "PR/val",
                    torch.tensor(labels_binary, dtype=torch.int64),
                    torch.tensor(all_probs, dtype=torch.float32),
                    epoch,
                )
            except Exception:
                pass

        self.logger.info(
            f"Epoch [{epoch + 1}/{self.config['epochs']}], "
            f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}, "
            f"Precision: {val_precision:.4f}, Recall: {val_recall:.4f}, F1: {val_f1:.4f}"
        )
        self.writer.add_scalar("Loss/val", val_loss, epoch)
        self.writer.add_scalar("Accuracy/val", val_acc, epoch)
        self.writer.add_scalar("Precision/val", val_precision, epoch)
        self.writer.add_scalar("Recall/val", val_recall, epoch)
        self.writer.add_scalar("F1/val", val_f1, epoch)
        return val_loss, val_acc, val_precision, val_recall, val_f1

    def fit(self, start_epoch=0):
        for epoch in range(start_epoch, self.config["epochs"]):
            train_loss, train_acc = self.train_one_epoch(epoch)
            val_loss, val_acc, val_precision, val_recall, val_f1 = self.validate_one_epoch(epoch)

            with open(self.csv_file, mode="a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([epoch, train_loss, train_acc, val_loss, val_acc, val_precision, val_recall, val_f1])

            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.logger.info(f"New best model at epoch {epoch + 1}, val_acc={val_acc:.4f} -> saving model.")
                torch.save(
                    {
                        "epoch": epoch,
                        "state_dict": self.model.state_dict(),
                        "best_val_acc": self.best_val_acc,
                        "config": self.config,
                        "class_mapping": {"tight": 0, "leak": 1},
                        "model_name": self.config.get("model_name", "HMCT-Net"),
                    },
                    f"{self.log_root}/best_model.pth",
                )

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler is not None else None,
                    "best_val_acc": self.best_val_acc,
                    "config": self.config,
                    "class_mapping": {"tight": 0, "leak": 1},
                    "model_name": self.config.get("model_name", "HMCT-Net"),
                },
                f"{self.log_root}/last_checkpoint.pth",
            )

            if epoch + 1 == 10:
                self.logger.info("Saving epoch 10 checkpoint.")
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": self.model.state_dict(),
                        "optimizer_state_dict": self.optimizer.state_dict(),
                        "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler is not None else None,
                        "best_val_acc": self.best_val_acc,
                        "config": self.config,
                        "class_mapping": {"tight": 0, "leak": 1},
                        "model_name": self.config.get("model_name", "HMCT-Net"),
                    },
                    f"{self.log_root}/epoch_10_checkpoint.pth",
                )

        self.writer.close()
