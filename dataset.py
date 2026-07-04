import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.sampler import WeightedRandomSampler
from torchvision import transforms


CLASS_TO_IDX = {"tight": 0, "leak": 1}
IDX_TO_CLASS = {v: k for k, v in CLASS_TO_IDX.items()}


class HeightMapDataset(Dataset):
    def __init__(self, image_dir, transform=None):
        self.image_dir = image_dir
        self.transform = transform
        self.samples = []
        self.class_to_idx = CLASS_TO_IDX
        self.idx_to_class = IDX_TO_CLASS

        for cls_name, label in self.class_to_idx.items():
            cls_folder = os.path.join(image_dir, cls_name)
            if not os.path.isdir(cls_folder):
                continue
            for filename in sorted(os.listdir(cls_folder)):
                if filename.startswith("."):
                    continue
                img_path = os.path.join(cls_folder, filename)
                if os.path.isfile(img_path):
                    self.samples.append((img_path, int(label)))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, torch.tensor(label, dtype=torch.long)

    def get_class_mapping(self):
        return dict(self.class_to_idx)


def get_train_transform(augment_policy="default", image_size=512):
    if augment_policy == "explicit":
        return transforms.Compose([
            transforms.CenterCrop((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])
    return transforms.Compose([
        transforms.RandomRotation(30),
        transforms.RandomHorizontalFlip(),
        transforms.RandomResizedCrop((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


def get_eval_transform(image_size=512):
    return transforms.Compose([
        transforms.CenterCrop((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


def get_inference_transform(image_size=512):
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


def get_dataloader(train_root, val_root, batch_size=16, num_workers=0, pin_memory=False, augment_policy="default"):
    train_dataset = HeightMapDataset(
        image_dir=train_root,
        transform=get_train_transform(augment_policy=augment_policy),
    )
    val_dataset = HeightMapDataset(
        image_dir=val_root,
        transform=get_eval_transform(),
    )

    targets = np.array([int(label) for _, label in train_dataset.samples])
    if len(targets) == 0:
        raise RuntimeError(f"No training images found under {train_root}")
    class_sample_count = {int(t): int((targets == t).sum()) for t in np.unique(targets)}
    class_weight = {label: 1.0 / count for label, count in class_sample_count.items()}
    samples_weight = np.array([class_weight[int(label)] for label in targets])
    sampler = WeightedRandomSampler(torch.from_numpy(samples_weight).double(), len(samples_weight))

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader


LowTimesDataset = HeightMapDataset
