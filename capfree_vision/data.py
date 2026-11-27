"""Fast, clean dataset loaders for CIFAR-10, CIFAR-100, TinyImageNet-200, and ImageNet-1k."""

import os
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

STATS = {
    "cifar10": ((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010), 10),
    "cifar100": ((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761), 100),
    "tinyimagenet": ((0.4802, 0.4481, 0.3975), (0.2302, 0.2265, 0.2262), 200),
    "imagenet": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225), 1000),
}


def collate_numpy(batch):
    imgs, labels = zip(*batch)
    x = torch.stack(imgs, dim=0).contiguous().numpy()
    y = np.asarray(labels, dtype=np.int32)
    return x, y


def build_loaders(
    dataset: str,
    batch_size: int = 256,
    val_batch_size: int = 256,
    data_root: str = "/home/mf/data",
    num_workers: int = -1,
    seed: int = 0,
):
    mean, std, num_classes = STATS[dataset]
    g = torch.Generator()
    g.manual_seed(seed)

    if dataset in ("cifar10", "cifar100"):
        nw = 4 if num_workers < 0 else num_workers
        tf_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
        tf_eval = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
        cls = datasets.CIFAR10 if dataset == "cifar10" else datasets.CIFAR100
        root = os.path.join(data_root, dataset)
        ds_train = cls(root=root, train=True, download=False, transform=tf_train)
        ds_recal = cls(root=root, train=True, download=False, transform=tf_train)
        ds_val = cls(root=root, train=False, download=False, transform=tf_eval)
    elif dataset == "tinyimagenet":
        nw = 8 if num_workers < 0 else num_workers
        tf_train = transforms.Compose([
            transforms.RandomCrop(64, padding=8),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
        tf_eval = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
        root = os.path.join(data_root, "tiny-imagenet-200")
        ds_train = datasets.ImageFolder(os.path.join(root, "train"), transform=tf_train)
        ds_recal = datasets.ImageFolder(os.path.join(root, "train"), transform=tf_train)
        ds_val = datasets.ImageFolder(os.path.join(root, "val_formatted"), transform=tf_eval)
    elif dataset == "imagenet":
        nw = 16 if num_workers < 0 else num_workers
        tf_train = transforms.Compose([
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
        tf_eval = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
        root = os.path.join(data_root, "imagenet")
        ds_train = datasets.ImageFolder(os.path.join(root, "train"), transform=tf_train)
        ds_recal = datasets.ImageFolder(os.path.join(root, "train"), transform=tf_train)
        ds_val = datasets.ImageFolder(os.path.join(root, "val"), transform=tf_eval)
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    pf = 4 if nw > 0 else None
    pw = nw > 0
    train_loader = DataLoader(
        ds_train, batch_size=batch_size, shuffle=True, num_workers=nw,
        prefetch_factor=pf, persistent_workers=pw, drop_last=True,
        collate_fn=collate_numpy, generator=g,
    )
    recal_loader = DataLoader(
        ds_recal, batch_size=batch_size, shuffle=True, num_workers=min(nw, 8),
        prefetch_factor=pf, persistent_workers=pw, drop_last=True,
        collate_fn=collate_numpy,
    )
    val_loader = DataLoader(
        ds_val, batch_size=val_batch_size, shuffle=False, num_workers=min(nw, 8),
        prefetch_factor=pf, persistent_workers=pw, drop_last=False,
        collate_fn=collate_numpy,
    )
    return train_loader, recal_loader, val_loader, num_classes
