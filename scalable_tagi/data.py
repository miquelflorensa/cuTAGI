"""Clean dataset & Near/Far OOD loaders with leak-free stratified train/val/test splits."""

import os
import struct
from typing import Dict, List, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

STATS = {
    "cifar10": ((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010), 10, 32),
    "cifar100": ((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761), 100, 32),
    "tinyimagenet": ((0.4802, 0.4481, 0.3975), (0.2302, 0.2265, 0.2262), 200, 64),
    "imagenet": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225), 1000, 224),
}


def collate_numpy(batch):
    imgs, labels = zip(*batch)
    x = torch.stack(imgs, dim=0).contiguous().numpy()
    y = np.asarray(labels, dtype=np.int32)
    return x, y


class _NumpyImageDataset(Dataset):
    """Wraps an (N, H, W, C) uint8 numpy array with torchvision transforms."""

    def __init__(self, arr: np.ndarray, transform):
        self.arr = arr
        self.transform = transform

    def __len__(self):
        return len(self.arr)

    def __getitem__(self, idx):
        img = self.arr[idx]
        if img.ndim == 2:
            pil = Image.fromarray(img, mode="L").convert("RGB")
        else:
            pil = Image.fromarray(img, mode="RGB")
        return self.transform(pil), 0


def _read_idx_images(path: str) -> np.ndarray:
    with open(path, "rb") as f:
        magic, n, rows, cols = struct.unpack(">IIII", f.read(16))
        assert magic == 2051, f"Unexpected IDX magic: {magic}"
        data = np.frombuffer(f.read(), dtype=np.uint8)
    return data.reshape(n, rows, cols)


def resolve_data_root(data_root: str, dataset: str) -> str:
    """Prefers $SLURM_TMPDIR/<dataset> on HPC clusters (e.g. Narval) if present."""
    slurm_tmp = os.environ.get("SLURM_TMPDIR", "")
    if slurm_tmp and os.path.isdir(os.path.join(slurm_tmp, dataset)):
        return slurm_tmp
    return data_root


def _stratified_split_indices(targets: np.ndarray, val_size: int, seed: int) -> Tuple[List[int], List[int]]:
    """Deterministic stratified split into (train_idx, val_idx) with exact per-class counts."""
    targets = np.asarray(targets, dtype=np.int64)
    classes = np.unique(targets)
    n_classes = len(classes)
    per_class = val_size // n_classes
    rem = val_size - per_class * n_classes
    rng = np.random.default_rng(seed)

    train_idx: List[int] = []
    val_idx: List[int] = []
    for ci, cls in enumerate(classes):
        idx = np.where(targets == cls)[0].copy()
        rng.shuffle(idx)
        n_v = per_class + (1 if ci < rem else 0)
        val_idx.extend(idx[:n_v].tolist())
        train_idx.extend(idx[n_v:].tolist())
    return train_idx, val_idx


def build_loaders(
    dataset: str,
    batch_size: int = 128,
    val_batch_size: int = 256,
    data_root: str = "/home/mf/data",
    num_workers: int = -1,
    seed: int = 0,
    val_split: int = 5000,
    val_split_seed: int = 42,
):
    """Returns (train_loader, val_loader, test_loader, num_classes, n_train_samples).

    When ``val_split > 0``, carves a stratified validation subset (with eval transforms)
    from the training set so the official test set is never touched during training or
    epoch selection. When ``val_split == 0``, ``val_loader`` is ``None`` (fixed-epoch protocol).
    """
    mean, std, num_classes, _ = STATS[dataset]
    eff_root = resolve_data_root(data_root, dataset)
    gen = torch.Generator()
    gen.manual_seed(seed)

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
        root = os.path.join(eff_root, dataset)
        ds_train_full = cls(root=root, train=True, download=False, transform=tf_train)
        ds_val_full = cls(root=root, train=True, download=False, transform=tf_eval)
        ds_test = cls(root=root, train=False, download=False, transform=tf_eval)
        targets = ds_train_full.targets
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
        root = os.path.join(eff_root, "tiny-imagenet-200")
        ds_train_full = datasets.ImageFolder(os.path.join(root, "train"), transform=tf_train)
        ds_val_full = datasets.ImageFolder(os.path.join(root, "train"), transform=tf_eval)
        ds_test = datasets.ImageFolder(os.path.join(root, "val_formatted"), transform=tf_eval)
        targets = ds_train_full.targets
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
        root = os.path.join(eff_root, "imagenet")
        ds_train_full = datasets.ImageFolder(os.path.join(root, "train"), transform=tf_train)
        ds_val_full = datasets.ImageFolder(os.path.join(root, "train"), transform=tf_eval)
        ds_test = datasets.ImageFolder(os.path.join(root, "val"), transform=tf_eval)
        targets = ds_train_full.targets
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    if val_split > 0:
        tr_idx, va_idx = _stratified_split_indices(targets, val_split, seed=val_split_seed)
        ds_train = Subset(ds_train_full, tr_idx)
        ds_val = Subset(ds_val_full, va_idx)
    else:
        ds_train = ds_train_full
        ds_val = None

    pf = 4 if nw > 0 else None
    pw = nw > 0
    train_loader = DataLoader(
        ds_train,
        batch_size=batch_size,
        shuffle=True,
        num_workers=nw,
        prefetch_factor=pf,
        persistent_workers=pw,
        drop_last=True,
        collate_fn=collate_numpy,
        generator=gen,
    )
    val_loader = (
        DataLoader(
            ds_val,
            batch_size=val_batch_size,
            shuffle=False,
            num_workers=min(nw, 8),
            prefetch_factor=pf,
            persistent_workers=pw,
            drop_last=False,
            collate_fn=collate_numpy,
        )
        if ds_val is not None
        else None
    )
    test_loader = DataLoader(
        ds_test,
        batch_size=val_batch_size,
        shuffle=False,
        num_workers=min(nw, 8),
        prefetch_factor=pf,
        persistent_workers=pw,
        drop_last=False,
        collate_fn=collate_numpy,
    )
    return train_loader, val_loader, test_loader, num_classes, len(ds_train)


def build_ood_loaders(
    id_dataset: str,
    val_batch_size: int = 256,
    data_root: str = "/home/mf/data",
    num_workers: int = 4,
) -> Dict[str, DataLoader]:
    """Builds standardized Near and Far OOD loaders normalized with ID statistics."""
    mean, std, _, img_size = STATS[id_dataset]
    tf_ood = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    loaders: Dict[str, DataLoader] = {}

    def wrap(ds):
        return DataLoader(
            ds,
            batch_size=val_batch_size,
            shuffle=False,
            num_workers=num_workers,
            drop_last=False,
            collate_fn=collate_numpy,
        )

    if id_dataset == "cifar10":
        c100_dir = os.path.join(data_root, "cifar100")
        if os.path.isdir(c100_dir):
            loaders["near:cifar100"] = wrap(
                datasets.CIFAR100(root=c100_dir, train=False, download=False, transform=tf_ood)
            )
    elif id_dataset == "cifar100":
        c10_dir = os.path.join(data_root, "cifar10")
        if os.path.isdir(c10_dir):
            loaders["near:cifar10"] = wrap(
                datasets.CIFAR10(root=c10_dir, train=False, download=False, transform=tf_ood)
            )

    ti_dir = os.path.join(data_root, "tiny-imagenet-200", "val_formatted")
    if os.path.isdir(ti_dir) and id_dataset != "tinyimagenet":
        loaders["near:tinyimagenet"] = wrap(datasets.ImageFolder(ti_dir, transform=tf_ood))

    svhn_npy = os.path.join(data_root, "svhn", "test_32x32.npy")
    if os.path.isfile(svhn_npy):
        loaders["far:svhn"] = wrap(_NumpyImageDataset(np.load(svhn_npy), transform=tf_ood))

    mnist_idx = os.path.join(data_root, "mnist", "t10k-images-idx3-ubyte")
    if os.path.isfile(mnist_idx):
        loaders["far:mnist"] = wrap(
            _NumpyImageDataset(_read_idx_images(mnist_idx), transform=tf_ood)
        )

    return loaders
