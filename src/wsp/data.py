"""Data loading and splits for Fashion-MNIST.

Splits (all with fixed seeds):
- seed 0: 50,000 train / 10,000 validation / 10,000 test
- seed 1 (on validation): 5,000 dev / 5,000 holdout
"""

from __future__ import annotations

import torch
from torch.utils.data import random_split, DataLoader, Subset
from torchvision import datasets, transforms


CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]

NUM_CLASSES = len(CLASS_NAMES)


def _transform() -> transforms.Compose:
    return transforms.Compose([transforms.ToTensor()])


def load_fashion_mnist(root: str = "data", download: bool = True):
    """Return (train_full, test) datasets with the standard transform."""
    tfm = _transform()
    train_full = datasets.FashionMNIST(root=root, train=True, download=download, transform=tfm)
    test = datasets.FashionMNIST(root=root, train=False, download=download, transform=tfm)
    return train_full, test


def split_train_val_test(train_full, n_train: int = 50_000, n_val: int = 10_000, seed: int = 0):
    """Split train_full into train/val; test is separate (10,000)."""
    n_test = len(train_full) - n_train - n_val
    generator = torch.Generator().manual_seed(seed)
    train, val, _ = random_split(train_full, [n_train, n_val, n_test], generator=generator)
    return train, val


def split_dev_holdout(val, n_dev: int = 5_000, n_holdout: int = 5_000, seed: int = 1):
    """Split validation into dev and holdout."""
    generator = torch.Generator().manual_seed(seed)
    dev, holdout = random_split(val, [n_dev, n_holdout], generator=generator)
    return dev, holdout


def make_loaders(train, dev, holdout, test, batch_size: int = 128):
    return (
        DataLoader(train, batch_size=batch_size, shuffle=True),
        DataLoader(dev, batch_size=batch_size, shuffle=False),
        DataLoader(holdout, batch_size=batch_size, shuffle=False),
        DataLoader(test, batch_size=batch_size, shuffle=False),
    )
