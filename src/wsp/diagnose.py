"""Diagnosis on the dev set: per-class recall, weakest class, most confused class."""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader

from .model import TinyMLP


@torch.no_grad()
def confusion_matrix(model: TinyMLP, loader: DataLoader, device: str, num_classes: int = 10):
    model.eval()
    cm = torch.zeros(num_classes, num_classes, dtype=torch.long)
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        pred = model(x).argmax(dim=1)
        for t, p in zip(y.tolist(), pred.tolist()):
            cm[t, p] += 1
    return cm


@torch.no_grad()
def per_class_recall(model: TinyMLP, loader: DataLoader, device: str, num_classes: int = 10):
    cm = confusion_matrix(model, loader, device, num_classes)
    recall = torch.zeros(num_classes, dtype=torch.float64)
    for c in range(num_classes):
        total = cm[c].sum().item()
        recall[c] = cm[c, c].item() / total if total > 0 else float("nan")
    return recall, cm


def diagnose_dev(model: TinyMLP, dev_loader: DataLoader, device: str, class_names=None):
    """Return diagnosis dict: recall per class, weakest class c, most confused k."""
    recall, cm = per_class_recall(model, dev_loader, device)
    recall_list = recall.tolist()
    c = int(torch.argmin(recall).item())  # weakest class on dev
    # class k that c is most often confused with (exclude diagonal)
    row = cm[c].clone()
    row[c] = 0
    k = int(torch.argmax(row).item())
    if class_names is None:
        class_names = [f"class {i}" for i in range(len(recall_list))]
    return {
        "recall": recall_list,
        "recall_by_class": {class_names[i]: recall_list[i] for i in range(len(recall_list))},
        "weakest_class": c,
        "weakest_class_name": class_names[c],
        "most_confused_with": k,
        "most_confused_with_name": class_names[k],
        "confusion_matrix": cm.tolist(),
    }
