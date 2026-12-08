"""Holdout evaluation metrics and paired bootstrap confidence intervals."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader

from .model import TinyMLP


@torch.no_grad()
def evaluate_model(model: TinyMLP, loader: DataLoader, device: str, c: int | None = None) -> dict:
    """Overall accuracy; if c is given, also recall/precision of class c and accuracy of others."""
    model.eval()
    correct = 0
    total = 0
    tp = 0
    pred_c = 0
    actual_c = 0
    other_correct = 0
    other_total = 0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        pred = model(x).argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.size(0)
        if c is not None:
            tp += ((pred == c) & (y == c)).sum().item()
            pred_c += (pred == c).sum().item()
            actual_c += (y == c).sum().item()
            mask = y != c
            other_correct += ((pred == y) & mask).sum().item()
            other_total += mask.sum().item()
    result = {"overall_accuracy": correct / total if total else 0.0}
    if c is not None:
        result["recall_c"] = tp / actual_c if actual_c else 0.0
        result["precision_c"] = tp / pred_c if pred_c else 0.0
        result["accuracy_other"] = other_correct / other_total if other_total else 0.0
    return result


def _model_predictions(model: TinyMLP, loader: DataLoader, device: str):
    model.eval()
    all_pred = []
    all_y = []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            pred = model(x).argmax(dim=1)
            all_pred.append(pred.cpu().numpy())
            all_y.append(y.cpu().numpy())
    return np.concatenate(all_pred), np.concatenate(all_y)


def paired_bootstrap_ci(
    model_base: TinyMLP,
    model_edited: TinyMLP,
    loader: DataLoader,
    device: str,
    n_resamples: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict:
    """Paired bootstrap 95% CI for the accuracy gain (edited - base) on holdout.

    Resamples holdout examples with replacement, computing both models'
    accuracy on the same resample (paired), then takes the difference.
    """
    pred_base, y = _model_predictions(model_base, loader, device)
    pred_edited, _ = _model_predictions(model_edited, loader, device)
    n = len(y)
    rng = np.random.default_rng(seed)
    gains = np.empty(n_resamples, dtype=np.float64)
    base_acc = (pred_base == y).mean()
    edited_acc = (pred_edited == y).mean()
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        a_base = (pred_base[idx] == y[idx]).mean()
        a_edited = (pred_edited[idx] == y[idx]).mean()
        gains[i] = a_edited - a_base
    lo = np.percentile(gains, 100 * alpha / 2)
    hi = np.percentile(gains, 100 * (1 - alpha / 2))
    p_value = float((np.abs(gains) >= np.abs(edited_acc - base_acc)).mean())
    return {
        "base_accuracy": float(base_acc),
        "edited_accuracy": float(edited_acc),
        "gain": float(edited_acc - base_acc),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "ci_includes_zero": bool(lo <= 0 <= hi),
        "n_resamples": int(n_resamples),
        "p_value": float(p_value),
    }
