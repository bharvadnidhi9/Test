"""Hand-made weight edits A (bias nudge) and B (direction edit)."""

from __future__ import annotations

import copy
import torch
from torch.utils.data import DataLoader

from .model import TinyMLP, count_params
from .evaluate import evaluate_model


@torch.no_grad()
def apply_bias_nudge(model: TinyMLP, c: int, delta: float) -> TinyMLP:
    """Edit A: add delta to b[c]. Returns a deep copy with 1 number changed."""
    m = copy.deepcopy(model)
    m.requires_grad_(False)
    m.fc3.bias[c] += delta
    return m


@torch.no_grad()
def apply_direction_edit(
    model: TinyMLP, c: int, k: int, dev_loader: DataLoader, device: str, alpha: float
) -> tuple[TinyMLP, torch.Tensor]:
    """Edit B: d = mean(h|c) - mean(h|k) on dev; W[c] += alpha*d, W[k] -= alpha*d.

    Returns (edited model, direction d). 128 numbers changed.
    """
    model.eval()
    feats_c = []
    feats_k = []
    for x, y in dev_loader:
        x = x.to(device)
        y = y.to(device)
        h = model.features(x)
        for i in range(y.size(0)):
            label = y[i].item()
            if label == c:
                feats_c.append(h[i].detach().clone())
            elif label == k:
                feats_k.append(h[i].detach().clone())
    if not feats_c or not feats_k:
        raise ValueError(f"Not enough dev examples for class {c} or {k}")
    mean_c = torch.stack(feats_c).mean(dim=0)
    mean_k = torch.stack(feats_k).mean(dim=0)
    d = mean_c - mean_k
    d = d / (d.norm() + 1e-12)  # unit-norm direction; strength is controlled by alpha

    m = copy.deepcopy(model)
    m.requires_grad_(False)
    m.fc3.weight[c] += alpha * d
    m.fc3.weight[k] -= alpha * d
    return m, d


@torch.no_grad()
def grid_search_edit(
    apply_fn,
    model: TinyMLP,
    dev_loader: DataLoader,
    device: str,
    strengths,
    metric: str = "overall_accuracy",
) -> dict:
    """Try each strength on dev, return best by overall accuracy."""
    best = None
    for s in strengths:
        m = apply_fn(model, s)
        res = evaluate_model(m, dev_loader, device)
        score = res[metric]
        if best is None or score > best[metric]:
            best = {**res, "strength": s}
    return best
