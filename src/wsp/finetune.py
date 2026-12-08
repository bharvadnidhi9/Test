"""Last-layer fine-tuning baseline D (class c up-weighted x3, up to 3 epochs)."""

from __future__ import annotations

import copy
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .model import TinyMLP
from .evaluate import evaluate_model


def fine_tune_last_layer(
    model: TinyMLP,
    train_loader: DataLoader,
    dev_loader: DataLoader,
    c: int,
    device: str = "cpu",
    max_epochs: int = 3,
    class_c_weight: float = 3.0,
    lr: float = 1e-3,
    seed: int = 0,
) -> dict:
    """Fine-tune only the last layer with class c up-weighted.

    Returns dict with best model (by dev overall accuracy), best epoch, history.
    """
    torch.manual_seed(seed)
    m = copy.deepcopy(model)
    for p in m.parameters():
        p.requires_grad = False
    for p in m.fc3.parameters():
        p.requires_grad = True

    criterion = nn.CrossEntropyLoss(reduction="none")
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, m.parameters()), lr=lr)

    history = []
    best = None
    best_score = -1.0
    best_epoch = 0

    for epoch in range(1, max_epochs + 1):
        m.train()
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            logits = m(x)
            loss_vec = criterion(logits, y)
            weights = torch.where(y == c, torch.tensor(class_c_weight, device=device), torch.tensor(1.0, device=device))
            loss = (loss_vec * weights).mean()
            loss.backward()
            optimizer.step()

        res = evaluate_model(m, dev_loader, device, c=c)
        history.append({"epoch": epoch, **res})
        if res["overall_accuracy"] > best_score:
            best_score = res["overall_accuracy"]
            best = copy.deepcopy(m)
            best_epoch = epoch

    return {"best_model": best, "best_epoch": best_epoch, "best_dev_accuracy": best_score, "history": history}
