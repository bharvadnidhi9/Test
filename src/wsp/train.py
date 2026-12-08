"""Training loop and learning-rate selection for the tiny MLP."""

from __future__ import annotations

import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .model import TinyMLP


def _accuracy(model: TinyMLP, loader: DataLoader, device: str) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            pred = model(x).argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)
    return correct / total


def train_model(
    train_loader: DataLoader,
    val_loader: DataLoader,
    lr: float = 1e-3,
    epochs: int = 10,
    device: str = "cpu",
    seed: int = 0,
) -> tuple[TinyMLP, list[dict]]:
    """Train TinyMLP with Adam + cross-entropy. Returns model and per-epoch history."""
    torch.manual_seed(seed)
    model = TinyMLP().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        running_loss = 0.0
        n_batches = 0
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            n_batches += 1
        train_loss = running_loss / max(n_batches, 1)
        val_acc = _accuracy(model, val_loader, device)
        history.append(
            {
                "epoch": epoch,
                "lr": lr,
                "train_loss": train_loss,
                "val_accuracy": val_acc,
                "seconds": time.time() - t0,
            }
        )
    return model, history


def choose_learning_rate(
    train_loader: DataLoader,
    val_loader: DataLoader,
    lrs=(1e-4, 1e-3, 1e-2),
    epochs: int = 5,
    device: str = "cpu",
    seed: int = 0,
) -> tuple[float, list[dict], TinyMLP]:
    """Pick the LR with best validation accuracy after `epochs` epochs."""
    results = []
    best_lr = None
    best_acc = -1.0
    best_model = None
    for lr in lrs:
        model, history = train_model(
            train_loader, val_loader, lr=lr, epochs=epochs, device=device, seed=seed
        )
        acc = history[-1]["val_accuracy"]
        results.append({"lr": lr, "val_accuracy": acc, "epochs": epochs})
        if acc > best_acc:
            best_acc = acc
            best_lr = lr
            best_model = model
    return best_lr, results, best_model
