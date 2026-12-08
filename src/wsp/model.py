"""Tiny MLP: Flatten -> Linear(784,128) -> ReLU -> Linear(128,64) -> ReLU -> Linear(64,10)."""

from __future__ import annotations

import torch
import torch.nn as nn


class TinyMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(784, 128)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(128, 64)
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(64, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.flatten(x)
        x = self.relu1(self.fc1(x))
        x = self.relu2(self.fc2(x))
        return self.fc3(x)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Return the 64-dimensional feature vector h after the second ReLU."""
        x = self.flatten(x)
        x = self.relu1(self.fc1(x))
        return self.relu2(self.fc2(x))

    @torch.no_grad()
    def last_layer(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.fc3.weight.detach().clone(), self.fc3.bias.detach().clone()

    @torch.no_grad()
    def set_last_layer(self, W: torch.Tensor, b: torch.Tensor) -> None:
        self.fc3.weight.copy_(W)
        self.fc3.bias.copy_(b)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def last_layer_param_count() -> int:
    return 64 * 10 + 10  # 650


def total_param_count() -> int:
    return 784 * 128 + 128 + 128 * 64 + 64 + 64 * 10 + 10  # 109,386
