"""WSP-Lite: tiny weight-space programming experiments on Fashion-MNIST."""

from .model import TinyMLP, count_params
from .data import load_fashion_mnist, split_train_val_test, split_dev_holdout
from .train import train_model, choose_learning_rate
from .diagnose import diagnose_dev
from .edits import apply_bias_nudge, apply_direction_edit, grid_search_edit
from .llm_editor import LLMEditor
from .finetune import fine_tune_last_layer
from .evaluate import evaluate_model, paired_bootstrap_ci

__all__ = [
    "TinyMLP",
    "count_params",
    "load_fashion_mnist",
    "split_train_val_test",
    "split_dev_holdout",
    "train_model",
    "choose_learning_rate",
    "diagnose_dev",
    "apply_bias_nudge",
    "apply_direction_edit",
    "grid_search_edit",
    "LLMEditor",
    "fine_tune_last_layer",
    "evaluate_model",
    "paired_bootstrap_ci",
]
