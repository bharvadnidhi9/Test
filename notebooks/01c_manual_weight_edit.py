"""Part 2: diagnose the weak class on dev; hand edits A (bias nudge) and B (direction).

Edits chosen on dev by overall accuracy; judged once on holdout with paired bootstrap CI.
"""

import os
import json
import math
import copy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import numpy as np

from wsp.data import load_fashion_mnist, split_train_val_test, split_dev_holdout, make_loaders, CLASS_NAMES
from wsp.train import train_model
from wsp.model import TinyMLP, last_layer_param_count
from wsp.diagnose import diagnose_dev, per_class_recall
from wsp.edits import apply_bias_nudge, apply_direction_edit
from wsp.evaluate import evaluate_model, paired_bootstrap_ci

SEED_TRAIN = 0
SEED_SPLIT = 1
DEVICE = "cpu"
BATCH = 128
OUT = "results"


def main():
    os.makedirs(OUT, exist_ok=True)
    torch.manual_seed(SEED_TRAIN)

    train_full, test = load_fashion_mnist(root="data", download=True)
    train, val = split_train_val_test(train_full, seed=SEED_TRAIN)
    dev, holdout = split_dev_holdout(val, seed=SEED_SPLIT)
    train_loader, dev_loader, holdout_loader, _ = make_loaders(train, dev, holdout, test, batch_size=BATCH)

    model = TinyMLP().to(DEVICE)
    model.load_state_dict(torch.load(f"{OUT}/base_model.pt", map_location=DEVICE))
    model.eval()

    # --- Diagnosis on dev ---
    diag = diagnose_dev(model, dev_loader, DEVICE, class_names=CLASS_NAMES)
    c = diag["weakest_class"]
    k = diag["most_confused_with"]
    print(f"Weakest class on dev: {CLASS_NAMES[c]} (index {c}), recall={diag['recall'][c]:.4f}")
    print(f"Most confused with: {CLASS_NAMES[k]} (index {k})")
    print("Per-class recall:", {CLASS_NAMES[i]: round(diag["recall"][i], 3) for i in range(10)})

    base_dev = evaluate_model(model, dev_loader, DEVICE, c=c)
    base_holdout = evaluate_model(model, holdout_loader, DEVICE, c=c)
    print(f"Base: dev acc={base_dev['overall_accuracy']:.4f} holdout acc={base_holdout['overall_accuracy']:.4f}")

    # --- Edit A: bias nudge ---
    print("\n--- Edit A: bias nudge on b[c] ---")
    a_results = []
    for delta in (0.25, 0.5, 1.0, 2.0):
        m = apply_bias_nudge(model, c, delta)
        res = evaluate_model(m, dev_loader, DEVICE, c=c)
        res["strength"] = delta
        a_results.append(res)
        print(f"  delta={delta}: dev acc={res['overall_accuracy']:.4f} recall_c={res['recall_c']:.4f}")
    best_a = max(a_results, key=lambda r: r["overall_accuracy"])
    mA = apply_bias_nudge(model, c, best_a["strength"])
    holdout_A = evaluate_model(mA, holdout_loader, DEVICE, c=c)
    boot_A = paired_bootstrap_ci(model, mA, holdout_loader, DEVICE)
    print(f"  BEST A: delta={best_a['strength']} holdout acc={holdout_A['overall_accuracy']:.4f}")
    print(f"  Bootstrap gain CI: [{boot_A['ci_low']:.4f}, {boot_A['ci_high']:.4f}] includes_zero={boot_A['ci_includes_zero']}")

    # --- Edit B: direction ---
    print("\n--- Edit B: direction edit W[c]+=alpha*d, W[k]-=alpha*d ---")
    b_results = []
    for alpha in (0.05, 0.1, 0.2, 0.5):
        m, d = apply_direction_edit(model, c, k, dev_loader, DEVICE, alpha)
        res = evaluate_model(m, dev_loader, DEVICE, c=c)
        res["strength"] = alpha
        b_results.append(res)
        print(f"  alpha={alpha}: dev acc={res['overall_accuracy']:.4f} recall_c={res['recall_c']:.4f}")
    best_b = max(b_results, key=lambda r: r["overall_accuracy"])
    mB, d = apply_direction_edit(model, c, k, dev_loader, DEVICE, best_b["strength"])
    holdout_B = evaluate_model(mB, holdout_loader, DEVICE, c=c)
    boot_B = paired_bootstrap_ci(model, mB, holdout_loader, DEVICE)
    print(f"  BEST B: alpha={best_b['strength']} holdout acc={holdout_B['overall_accuracy']:.4f}")
    print(f"  Bootstrap gain CI: [{boot_B['ci_low']:.4f}, {boot_B['ci_high']:.4f}] includes_zero={boot_B['ci_includes_zero']}")

    # --- Figure: tradeoff strength vs dev acc ---
    plt.figure()
    plt.plot([r["strength"] for r in a_results], [r["overall_accuracy"] for r in a_results], marker="o", label="A bias nudge")
    plt.plot([r["strength"] for r in b_results], [r["overall_accuracy"] for r in b_results], marker="s", label="B direction")
    plt.axhline(base_dev["overall_accuracy"], color="k", linestyle="--", label="base")
    plt.xlabel("strength (delta / alpha)")
    plt.ylabel("dev overall accuracy")
    plt.title("Hand edits: strength vs dev accuracy")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{OUT}/stage1c_tradeoff.png")
    plt.close()

    results = {
        "part": "1c",
        "seed_train": SEED_TRAIN,
        "seed_split": SEED_SPLIT,
        "device": DEVICE,
        "diagnosis": diag,
        "weakest_class": c,
        "weakest_class_name": CLASS_NAMES[c],
        "most_confused_with": k,
        "most_confused_with_name": CLASS_NAMES[k],
        "base_dev": base_dev,
        "base_holdout": base_holdout,
        "edit_A": {
            "grid": a_results,
            "best_strength": best_a["strength"],
            "best_dev_accuracy": best_a["overall_accuracy"],
            "holdout_accuracy": holdout_A["overall_accuracy"],
            "holdout_recall_c": holdout_A["recall_c"],
            "holdout_precision_c": holdout_A["precision_c"],
            "holdout_accuracy_other": holdout_A["accuracy_other"],
            "bootstrap": boot_A,
            "numbers_changed": 1,
        },
        "edit_B": {
            "grid": b_results,
            "best_strength": best_b["strength"],
            "best_dev_accuracy": best_b["overall_accuracy"],
            "holdout_accuracy": holdout_B["overall_accuracy"],
            "holdout_recall_c": holdout_B["recall_c"],
            "holdout_precision_c": holdout_B["precision_c"],
            "holdout_accuracy_other": holdout_B["accuracy_other"],
            "bootstrap": boot_B,
            "numbers_changed": 128,
        },
    }
    with open(f"{OUT}/stage1c_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {OUT}/stage1c_results.json and {OUT}/stage1c_tradeoff.png")


if __name__ == "__main__":
    main()
