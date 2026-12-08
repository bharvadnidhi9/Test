"""Part 3: LLM edit C, last-layer fine-tune D, final comparison with bootstrap CIs.

Run after 01b and 01c. Produces results/stage1d_comparison.csv and
results/stage1d_transcript.json and prints the final comparison table.
"""

import os
import json
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import numpy as np

from wsp.data import load_fashion_mnist, split_train_val_test, split_dev_holdout, make_loaders, CLASS_NAMES
from wsp.train import train_model
from wsp.model import TinyMLP, last_layer_param_count
from wsp.diagnose import diagnose_dev, per_class_recall, confusion_matrix
from wsp.edits import apply_bias_nudge, apply_direction_edit
from wsp.llm_editor import LLMEditor
from wsp.finetune import fine_tune_last_layer
from wsp.evaluate import evaluate_model, paired_bootstrap_ci

SEED_TRAIN = 0
SEED_SPLIT = 1
DEVICE = "cpu"
BATCH = 128
OUT = "results"


def class_mean_features(model, loader, device, c, k):
    model.eval()
    feats_c, feats_k = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            h = model.features(x)
            for i in range(y.size(0)):
                lab = y[i].item()
                if lab == c:
                    feats_c.append(h[i])
                elif lab == k:
                    feats_k.append(h[i])
    def mean_or_zero(feats):
        if not feats:
            return [0.0] * 64
        return torch.stack(feats).mean(dim=0).tolist()
    return {
        CLASS_NAMES[c]: mean_or_zero(feats_c),
        CLASS_NAMES[k]: mean_or_zero(feats_k),
    }


def main():
    os.makedirs(OUT, exist_ok=True)
    torch.manual_seed(SEED_TRAIN)

    train_full, test = load_fashion_mnist(root="data", download=True)
    train, val = split_train_val_test(train_full, seed=SEED_TRAIN)
    dev, holdout = split_dev_holdout(val, seed=SEED_SPLIT)
    train_loader, dev_loader, holdout_loader, test_loader = make_loaders(train, dev, holdout, test, batch_size=BATCH)

    model = TinyMLP().to(DEVICE)
    model.load_state_dict(torch.load(f"{OUT}/base_model.pt", map_location=DEVICE))
    model.eval()

    # Diagnosis on dev
    diag = diagnose_dev(model, dev_loader, DEVICE, class_names=CLASS_NAMES)
    c = diag["weakest_class"]
    k = diag["most_confused_with"]
    print(f"Weakest class: {CLASS_NAMES[c]} (index {c}); most confused with {CLASS_NAMES[k]} (index {k})")

    base_dev = evaluate_model(model, dev_loader, DEVICE, c=c)
    base_holdout = evaluate_model(model, holdout_loader, DEVICE, c=c)
    print(f"Base holdout accuracy: {base_holdout['overall_accuracy']:.4f}")

    # ---- Edit C: LLM editor (heuristic fallback when no LLM connected) ----
    print("\n--- Edit C: LLM editor ---")
    cmf = class_mean_features(model, dev_loader, DEVICE, c, k)
    editor = LLMEditor(
        llm_call=None,  # set to a callable(prompt)->str to use a real model
        transcript_path=f"{OUT}/stage1d_transcript.json",
        device=DEVICE,
    )
    recall_by_class = {CLASS_NAMES[i]: diag["recall"][i] for i in range(10)}
    outC = editor.propose_and_apply(
        model, c, k, dev_loader, recall_by_class, cmf, CLASS_NAMES,
        best_strengths=(0.25, 0.5, 1.0),
    )
    editor.save_transcript()
    bestC = outC["best_model"]
    editC = outC["best_edit"]
    holdout_C = evaluate_model(bestC, holdout_loader, DEVICE, c=c)
    boot_C = paired_bootstrap_ci(model, bestC, holdout_loader, DEVICE)
    print(f"  LLM best: round={editC['round']} numbers_changed={editC['numbers_changed']}")
    print(f"  holdout acc={holdout_C['overall_accuracy']:.4f} "
          f"gain CI=[{boot_C['ci_low']:.4f}, {boot_C['ci_high']:.4f}] "
          f"includes_zero={boot_C['ci_includes_zero']}")

    # ---- Edit D: last-layer fine-tune ----
    print("\n--- Edit D: last-layer fine-tune (class c up-weighted x3) ---")
    outD = fine_tune_last_layer(model, train_loader, dev_loader, c, device=DEVICE, max_epochs=3, seed=SEED_TRAIN)
    bestD = outD["best_model"]
    holdout_D = evaluate_model(bestD, holdout_loader, DEVICE, c=c)
    boot_D = paired_bootstrap_ci(model, bestD, holdout_loader, DEVICE)
    print(f"  best epoch={outD['best_epoch']} dev_acc={outD['best_dev_accuracy']:.4f}")
    print(f"  holdout acc={holdout_D['overall_accuracy']:.4f} "
          f"gain CI=[{boot_D['ci_low']:.4f}, {boot_D['ci_high']:.4f}] "
          f"includes_zero={boot_D['ci_includes_zero']}")

    # ---- Re-evaluate A and B at their best strengths for the final table ----
    print("\n--- Re-evaluating A and B for final table ---")
    a_grid = []
    for delta in (0.25, 0.5, 1.0, 2.0):
        m = apply_bias_nudge(model, c, delta)
        res = evaluate_model(m, dev_loader, DEVICE, c=c)
        res["strength"] = delta
        a_grid.append(res)
    best_a = max(a_grid, key=lambda r: r["overall_accuracy"])
    mA = apply_bias_nudge(model, c, best_a["strength"])
    holdout_A = evaluate_model(mA, holdout_loader, DEVICE, c=c)
    boot_A = paired_bootstrap_ci(model, mA, holdout_loader, DEVICE)

    b_grid = []
    for alpha in (0.05, 0.1, 0.2, 0.5):
        m, _ = apply_direction_edit(model, c, k, dev_loader, DEVICE, alpha)
        res = evaluate_model(m, dev_loader, DEVICE, c=c)
        res["strength"] = alpha
        b_grid.append(res)
    best_b = max(b_grid, key=lambda r: r["overall_accuracy"])
    mB, _ = apply_direction_edit(model, c, k, dev_loader, DEVICE, best_b["strength"])
    holdout_B = evaluate_model(mB, holdout_loader, DEVICE, c=c)
    boot_B = paired_bootstrap_ci(model, mB, holdout_loader, DEVICE)

    # ---- Final comparison table ----
    rows = [
        ("Baseline (no edit)", 0, base_holdout, None, None, None),
        ("A: bias nudge", 1, holdout_A, boot_A, best_a["strength"], None),
        ("B: direction", 128, holdout_B, boot_B, best_b["strength"], None),
        ("C: LLM edit", editC["numbers_changed"], holdout_C, boot_C, None, editC),
        ("D: last-layer fine-tune", 650, holdout_D, boot_D, outD["best_epoch"], None),
    ]

    print("\n" + "=" * 78)
    print("FINAL COMPARISON (holdout)")
    print("=" * 78)
    print(f"{'Method':<24} {'#changed':>8} {'acc':>7} {'gain':>8} {'95% CI':>20} {'recall_c':>8} {'acc_other':>9}")
    print("-" * 78)
    table = []
    for name, nchanged, holdout, boot, strength, extra in rows:
        gain = holdout["overall_accuracy"] - base_holdout["overall_accuracy"]
        if boot is None:
            ci_str = "-"
            ci_incl = None
        else:
            ci_str = f"[{boot['ci_low']:+.4f}, {boot['ci_high']:+.4f}]"
            ci_incl = boot["ci_includes_zero"]
        print(f"{name:<24} {nchanged:>8} {holdout['overall_accuracy']:>7.4f} "
              f"{gain:>+8.4f} {ci_str:>20} {holdout['recall_c']:>8.4f} {holdout['accuracy_other']:>9.4f}")
        table.append({
            "method": name,
            "numbers_changed": nchanged,
            "holdout_accuracy": holdout["overall_accuracy"],
            "gain_over_base": gain,
            "ci_low": boot["ci_low"] if boot else None,
            "ci_high": boot["ci_high"] if boot else None,
            "ci_includes_zero": ci_incl,
            "recall_c": holdout["recall_c"],
            "precision_c": holdout["precision_c"],
            "accuracy_other": holdout["accuracy_other"],
            "strength": strength,
            "extra": extra,
        })

    with open(f"{OUT}/stage1d_comparison.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "method", "numbers_changed", "holdout_accuracy", "gain_over_base",
            "ci_low", "ci_high", "ci_includes_zero", "recall_c", "precision_c",
            "accuracy_other", "strength",
        ])
        writer.writeheader()
        for row in table:
            writer.writerow({k: row[k] for k in writer.fieldnames})
    print(f"\nSaved {OUT}/stage1d_comparison.csv and {OUT}/stage1d_transcript.json")

    # ---- Figure: comparison bar chart ----
    methods = [r["method"] for r in table]
    accs = [r["holdout_accuracy"] for r in table]
    plt.figure(figsize=(8, 4))
    bars = plt.bar(methods, accs)
    bars[0].set_color("gray")
    for i, b in enumerate(bars[1:], start=1):
        b.set_color("C0" if table[i]["ci_includes_zero"] else "C2")
    plt.axhline(base_holdout["overall_accuracy"], color="k", linestyle="--", label="base")
    plt.ylabel("holdout accuracy")
    plt.title("Final comparison: holdout accuracy by method")
    plt.ylim(0, 1)
    plt.legend()
    plt.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(f"{OUT}/stage1d_comparison.png")
    plt.close()


if __name__ == "__main__":
    main()
