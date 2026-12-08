"""Part 1: data, train the tiny network, choose LR, evaluate once on test."""

import os
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from wsp.data import load_fashion_mnist, split_train_val_test, make_loaders, CLASS_NAMES
from wsp.train import choose_learning_rate, train_model, _accuracy
from wsp.model import TinyMLP, total_param_count, count_params
from wsp.evaluate import evaluate_model

SEED = 0
DEVICE = "cpu"
BATCH = 128
OUT = "results"


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs("data", exist_ok=True)
    torch.manual_seed(SEED)

    train_full, test = load_fashion_mnist(root="data", download=True)
    train, val = split_train_val_test(train_full, seed=SEED)
    train_loader, val_loader, _, test_loader = make_loaders(train, val, val, test, batch_size=BATCH)

    # --- Learning-rate sweep by validation accuracy after 5 epochs ---
    best_lr, sweep, _ = choose_learning_rate(
        train_loader, val_loader, lrs=(1e-4, 1e-3, 1e-2), epochs=5, device=DEVICE, seed=SEED
    )
    print("LR sweep (val accuracy after 5 epochs):")
    for row in sweep:
        print(f"  lr={row['lr']}: val_acc={row['val_accuracy']:.4f}")
    print(f"Best learning rate: {best_lr}")

    # --- Train best LR for 10 epochs ---
    model, history = train_model(
        train_loader, val_loader, lr=best_lr, epochs=10, device=DEVICE, seed=SEED
    )
    print("\nPer-epoch history:")
    for row in history:
        print(f"  epoch {row['epoch']}: train_loss={row['train_loss']:.4f} val_acc={row['val_accuracy']:.4f}")
    final_val_acc = history[-1]["val_accuracy"]

    # --- Test accuracy, used once ---
    test_acc = _accuracy(model, test_loader, DEVICE)
    print(f"\nFinal validation accuracy: {final_val_acc:.4f}")
    print(f"Test accuracy (used once): {test_acc:.4f}")
    print(f"Total parameters: {count_params(model):,}  (expected {total_param_count():,})")

    torch.save(model.state_dict(), f"{OUT}/base_model.pt")

    results = {
        "part": "1b",
        "seed": SEED,
        "device": DEVICE,
        "lr_sweep": sweep,
        "best_learning_rate": best_lr,
        "final_validation_accuracy": final_val_acc,
        "test_accuracy": test_acc,
        "num_parameters": count_params(model),
        "history": history,
    }
    with open(f"{OUT}/stage1b_results.json", "w") as f:
        json.dump(results, f, indent=2)

    # --- Figures ---
    plt.figure()
    plt.plot([r["epoch"] for r in history], [r["val_accuracy"] for r in history], marker="o")
    plt.xlabel("epoch")
    plt.ylabel("validation accuracy")
    plt.title(f"TinyMLP val accuracy (lr={best_lr})")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{OUT}/stage1b_curves.png")
    plt.close()

    plt.figure()
    plt.hist(model.fc1.weight.detach().numpy().ravel(), bins=50)
    plt.xlabel("weight value")
    plt.ylabel("count")
    plt.title("First-layer (fc1) weight histogram")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{OUT}/stage1b_first_layer.png")
    plt.close()

    print(f"\nSaved {OUT}/base_model.pt, {OUT}/stage1b_results.json and figures.")


if __name__ == "__main__":
    main()
