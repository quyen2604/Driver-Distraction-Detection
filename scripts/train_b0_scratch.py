#!/usr/bin/env python
"""Train B0 nguyên thủy (random init), tối giản: không augment, không scheduler.

Mỗi epoch in loss và accuracy (train/val).
Cuối cùng lưu: history.csv, curves.png, confusion_matrix.png.

  python scripts/train_b0_scratch.py --data-root /content/data --epochs 15
"""
import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")  # vẽ ra file, không cần màn hình
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader

# Gọi lại code đã có, không viết lại
from src.data.dataset import DriverDataset, load_config, load_split_csv
from src.models.deep_learning.efficientnet_b0_scratch import build_b0_scratch

NUM_CLASSES = 10
LABELS = list(range(NUM_CLASSES))
CLASS_NAMES = [f"c{i}" for i in LABELS]

# danh gia validation va test
def evaluate(model, loader, loss_fn, device):
    """Trả về (loss, accuracy, nhãn thật, nhãn dự đoán)."""
    model.eval()
    preds, trues, loss_sum = [], [], 0.0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss_sum += loss_fn(logits, y).item() * len(y)
            preds += logits.argmax(1).cpu().tolist()
            trues += y.cpu().tolist()
    acc = sum(a == b for a, b in zip(preds, trues)) / len(trues)
    return loss_sum / len(trues), acc, trues, preds

#ve bieu do loss va accuracy
def plot_curves(history, path):
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, [h["train_loss"] for h in history], marker="o", label="train")
    axes[0].plot(epochs, [h["val_loss"] for h in history], marker="o", label="val")
    axes[0].set_title("Loss")

    axes[1].plot(epochs, [h["train_acc"] for h in history], marker="o", label="train")
    axes[1].plot(epochs, [h["val_acc"] for h in history], marker="o", label="val")
    axes[1].set_title("Accuracy")

    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
        ax.legend()
    plt.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

#ve ma tran nham lan
def plot_confusion(trues, preds, path, title):
    cm = confusion_matrix(trues, preds, labels=LABELS)
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
    for ax, data, sub, fmt in [(axes[0], cm, "Số lượng ảnh", "d"),
                               (axes[1], cm_norm, "Tỉ lệ theo hàng", ".2f")]:
        im = ax.imshow(data, cmap="Blues")
        ax.set_title(f"{title}\n{sub}")
        ax.set_xlabel("Dự đoán")
        ax.set_ylabel("Thật")
        ax.set_xticks(LABELS, CLASS_NAMES)
        ax.set_yticks(LABELS, CLASS_NAMES)
        thresh = data.max() / 2
        for i in LABELS:
            for j in LABELS:
                ax.text(j, i, format(data[i, j], fmt), ha="center", va="center",
                        color="white" if data[i, j] > thresh else "black",
                        fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return cm


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--split-dir", default=str(ROOT / "reports" / "preprocessing"))
    p.add_argument("--out-dir", default=str(ROOT / "runs"),
                   help="Nên trỏ về Drive để không mất khi Colab ngắt")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=32)#8 16 
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=2)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_dir = Path(args.out_dir) / f"b0_scratch_seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    split_dir = Path(args.split_dir)
    config = load_config(split_dir / "preprocessing_config.json")
    train_ds = DriverDataset(load_split_csv(split_dir / "train.csv"), args.data_root, config)
    val_ds = DriverDataset(load_split_csv(split_dir / "val.csv"), args.data_root, config)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size,
                            shuffle=False, num_workers=args.num_workers)

    model = build_b0_scratch().to(device)
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    print(f"device={device} | train={len(train_ds)} val={len(val_ds)}")

    history = []
    best = {"acc": -1.0, "epoch": 0, "trues": None, "preds": None}

    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum, correct = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()

        val_loss, val_acc, trues, preds = evaluate(model, val_loader, loss_fn, device)
        row = {
            "epoch": epoch,
            "train_loss": loss_sum / len(train_ds),
            "train_acc": correct / len(train_ds),
            "val_loss": val_loss,
            "val_acc": val_acc,
        }
        history.append(row)

        print(f"epoch {epoch:2d}/{args.epochs} | "
              f"train loss {row['train_loss']:.4f} acc {row['train_acc']:.4f} | "
              f"val loss {val_loss:.4f} acc {val_acc:.4f}")

        if val_acc > best["acc"]:
            best.update(acc=val_acc, epoch=epoch, trues=trues, preds=preds)
            torch.save({"model": model.state_dict(), "epoch": epoch,
                        "val_acc": val_acc}, run_dir / "best.pt")

    # Lưu kết quả
    with (run_dir / "history.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)

    plot_curves(history, run_dir / "curves.png")
    cm = plot_confusion(
        best["trues"], best["preds"], run_dir / "confusion_matrix.png",
        f"Ma trận nhầm lẫn (val, epoch {best['epoch']} có accuracy cao nhất)")

    print(f"\nEpoch tốt nhất: {best['epoch']} (val acc {best['acc']:.4f})")
    print("Ma trận nhầm lẫn (hàng = thật, cột = dự đoán):")
    print(cm)
    print("Đã lưu vào:", run_dir)


if __name__ == "__main__":
    main()