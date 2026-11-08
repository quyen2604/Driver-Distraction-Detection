#!/usr/bin/env python
"""Train B0 nguyên thủy (random init), tối giản: không augment, không scheduler.

Mỗi epoch in 4 chỉ số trên val: accuracy, precision, recall, F1 (macro).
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
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader

# Gọi lại code đã có, không viết lại
from src.data.dataset import DriverDataset, load_config, load_split_csv
from src.models.deep_learning.efficientnet_b0_scratch import build_b0_scratch

NUM_CLASSES = 10
LABELS = list(range(NUM_CLASSES))
CLASS_NAMES = [f"c{i}" for i in LABELS]


def evaluate(model, loader, loss_fn, device):
    """Trả về (4 chỉ số + loss, nhãn thật, nhãn dự đoán)."""
    model.eval()
    preds, trues, loss_sum = [], [], 0.0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss_sum += loss_fn(logits, y).item() * len(y)
            preds += logits.argmax(1).cpu().tolist()
            trues += y.cpu().tolist()

    prec, rec, f1, _ = precision_recall_fscore_support(
        trues, preds, labels=LABELS, average="macro", zero_division=0)
    metrics = {
        "loss": loss_sum / len(trues),
        "acc": accuracy_score(trues, preds),
        "precision": prec, "recall": rec, "f1": f1,
    }
    return metrics, trues, preds


def plot_curves(history, path):
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    axes[0].plot(epochs, [h["train_loss"] for h in history], marker="o", label="train")
    axes[0].plot(epochs, [h["val_loss"] for h in history], marker="o", label="val")
    axes[0].set_title("Loss")

    axes[1].plot(epochs, [h["train_acc"] for h in history], marker="o", label="train")
    axes[1].plot(epochs, [h["val_acc"] for h in history], marker="o", label="val")
    axes[1].set_title("Accuracy")

    for key, name in [("val_precision", "precision"),
                      ("val_recall", "recall"), ("val_f1", "F1")]:
        axes[2].plot(epochs, [h[key] for h in history], marker="o", label=name)
    axes[2].set_title("Val: precision / recall / F1 (macro)")

    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
        ax.legend()
    plt.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion(trues, preds, path, title):
    cm = confusion_matrix(trues, preds, labels=LABELS)
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
    for ax, data, sub, fmt in [(axes[0], cm, "Số lượng ảnh", "d"),
                               (axes[1], cm_norm, "Tỉ lệ theo hàng (recall)", ".2f")]:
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
    p.add_argument("--batch-size", type=int, default=32)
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
    val_loader = DataLoader(val_ds, batch_size=args.batch_size * 2,
                            shuffle=False, num_workers=args.num_workers)

    model = build_b0_scratch().to(device)
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    print(f"device={device} | train={len(train_ds)} val={len(val_ds)}")

    history = []
    best = {"f1": -1.0, "epoch": 0, "trues": None, "preds": None}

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

        val, trues, preds = evaluate(model, val_loader, loss_fn, device)
        row = {
            "epoch": epoch,
            "train_loss": loss_sum / len(train_ds),
            "train_acc": correct / len(train_ds),
            "val_loss": val["loss"], "val_acc": val["acc"],
            "val_precision": val["precision"],
            "val_recall": val["recall"], "val_f1": val["f1"],
        }
        history.append(row)

        print(f"epoch {epoch:2d}/{args.epochs} | train loss {row['train_loss']:.4f} "
              f"acc {row['train_acc']:.4f} | val loss {row['val_loss']:.4f} "
              f"acc {val['acc']:.4f} P {val['precision']:.4f} "
              f"R {val['recall']:.4f} F1 {val['f1']:.4f}")

        if val["f1"] > best["f1"]:
            best.update(f1=val["f1"], epoch=epoch, trues=trues, preds=preds)

    # Lưu kết quả
    with (run_dir / "history.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)

    plot_curves(history, run_dir / "curves.png")
    cm = plot_confusion(
        best["trues"], best["preds"], run_dir / "confusion_matrix.png",
        f"Ma trận nhầm lẫn (val, epoch {best['epoch']} tốt nhất theo F1)")

    print(f"\nEpoch tốt nhất: {best['epoch']} (val macro-F1 {best['f1']:.4f})")
    print("Ma trận nhầm lẫn (hàng = thật, cột = dự đoán):")
    print(cm)
    print("\n" + classification_report(
        best["trues"], best["preds"], labels=LABELS,
        target_names=CLASS_NAMES, zero_division=0, digits=4))
    print("Đã lưu vào:", run_dir)


if __name__ == "__main__":
    main()