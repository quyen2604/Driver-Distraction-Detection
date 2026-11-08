#!/usr/bin/env python
"""Train B0 nguyên thủy (random init), tối giản: không augment, không scheduler.

  python scripts/train_b0_scratch.py --data-root /content/data --epochs 10
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

# Gọi lại code đã có, không viết lại
from src.data.dataset import DriverDataset, load_config, load_split_csv
from src.models.deep_learning.efficientnet_b0_scratch import build_b0_scratch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--split-dir", default=str(ROOT / "reports" / "preprocessing"))
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=2)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * len(y)

        model.eval()
        preds, trues = [], []
        with torch.no_grad():
            for x, y in val_loader:
                preds += model(x.to(device)).argmax(1).cpu().tolist()
                trues += y.tolist()

        acc = sum(a == b for a, b in zip(preds, trues)) / len(trues)
        f1 = f1_score(trues, preds, average="macro")
        print(f"epoch {epoch:2d}/{args.epochs} | train loss {loss_sum / len(train_ds):.4f} "
              f"| val acc {acc:.4f} | val macro-F1 {f1:.4f}")


if __name__ == "__main__":
    main()