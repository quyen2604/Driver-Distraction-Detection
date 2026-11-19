#!/usr/bin/env python
"""Train B0 pretrained ImageNet: nạp trọng số ImageNet, train toàn bộ mạng.

Cùng dữ liệu, tiền xử lý, batch size, optimizer, seed với bản scratch;
chỉ khác trọng số khởi đầu (ImageNet) và learning rate nhỏ hơn.

Mỗi epoch in loss và accuracy (train/val).
Cuối cùng lưu: best.pt, history.csv, curves.png, confusion_matrix.png.

  python scripts/train_b0_pretrained.py --data-root /content/data --epochs 10
"""
# KHỐI 1.KHAI BÁO THƯ VIỆN ĐƯỜNG DẪN
import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# Gọi lại code đã có, không viết lại
from scripts.train_b0_scratch import evaluate, plot_confusion, plot_curves
from src.data.dataset import DriverDataset, load_config, load_split_csv
from src.models.deep_learning.efficientnet_b0_pretrained import build_b0_pretrained

def main():
    #Khối 2: Nhận tham số dòng lệnh & Khởi tạo môi trường (CLI Arguments & Environment)
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--split-dir", default=str(ROOT / "reports" / "preprocessing"))
    p.add_argument("--out-dir", default=str(ROOT / "runs"),
                   help="Nên trỏ về Drive để không mất khi Colab ngắt")
    p.add_argument("--run-name", default="pretrained", help="Tên thư mục kết quả")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=32)#16 32  
    p.add_argument("--lr", type=float, default=1e-4,
                   help="Nhỏ hơn scratch để không phá trọng số ImageNet")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--num-workers", type=int, default=2)#0 1 2 4 8
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_dir = Path(args.out_dir) / f"b0_pretrained_seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    #Khối 3: Chuẩn bị dữ liệu (Dataset & DataLoader)
    split_dir = Path(args.split_dir)
    config = load_config(split_dir / "preprocessing_config.json")
    train_ds = DriverDataset(load_split_csv(split_dir / "train_v2.csv"), args.data_root, config)
    val_ds = DriverDataset(load_split_csv(split_dir / "val_v2.csv"), args.data_root, config)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size,
                            shuffle=False, num_workers=args.num_workers)
    #Khối 4: Khởi tạo Mô hình, Hàm mất mát & Bộ tối ưu (Model, Loss & Optimizer)
    model = build_b0_pretrained().to(device)
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=1e-4)
    print(f"device={device} | train={len(train_ds)} val={len(val_ds)}")
    print(f"params: tổng {total:,} | được train {trainable:,}")
    #Khối 5: Vòng lặp huấn luyện & Đánh giá qua từng Epoch (Training & Validation Loop)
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
    #Khối 6: Xuất báo cáo & Trực quan hóa kết quả (Logging & Visualization)
    # Lưu kết quả
    with (run_dir / "history.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)

    plot_curves(history, run_dir / "curves.png")
    plot_confusion(
        best["trues"], best["preds"], run_dir / "confusion_matrix.png",
        f"Ma trận nhầm lẫn (val, epoch {best['epoch']} có accuracy cao nhất)")

    print(f"\nEpoch tốt nhất: {best['epoch']} (val acc {best['acc']:.4f})")
    


if __name__ == "__main__":
    main()