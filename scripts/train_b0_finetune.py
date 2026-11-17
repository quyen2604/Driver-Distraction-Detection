#!/usr/bin/env python
"""Fine-tune B0 từ trọng số ImageNet, hai giai đoạn.

Giai đoạn 1 (--head-epochs epoch đầu): đóng băng backbone, chỉ train head.
Giai đoạn 2 (các epoch còn lại): mở toàn bộ mạng, backbone dùng lr nhỏ,
head dùng lr lớn hơn, lr giảm dần theo cosine.

Mỗi epoch in loss và accuracy của train, val VÀ test.
Test chỉ để THEO DÕI: best.pt vẫn chọn theo val accuracy.

Cuối cùng lưu: best.pt, history.csv, curves.png,
confusion_matrix.png (val), confusion_matrix_test.png (test).

  python scripts/train_b0_finetune.py --data-root /content/data --epochs 10
"""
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
from scripts.train_b0_pretrained import plot_curves_with_test
from scripts.train_b0_scratch import evaluate, plot_confusion
from src.data.dataset import DriverDataset, load_config, load_split_csv
from src.models.deep_learning.efficientnet_b0_finetune import (
    build_b0_finetune, set_backbone_trainable,
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--split-dir", default=str(ROOT / "reports" / "preprocessing"))
    p.add_argument("--out-dir", default=str(ROOT / "runs"),
                   help="Nên trỏ về Drive để không mất khi Colab ngắt")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--head-epochs", type=int, default=2,
                   help="Số epoch đầu chỉ train head (backbone đóng băng)")
    p.add_argument("--batch-size", type=int, default=16)#8
    p.add_argument("--lr-head", type=float, default=1e-3,
                   help="lr của head ở giai đoạn 1")
    p.add_argument("--lr", type=float, default=1e-4,
                   help="lr của head ở giai đoạn 2")
    p.add_argument("--lr-backbone", type=float, default=1e-5,
                   help="lr của backbone ở giai đoạn 2")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=2)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_dir = Path(args.out_dir) / f"b0_finetune_seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    split_dir = Path(args.split_dir)
    config = load_config(split_dir / "preprocessing_config.json")
    train_ds = DriverDataset(load_split_csv(split_dir / "train.csv"), args.data_root, config)
    val_ds = DriverDataset(load_split_csv(split_dir / "val.csv"), args.data_root, config)
    test_ds = DriverDataset(load_split_csv(split_dir / "test.csv"), args.data_root, config)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size,
                            shuffle=False, num_workers=args.num_workers)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size,
                             shuffle=False, num_workers=args.num_workers)

    model = build_b0_finetune().to(device)
    loss_fn = nn.CrossEntropyLoss()
    print(f"device={device} | train={len(train_ds)} val={len(val_ds)} "
          f"test={len(test_ds)} | batch_size={args.batch_size}")

    def make_stage1():
        set_backbone_trainable(model, False)
        opt = torch.optim.AdamW(model.classifier.parameters(),
                                lr=args.lr_head, weight_decay=1e-4)
        return opt, None

    def make_stage2():
        set_backbone_trainable(model, True)
        opt = torch.optim.AdamW([
            {"params": model.features.parameters(), "lr": args.lr_backbone},
            {"params": model.classifier.parameters(), "lr": args.lr},
        ], weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(1, args.epochs - args.head_epochs))
        return opt, sched

    history = []
    best = {"acc": -1.0, "epoch": 0}
    stage, opt, sched = 0, None, None

    for epoch in range(1, args.epochs + 1):
        want = 1 if epoch <= args.head_epochs else 2
        if want != stage:
            stage = want
            opt, sched = make_stage1() if stage == 1 else make_stage2()
            trainable = sum(q.numel() for q in model.parameters() if q.requires_grad)
            print(f"--- Giai đoạn {stage}: tham số được train = {trainable:,}")

        model.train()
        if stage == 1:
            model.features.eval()  # giữ BatchNorm của backbone đóng băng thật sự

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
        if sched is not None:
            sched.step()

        val_loss, val_acc, v_trues, v_preds = evaluate(model, val_loader, loss_fn, device)
        test_loss, test_acc, t_trues, t_preds = evaluate(model, test_loader, loss_fn, device)

        row = {
            "epoch": epoch,
            "train_loss": loss_sum / len(train_ds),
            "train_acc": correct / len(train_ds),
            "val_loss": val_loss, "val_acc": val_acc,
            "test_loss": test_loss, "test_acc": test_acc,
        }
        history.append(row)

        print(f"epoch {epoch:2d}/{args.epochs} (gđ{stage}) | "
              f"train loss {row['train_loss']:.4f} acc {row['train_acc']:.4f} | "
              f"val loss {val_loss:.4f} acc {val_acc:.4f} | "
              f"test loss {test_loss:.4f} acc {test_acc:.4f}")

        if val_acc > best["acc"]:
            best.update(acc=val_acc, epoch=epoch, test_acc=test_acc,
                        v_trues=v_trues, v_preds=v_preds,
                        t_trues=t_trues, t_preds=t_preds)
            torch.save({"model": model.state_dict(), "epoch": epoch,
                        "val_acc": val_acc}, run_dir / "best.pt")

    # Lưu kết quả
    with (run_dir / "history.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)

    plot_curves_with_test(history, run_dir / "curves.png")
    plot_confusion(best["v_trues"], best["v_preds"], run_dir / "confusion_matrix.png",
                   f"Ma trận nhầm lẫn (val, epoch {best['epoch']})")
    cm_test = plot_confusion(
        best["t_trues"], best["t_preds"], run_dir / "confusion_matrix_test.png",
        f"Ma trận nhầm lẫn (TEST, epoch {best['epoch']} chọn theo val)")

    print(f"\nEpoch tốt nhất theo val: {best['epoch']} "
          f"(val acc {best['acc']:.4f} | test acc {best['test_acc']:.4f})")
    print("Ma trận nhầm lẫn TEST (hàng = thật, cột = dự đoán):")
    print(cm_test)
    print("Đã lưu vào:", run_dir)


if __name__ == "__main__":
    main()