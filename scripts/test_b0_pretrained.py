#!/usr/bin/env python
"""Đánh giá B0 pretrained trên tập TEST bằng checkpoint tốt nhất (best.pt).

Chỉ chạy sau khi đã train xong và chốt mô hình. Không dùng kết quả test
để chọn epoch hay chỉnh siêu tham số.

  python scripts/test_b0_pretrained.py --data-root /content/data \
      --ckpt runs/b0_pretrained_seed42/best.pt
"""
import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, precision_recall_fscore_support

# Gọi lại code đã có, không viết lại
from scripts.train_b0_scratch import evaluate, plot_confusion
from src.data.dataset import DriverDataset, load_config, load_split_csv
# KHÁC 1: import model pretrained
from src.models.deep_learning.efficientnet_b0_pretrained import build_b0_pretrained


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--ckpt", required=True, help="Đường dẫn tới best.pt")
    p.add_argument("--split-dir", default=str(ROOT / "reports" / "preprocessing"))
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=2)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = Path(args.ckpt)
    out_dir = ckpt_path.parent

    split_dir = Path(args.split_dir)
    config = load_config(split_dir / "preprocessing_config.json")
    test_rows = load_split_csv(split_dir / "test.csv")
    test_ds = DriverDataset(test_rows, args.data_root, config)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size,
                             shuffle=False, num_workers=args.num_workers)

    ckpt = torch.load(ckpt_path, map_location=device)
    # KHÁC 2: load_imagenet=False vì best.pt đã chứa đủ trọng số, khỏi tải lại ImageNet
    model = build_b0_pretrained(load_imagenet=False).to(device)
    model.load_state_dict(ckpt["model"])
    print(f"device={device} | test={len(test_ds)} | "
          f"checkpoint: epoch {ckpt['epoch']}, val acc {ckpt['val_acc']:.4f}")

    loss, acc, trues, preds = evaluate(model, test_loader, nn.CrossEntropyLoss(), device)
    prec, rec, f1, _ = precision_recall_fscore_support(
        trues, preds, labels=list(range(10)), average="macro", zero_division=0)
    print(f"\nTEST acc {acc:.4f} | precision {prec:.4f} | recall {rec:.4f} | F1 {f1:.4f}")
    print(classification_report(
        trues, preds, labels=list(range(10)),
        target_names=[f"c{i}" for i in range(10)], zero_division=0, digits=4))
    print(f"\nTEST loss {loss:.4f} | TEST acc {acc:.4f}")
    print(f"So với val acc {ckpt['val_acc']:.4f}: chênh {acc - ckpt['val_acc']:+.4f}")

    cm = plot_confusion(
        trues, preds, out_dir / "confusion_matrix_test.png",
        f"Ma trận nhầm lẫn (TEST, checkpoint epoch {ckpt['epoch']})")
    print("\nMa trận nhầm lẫn (hàng = thật, cột = dự đoán):")
    print(cm)

    # Liệt kê ảnh đoán sai để xem bằng mắt
    errors = [
        (test_rows[i]["filepath"], t, p_)
        for i, (t, p_) in enumerate(zip(trues, preds)) if t != p_
    ]
    with (out_dir / "test_errors.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filepath", "true", "pred"])
        w.writerows(errors)

    with (out_dir / "test_results.json").open("w", encoding="utf-8") as f:
        json.dump({
            "test_images": len(test_ds), "test_loss": loss, "test_acc": acc,
            "wrong": len(errors), "ckpt_epoch": ckpt["epoch"],
            "val_acc_at_ckpt": ckpt["val_acc"],
            "test_precision": prec, "test_recall": rec, "test_f1": f1,
        }, f, indent=2, ensure_ascii=False)

    print(f"\nĐoán sai: {len(errors)}/{len(test_ds)} ảnh")
    print("Đã lưu vào:", out_dir)


if __name__ == "__main__":
    main()