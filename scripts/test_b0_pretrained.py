
#!/usr/bin/env python
"""Đánh giá B0 pretrained trên tập TEST bằng checkpoint tốt nhất (best.pt).

Chỉ chạy sau khi đã train xong và chốt mô hình.
Không dùng kết quả TEST để chọn epoch hay chỉnh siêu tham số.

python scripts/test_b0_pretrained.py --data-root /content/data \
    --ckpt runs/b0_pretrained/best.pt
"""

# KHỐI 1. KHAI BÁO THƯ VIỆN VÀ ĐƯỜNG DẪN

import argparse
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from sklearn.metrics import (
    classification_report,
    precision_recall_fscore_support
)

# Gọi lại code đã có, không viết lại
from scripts.train_b0_scratch import evaluate, plot_confusion
from src.data.dataset import DriverDataset, load_config, load_split_csv

# Sử dụng mô hình B0 Pretrained
from src.models.deep_learning.efficientnet_b0_pretrained import build_b0_pretrained


def main():

    # KHỐI 2. NHẬN THAM SỐ DÒNG LỆNH VÀ KHỞI TẠO MÔI TRƯỜNG

    p = argparse.ArgumentParser()

    p.add_argument("--data-root", required=True)
    p.add_argument("--ckpt", required=True,
                   help="Đường dẫn tới best.pt")
    p.add_argument("--split-dir", default=str(ROOT / "reports" / "preprocessing"))
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=2)

    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_path = Path(args.ckpt)
    out_dir = ckpt_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)


    # KHỐI 3. CHUẨN BỊ DỮ LIỆU TEST (DATASET & DATALOADER)

    split_dir = Path(args.split_dir)

    config = load_config(split_dir / "preprocessing_config.json")

    test_rows = load_split_csv(split_dir / "test.csv")

    test_ds = DriverDataset(
        test_rows,
        args.data_root,
        config
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers
    )


    # KHỐI 4. KHỞI TẠO MÔ HÌNH VÀ NẠP CHECKPOINT TỐT NHẤT

    # Bắt đầu tính thời gian
    start_time = time.time()

    ckpt = torch.load(ckpt_path, map_location=device)

    # Không tải lại ImageNet vì best.pt đã chứa trọng số mô hình
    model = build_b0_pretrained(load_imagenet=False).to(device)

    model.load_state_dict(ckpt["model"])

    print(f"device={device} | test={len(test_ds)}")
    print(f"Checkpoint: epoch {ckpt['epoch']} | "
          f"val acc {ckpt['val_acc']:.4f}")


    # KHỐI 5. ĐÁNH GIÁ MÔ HÌNH TRÊN TẬP TEST

    model.eval()

    if device.type == "cuda":
        torch.cuda.synchronize()

    test_start = time.time()

    loss, acc, trues, preds = evaluate(
        model,
        test_loader,
        nn.CrossEntropyLoss(),
        device
    )

    if device.type == "cuda":
        torch.cuda.synchronize()

    test_time = (time.time() - test_start) / 60

    # Tính Precision, Recall, F1-score
    prec, rec, f1, _ = precision_recall_fscore_support(
        trues,
        preds,
        labels=list(range(10)),
        average="macro",
        zero_division=0
    )

    print("\n========== KẾT QUẢ ĐÁNH GIÁ TEST ==========")

    print(f"Test Loss     : {loss:.4f}")
    print(f"Test Accuracy : {acc:.4f} ({acc * 100:.2f}%)")
    print(f"Precision     : {prec:.4f}")
    print(f"Recall        : {rec:.4f}")
    print(f"F1-score      : {f1:.4f}")

    # Báo cáo chi tiết từng lớp
    print("\n========== CLASSIFICATION REPORT ==========")

    print(classification_report(
        trues,
        preds,
        labels=list(range(10)),
        target_names=[f"c{i}" for i in range(10)],
        zero_division=0,
        digits=4
    ))

    # So sánh Validation và Test
    print(f"\nVal Accuracy  : {ckpt['val_acc']:.4f}")
    print(f"Test Accuracy : {acc:.4f}")
    print(f"Chênh lệch    : {acc - ckpt['val_acc']:+.4f}")


    # KHỐI 6. XUẤT BÁO CÁO VÀ LƯU KẾT QUẢ

    # 6.1. Vẽ ma trận nhầm lẫn
    cm = plot_confusion(
        trues,
        preds,
        out_dir / "confusion_matrix_test.png",
        f"Ma trận nhầm lẫn (TEST, checkpoint epoch {ckpt['epoch']})"
    )

    print("\n========== CONFUSION MATRIX ==========")
    print("Hàng = nhãn thật | Cột = nhãn dự đoán")
    print(cm)


    # 6.2. Liệt kê các ảnh dự đoán sai
    errors = [
        (test_rows[i]["filepath"], t, p_)
        for i, (t, p_) in enumerate(zip(trues, preds))
        if t != p_
    ]

    with (out_dir / "test_errors.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:

        w = csv.writer(f)

        w.writerow(["filepath", "true", "pred"])

        w.writerows(errors)


    # 6.3. Lưu kết quả TEST vào JSON
    result = {
        "test_images": len(test_ds),
        "test_loss": loss,
        "test_acc": acc,
        "wrong": len(errors),
        "ckpt_epoch": ckpt["epoch"],
        "val_acc_at_ckpt": ckpt["val_acc"],
        "test_precision": prec,
        "test_recall": rec,
        "test_f1": f1,
        "test_time_minutes": test_time
    }

    with (out_dir / "test_results.json").open(
        "w", encoding="utf-8"
    ) as f:

        json.dump(
            result,
            f,
            indent=2,
            ensure_ascii=False
        )


    # 6.4. In kết quả thời gian
    total_time = (time.time() - start_time) / 60

    print("\n========== KẾT QUẢ CUỐI CÙNG ==========")

    print(f"Checkpoint Epoch : {ckpt['epoch']}")
    print(f"Best Val Acc     : {ckpt['val_acc']:.4f}")
    print(f"Test Accuracy    : {acc:.4f}")
    print(f"Test Loss        : {loss:.4f}")
    print(f"Precision        : {prec:.4f}")
    print(f"Recall           : {rec:.4f}")
    print(f"F1-score         : {f1:.4f}")

    print(f"\nĐoán sai: {len(errors)}/{len(test_ds)} ảnh")

    print("\n========== THỜI GIAN ==========")

    print(f"Thời gian đánh giá TEST: {test_time:.2f} phút")
    print(f"Tổng thời gian chương trình: {total_time:.2f} phút")

    print("\nĐã lưu kết quả tại:", out_dir)


if __name__ == "__main__":
    main()
