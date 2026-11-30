#!/usr/bin/env python
"""Đánh giá checkpoint fine-tune B0 trên tập TEST.

Chỉ chạy sau khi đã train xong và CHỐT mô hình bằng kết quả VAL.
Không dùng kết quả TEST để chọn mode, epoch hay chỉnh siêu tham số.

python scripts/test_b0_finetune.py --data-root /content/data \
    --ckpt results/b0_finetune_partial3/best.pt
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
from sklearn.metrics import classification_report, precision_recall_fscore_support

from scripts.train_b0_scratch import evaluate, plot_confusion
from src.data.dataset import DriverDataset, load_config, load_split_csv
from src.models.deep_learning.efficientnet_b0_pretrained import build_b0_pretrained


def main():
    # KHỐI 2. NHẬN THAM SỐ VÀ KHỞI TẠO MÔI TRƯỜNG
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--ckpt", required=True, help="Đường dẫn tới best.pt")
    p.add_argument("--split-dir", default=str(ROOT / "reports" / "preprocessing"))
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=2)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_path = Path(args.ckpt)
    out_dir = ckpt_path.parent   # kết quả test lưu cạnh best.pt, mỗi mode một thư mục riêng

    # KHỐI 3. CHUẨN BỊ DỮ LIỆU TEST
    split_dir = Path(args.split_dir)
    config = load_config(split_dir / "preprocessing_config.json")
    test_rows = load_split_csv(split_dir / "test.csv")
    test_ds = DriverDataset(test_rows, args.data_root, config)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers)

    # KHỐI 4. NẠP CHECKPOINT
    ckpt = torch.load(ckpt_path, map_location=device)
    mode = ckpt.get("mode", "không rõ")   # bản train cũ không lưu mode nên dùng .get

    # Không tải lại ImageNet vì best.pt đã chứa đủ trọng số
    model = build_b0_pretrained(load_imagenet=False).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    print(f"device={device} | test={len(test_ds)}")
    print(f"Checkpoint: {ckpt_path}")
    print(f"Mode fine-tune: {mode} | epoch {ckpt['epoch']} | val acc {ckpt['val_acc']:.4f}")

    # KHỐI 5. ĐÁNH GIÁ TRÊN TEST
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()

    loss, acc, trues, preds = evaluate(model, test_loader, nn.CrossEntropyLoss(), device)

    if device.type == "cuda":
        torch.cuda.synchronize()
    test_time = (time.time() - t0) / 60

    labels = list(range(10))
    names = [f"c{i}" for i in labels]

    # Macro: lấy trung bình đều 10 lớp, không phụ thuộc lớp nào nhiều ảnh hơn
    prec, rec, f1, _ = precision_recall_fscore_support(
        trues, preds, labels=labels, average="macro", zero_division=0)
    # Theo từng lớp: để biết lớp nào yếu (ví dụ c1 điện thoại, c6 chai nước)
    p_cls, r_cls, f_cls, s_cls = precision_recall_fscore_support(
        trues, preds, labels=labels, average=None, zero_division=0)

    errors = [(test_rows[i]["filepath"], t, p_)
              for i, (t, p_) in enumerate(zip(trues, preds)) if t != p_]

    # KHỐI 6. IN KẾT QUẢ (một lần duy nhất)
    print("\n========== KẾT QUẢ TEST ==========")
    print(f"Test Loss     : {loss:.4f}")
    print(f"Test Accuracy : {acc:.4f} ({acc * 100:.2f}%)")
    print(f"Precision     : {prec:.4f} (macro)")
    print(f"Recall        : {rec:.4f} (macro)")
    print(f"F1-score      : {f1:.4f} (macro)")
    print(f"Dự đoán đúng  : {len(test_ds) - len(errors)}/{len(test_ds)} ảnh")
    print(f"Dự đoán sai   : {len(errors)}/{len(test_ds)} ảnh")
    print(f"Thời gian test: {test_time:.2f} phút")

    print("\n========== CLASSIFICATION REPORT ==========")
    print(classification_report(trues, preds, labels=labels, target_names=names,
                                zero_division=0, digits=4))

    # Chênh lệch val và test. Nếu val cao hơn test nhiều thì nghi rò rỉ dữ liệu
    # (ảnh gần giống nhau nằm ở cả train và val), vì chưa có driver ID.
    print(f"Val Accuracy  : {ckpt['val_acc']:.4f}")
    print(f"Test Accuracy : {acc:.4f}")
    print(f"Chênh lệch    : {acc - ckpt['val_acc']:+.4f}")

    # KHỐI 7. LƯU FILE
    plot_confusion(trues, preds, out_dir / "confusion_matrix_test.png",
                   f"Ma trận nhầm lẫn (TEST, mode {mode}, epoch {ckpt['epoch']})")

    with (out_dir / "test_errors.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filepath", "true", "pred"])
        w.writerows(errors)

    result = {
        "mode": mode,
        "ckpt_epoch": ckpt["epoch"],
        "val_acc_at_ckpt": ckpt["val_acc"],
        "test_images": len(test_ds),
        "test_loss": loss,
        "test_acc": acc,
        "test_precision_macro": prec,
        "test_recall_macro": rec,
        "test_f1_macro": f1,
        "wrong": len(errors),
        "per_class": {
            n: {"precision": float(p_cls[i]), "recall": float(r_cls[i]),
                "f1": float(f_cls[i]), "support": int(s_cls[i])}
            for i, n in enumerate(names)
        },
        "test_time_minutes": test_time,
    }
    with (out_dir / "test_results.json").open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print("\nĐã lưu kết quả tại:", out_dir)


if __name__ == "__main__":
    main()