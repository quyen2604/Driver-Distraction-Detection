
#!/usr/bin/env python
"""Train B0 pretrained ImageNet: nạp trọng số ImageNet, train toàn bộ mạng.

Cùng dữ liệu, tiền xử lý, batch size, optimizer, seed với bản scratch;
chỉ khác trọng số khởi đầu (ImageNet) và learning rate nhỏ hơn.

Mỗi epoch in loss, accuracy và thời gian (train/val).
Cuối cùng lưu: best.pt, history.csv, curves.png, confusion_matrix.png.

python scripts/train_b0_pretrained.py --data-root /content/data --epochs 10
"""

# KHỐI 1. KHAI BÁO THƯ VIỆN VÀ ĐƯỜNG DẪN
import argparse
import csv
import sys
import time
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

    # KHỐI 2. NHẬN THAM SỐ DÒNG LỆNH VÀ KHỞI TẠO MÔI TRƯỜNG
    p = argparse.ArgumentParser()

    p.add_argument("--data-root", required=True)
    p.add_argument("--split-dir", default=str(ROOT / "reports" / "preprocessing"))
    p.add_argument("--out-dir", default=str(ROOT / "runs"),
                   help="Nên trỏ về Drive để không mất khi Colab ngắt")
    p.add_argument("--run-name", default="pretrained", help="Tên thư mục kết quả")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4,
                   help="Nhỏ hơn scratch để không phá trọng số ImageNet")
    p.add_argument("--seed", type=int, default=43)
    p.add_argument("--num-workers", type=int, default=2)

    args = p.parse_args()

    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_dir = Path(args.out_dir) / f"b0_{args.run_name}"
    run_dir.mkdir(parents=True, exist_ok=True)


    # KHỐI 3. CHUẨN BỊ DỮ LIỆU (DATASET & DATALOADER)

    split_dir = Path(args.split_dir)

    config = load_config(split_dir / "preprocessing_config.json")

    train_ds = DriverDataset(
        load_split_csv(split_dir / "train.csv"),
        args.data_root,
        config
    )

    val_ds = DriverDataset(
        load_split_csv(split_dir / "val.csv"),
        args.data_root,
        config
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers
    )


    # KHỐI 4. KHỞI TẠO MÔ HÌNH, LOSS VÀ OPTIMIZER

    model = build_b0_pretrained().to(device)

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    loss_fn = nn.CrossEntropyLoss()

    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=1e-4
    )

    print(f"device={device} | train={len(train_ds)} val={len(val_ds)}")
    print(f"params: tổng {total:,} | được train {trainable:,}")


    # KHỐI 5. HUẤN LUYỆN VÀ ĐÁNH GIÁ QUA TỪNG EPOCH

    history = []

    best = {
        "acc": -1.0,
        "epoch": 0,
        "trues": None,
        "preds": None
    }

    # Bắt đầu tính tổng thời gian
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):

        # Bắt đầu tính thời gian riêng Epoch
        if device.type == "cuda":
            torch.cuda.synchronize()

        epoch_start = time.time()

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


        # VALIDATION

        val_loss, val_acc, trues, preds = evaluate(
            model, val_loader, loss_fn, device
        )

        # Kết thúc tính thời gian Epoch
        if device.type == "cuda":
            torch.cuda.synchronize()

        epoch_time = time.time() - epoch_start

        # Tổng thời gian tích lũy đến Epoch hiện tại
        elapsed = (time.time() - start_time) / 60

        row = {
            "epoch": epoch,
            "train_loss": loss_sum / len(train_ds),
            "train_acc": correct / len(train_ds),
            "val_loss": val_loss,
            "val_acc": val_acc,
            "epoch_time": epoch_time / 60,
            "total_time": elapsed
        }

        history.append(row)

        print(
            f"Epoch [{epoch}/{args.epochs}] | "
            f"Train Loss: {row['train_loss']:.4f} | "
            f"Train Acc: {row['train_acc']:.2%} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.2%} | "
            f"Epoch Time: {epoch_time / 60:.2f} min | "
            f"Total Time: {elapsed:.2f} min"
        )


        # LƯU MÔ HÌNH TỐT NHẤT (BEST MODEL)

        if val_acc > best["acc"]:

            best.update(
                acc=val_acc,
                epoch=epoch,
                trues=trues,
                preds=preds
            )

            torch.save({
                "model": model.state_dict(),
                "epoch": epoch,
                "val_acc": val_acc
            }, run_dir / "best.pt")


    # KHỐI 6. XUẤT BÁO CÁO VÀ TRỰC QUAN HÓA KẾT QUẢ

    # Lưu history.csv
    with (run_dir / "history.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=history[0].keys()
        )

        writer.writeheader()
        writer.writerows(history)


    # Vẽ biểu đồ Loss và Accuracy
    plot_curves(history, run_dir / "curves.png")


    # Vẽ ma trận nhầm lẫn tại Epoch tốt nhất
    plot_confusion(
        best["trues"],
        best["preds"],
        run_dir / "confusion_matrix.png",
        f"Ma trận nhầm lẫn (val, epoch {best['epoch']} có accuracy cao nhất)"
    )


    # IN KẾT QUẢ CUỐI CÙNG

    total_time = (time.time() - start_time) / 60

    print(f"\nEpoch tốt nhất: {best['epoch']} "
          f"(val acc {best['acc']:.4f})")

    print("\n========== KẾT QUẢ THỜI GIAN ==========")

    print(f"Tổng thời gian: {total_time:.2f} phút")

    print(f"Tổng thời gian: {total_time / 60:.2f} giờ")

    print(f"Thời gian trung bình mỗi Epoch: "
          f"{total_time / args.epochs:.2f} phút")

    print(f"\nĐã lưu kết quả tại: {run_dir}")


if __name__ == "__main__":
    main()
