#!/usr/bin/env python
"""Fine-tune EfficientNet-B0 (pretrained ImageNet) với 3 chế độ:

  head    : đóng băng toàn bộ phần thân, CHỈ train lớp phân loại cuối.
            Nhanh, ít overfit, nhưng khả năng thích nghi thấp nhất.
  partial : đóng băng phần đầu của thân, train N khối cuối + lớp phân loại.
            Cân bằng nhất, nên thử đầu tiên.
  full    : train toàn bộ mạng (giống bản trước).

Ý tưởng: các lớp đầu của CNN học đặc trưng chung (cạnh, góc, màu) dùng được cho
mọi bài toán, nên không cần sửa. Các lớp sau học đặc trưng riêng của ImageNet,
nên cần chỉnh lại cho ảnh tài xế.

  python scripts/train_b0_finetune.py --data-root /content/data --mode partial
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

from scripts.train_b0_scratch import evaluate, plot_confusion, plot_curves
from src.data.dataset import DriverDataset, load_config, load_split_csv
from src.models.deep_learning.efficientnet_b0_pretrained import build_b0_pretrained


# =====================================================================
# CÁC HÀM PHỤ CHO FINE-TUNE
# =====================================================================
def set_trainable(model, mode, unfreeze_blocks):
    """Quyết định phần nào của mạng được train, phần nào bị đóng băng.

    Giả định model có cấu trúc của torchvision EfficientNet:
      model.features   : thân mạng, gồm 9 khối (chỉ số 0..8)
      model.classifier : lớp phân loại cuối (Dropout + Linear)
    """
    if not (hasattr(model, "features") and hasattr(model, "classifier")):
        raise AttributeError(
            "Model không có .features / .classifier. "
            "Hãy sửa hàm set_trainable cho đúng tên các phần của mô hình bạn."
        )

    if mode == "full":
        for p in model.parameters():           # mở toàn bộ
            p.requires_grad = True
        return

    # head và partial: bước đầu đóng băng TẤT CẢ
    for p in model.parameters():
        p.requires_grad = False

    # rồi mở lớp phân loại (cả hai chế độ đều train lớp này)
    for p in model.classifier.parameters():
        p.requires_grad = True

    if mode == "partial":
        # mở thêm N khối cuối của thân, ví dụ N=3 mở features[6], [7], [8]
        for block in list(model.features)[-unfreeze_blocks:]:
            for p in block.parameters():
                p.requires_grad = True


def keep_frozen_bn_eval(model):
    """Giữ BatchNorm của phần bị đóng băng ở chế độ eval.

    Vì sao cần: model.train() bật chế độ train cho BatchNorm, khiến nó vẫn cập
    nhật thống kê (running mean/var) dù tham số đã bị khóa. Như vậy phần "đóng
    băng" thực chất vẫn bị thay đổi. Ép về eval để giữ đúng thống kê của ImageNet.
    """
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            if not any(p.requires_grad for p in m.parameters()):
                m.eval()


def build_optimizer(model, mode, lr_head, lr_backbone, weight_decay=1e-4):
    """Tạo AdamW với learning rate khác nhau cho từng phần (discriminative LR).

    Lớp cuối mới khởi tạo ngẫu nhiên nên cần lr lớn để học nhanh.
    Phần thân đã học sẵn nên cần lr nhỏ để không phá trọng số cũ.
    """
    head_params = [p for p in model.classifier.parameters() if p.requires_grad]
    head_ids = {id(p) for p in head_params}
    # phần thân được mở = các tham số requires_grad nhưng không thuộc lớp cuối
    backbone_params = [p for p in model.parameters()
                       if p.requires_grad and id(p) not in head_ids]

    groups = [{"params": head_params, "lr": lr_head}]
    if backbone_params:                        # chế độ head thì danh sách này rỗng
        groups.append({"params": backbone_params, "lr": lr_backbone})
    return torch.optim.AdamW(groups, weight_decay=weight_decay)


def main():
    # =================================================================
    # KHỐI 2. NHẬN THAM SỐ DÒNG LỆNH VÀ KHỞI TẠO MÔI TRƯỜNG
    # =================================================================
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--split-dir", default=str(ROOT / "reports" / "preprocessing"))
    p.add_argument("--out-dir", default=str(ROOT / "results"),
                   help="Nên trỏ về Drive để không mất khi Colab ngắt")
    p.add_argument("--mode", choices=["head", "partial", "full"], default="partial",#cho phép chọn chế độ fine-tune
                   help="head: chỉ train lớp cuối | partial: N khối cuối + lớp cuối | full: toàn bộ")
    p.add_argument("--unfreeze-blocks", type=int, default=3,
                   help="Chỉ dùng khi mode=partial: số khối cuối của thân được mở")
    p.add_argument("--run-name", default=None,
                   help="Mặc định tự đặt theo mode, ví dụ finetune_partial3")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr-head", type=float, default=1e-4,
                   help="lr cho lớp cuối (mới khởi tạo nên được phép lớn)")
    p.add_argument("--lr-backbone", type=float, default=1e-4,
                   help="lr cho phần thân được mở (nhỏ để không phá trọng số ImageNet)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=2)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Tự đặt tên thư mục theo chế độ để các lần chạy không ghi đè lên nhau
    if args.run_name is None:
        suffix = f"{args.mode}{args.unfreeze_blocks}" if args.mode == "partial" else args.mode
        args.run_name = f"finetune_{suffix}"
    run_dir = Path(args.out_dir) / f"b0_{args.run_name}"
    run_dir.mkdir(parents=True, exist_ok=True)

    # =================================================================
    # KHỐI 3. CHUẨN BỊ DỮ LIỆU (giữ nguyên split v2 như bản trước)
    # =================================================================
    split_dir = Path(args.split_dir)
    config = load_config(split_dir / "preprocessing_config.json")

    train_ds = DriverDataset(load_split_csv(split_dir / "v30_train.csv"), args.data_root, config)
    val_ds = DriverDataset(load_split_csv(split_dir / "v30_val.csv"), args.data_root, config)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers)

    # =================================================================
    # KHỐI 4. MÔ HÌNH, ĐÓNG BĂNG, LOSS, OPTIMIZER
    # =================================================================
    model = build_b0_pretrained().to(device)

    # Áp dụng chế độ fine-tune: quyết định tham số nào được cập nhật
    set_trainable(model, args.mode, args.unfreeze_blocks)

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total - trainable

    loss_fn = nn.CrossEntropyLoss()
    opt = build_optimizer(model, args.mode, args.lr_head, args.lr_backbone)

    print(f"device={device} | train={len(train_ds)} val={len(val_ds)}")
    print(f"mode={args.mode}" + (f" (mở {args.unfreeze_blocks} khối cuối)" if args.mode == "partial" else ""))
    print(f"params: tổng {total:,} | được train {trainable:,} ({trainable / total:.1%}) | đóng băng {frozen:,}")
    for i, g in enumerate(opt.param_groups):
        n = sum(p.numel() for p in g["params"])
        print(f"  nhóm {i}: {n:,} tham số | lr = {g['lr']}")

    # =================================================================
    # KHỐI 5. HUẤN LUYỆN VÀ ĐÁNH GIÁ QUA TỪNG EPOCH
    # =================================================================
    history = []
    best = {"acc": -1.0, "epoch": 0, "trues": None, "preds": None}

    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        if device.type == "cuda":
            torch.cuda.synchronize()
        epoch_start = time.time()

        model.train()
        keep_frozen_bn_eval(model)   # giữ BatchNorm của phần đóng băng không bị đổi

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
        val_loss, val_acc, trues, preds = evaluate(model, val_loader, loss_fn, device)

        if device.type == "cuda":
            torch.cuda.synchronize()
        epoch_time = time.time() - epoch_start
        elapsed = (time.time() - start_time) / 60

        row = {
            "epoch": epoch,
            "train_loss": loss_sum / len(train_ds),
            "train_acc": correct / len(train_ds),
            "val_loss": val_loss,
            "val_acc": val_acc,
            "epoch_time": epoch_time / 60,
            "total_time": elapsed,
        }
        history.append(row)

        print(
            f"Epoch [{epoch}/{args.epochs}] | "
            f"Train Loss: {row['train_loss']:.4f} | Train Acc: {row['train_acc']:.2%} | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2%} | "
            f"Epoch Time: {epoch_time / 60:.2f} min | Total Time: {elapsed:.2f} min"
        )

        # LƯU MÔ HÌNH TỐT NHẤT
        if val_acc > best["acc"]:
            best.update(acc=val_acc, epoch=epoch, trues=trues, preds=preds)
            torch.save({"model": model.state_dict(), "epoch": epoch,
                        "val_acc": val_acc, "mode": args.mode}, run_dir / "best.pt")

    # =================================================================
    # KHỐI 6. XUẤT BÁO CÁO VÀ TRỰC QUAN HÓA
    # =================================================================
    with (run_dir / "history.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)

    plot_curves(history, run_dir / "curves.png")
    plot_confusion(
        best["trues"], best["preds"], run_dir / "confusion_matrix.png",
        f"Ma trận nhầm lẫn (val, epoch {best['epoch']} có accuracy cao nhất)")

    total_time = (time.time() - start_time) / 60
    print(f"\nEpoch tốt nhất: {best['epoch']} (val acc {best['acc']:.4f})")
    print("\n========== KẾT QUẢ THỜI GIAN ==========")
    print(f"Tổng thời gian: {total_time:.2f} phút")
    print(f"\nĐã lưu kết quả tại: {run_dir}")


if __name__ == "__main__":
    main()
