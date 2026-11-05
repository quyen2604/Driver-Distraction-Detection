"""Bước 2: Train EfficientNet-B0 trên tập Training đã resize."""  # mô tả file
import argparse   # đọc tham số dòng lệnh
import json       # lưu lịch sử train ra file .json
import random     # sinh số ngẫu nhiên của Python
import sys        # chỉnh đường dẫn tìm module
from pathlib import Path  # xử lý đường dẫn

import numpy as np   # tính toán số, cũng cần cố định seed
import torch         # PyTorch
import torch.nn as nn  # các lớp mạng và hàm loss
from torch.utils.data import DataLoader, Subset  # DataLoader: chia batch; Subset: lấy một phần dữ liệu
from torchvision import datasets, transforms     # datasets: đọc ảnh từ thư mục; transforms: biến đổi ảnh
from tqdm import tqdm  # thanh tiến trình

ROOT = Path(__file__).resolve().parents[1]  # thư mục gốc repo (cha của scripts)
sys.path.append(str(ROOT))  # để import được "src..."
from src.models.deep_learning.efficientnet_b0 import build_model  # noqa: E402  # hàm tạo mô hình

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]  # chuẩn hóa ImageNet; trọng số pretrained học với chuẩn hóa này nên bắt buộc dùng


def main():  # hàm chính chứa toàn bộ quy trình train
    p = argparse.ArgumentParser()  # bộ đọc tham số
    p.add_argument("--data_dir", required=True)  # thư mục train đã resize (chứa C0..C9)
    p.add_argument("--output_dir", default="results/efficientnet_b0")  # nơi lưu checkpoint và lịch sử
    p.add_argument("--epochs", type=int, default=15)      # pretrained hội tụ nhanh nên 15 là đủ
    p.add_argument("--batch_size", type=int, default=32)  # vừa GPU T4, không quá nhỏ gây nhiễu
    p.add_argument("--lr", type=float, default=1e-4)      # fine-tune cần lr nhỏ để không phá trọng số pretrained
    p.add_argument("--val_ratio", type=float, default=0.15)  # tỉ lệ tách làm validation
    p.add_argument("--seed", type=int, default=42)        # cố định ngẫu nhiên để chạy lại ra cùng kết quả
    p.add_argument("--dropout", type=float, default=0.3)  # tỉ lệ dropout của lớp cuối
    p.add_argument("--test_dir", default=None)  # tùy chọn: chỉ để THEO DÕI Test mỗi epoch, không dùng chọn mô hình
    a = p.parse_args()  # đọc tham số

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)  # cố định seed cho cả 3 thư viện
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # có GPU thì dùng GPU
    print("Device:", device)  # in ra để chắc chắn đang dùng GPU
    out = Path(a.output_dir); out.mkdir(parents=True, exist_ok=True)  # tạo thư mục lưu kết quả

    train_tf = transforms.Compose([  # biến đổi cho ảnh train (có augmentation)
        transforms.RandomRotation(10),            # xoay ngẫu nhiên tối đa 10 độ, mô phỏng camera lệch nhẹ
        transforms.ColorJitter(0.2, 0.2, 0.2),    # đổi ngẫu nhiên sáng, tương phản, bão hòa 20%
        transforms.ToTensor(),                    # đổi ảnh thành tensor số (0 đến 1)
        transforms.Normalize(MEAN, STD)])         # chuẩn hóa màu theo ImageNet
    # Không lật ngang: lật ảnh tay phải (C1, C2) thành tay trái (C3, C4) mà nhãn không đổi -> dạy sai
    val_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])  # validation không augment

    ds_train = datasets.ImageFolder(a.data_dir, transform=train_tf)  # đọc ảnh, tên thư mục con = nhãn, có augment
    ds_val = datasets.ImageFolder(a.data_dir, transform=val_tf)      # cùng thư mục nhưng không augment
    perm = torch.randperm(len(ds_train), generator=torch.Generator().manual_seed(a.seed)).tolist()  # xáo trộn thứ tự theo seed
    n_val = int(len(perm) * a.val_ratio)  # số ảnh validation = 15%
    
    """ Train :phần dữ liệu dùng để huấn luyện và cập nhật trọng số""" 
    train_loader = DataLoader(Subset(ds_train, perm[n_val:]), batch_size=a.batch_size,
                              shuffle=True, num_workers=2)  # 85% để train; shuffle mỗi epoch
     """ val :phần dữ liệu dùng để huấn luyện và cập nhật trọng số""" 
    val_loader = DataLoader(Subset(ds_val, perm[:n_val]), batch_size=a.batch_size, num_workers=2)  # 15% làm validation
    classes = ds_train.classes  # ["C0", ..., "C9"]
    print("Các lớp:", classes, "| train:", len(perm) - n_val, "| val:", n_val)  # in để kiểm tra
    test_loader = None  # mặc định không đo Test
    if a.test_dir:  # có truyền --test_dir mới đo
        ds_test = datasets.ImageFolder(a.test_dir, transform=val_tf)  # Test không augment, cùng chuẩn hóa với val
        assert ds_test.classes == classes, "Thứ tự lớp ở test khác train!"  # kiểm tra khớp lớp
        test_loader = DataLoader(ds_test, batch_size=a.batch_size, num_workers=2)  # không shuffle
    model = build_model(len(classes), dropout=a.dropout).to(device)    criterion = nn.CrossEntropyLoss()  # hàm loss chuẩn cho phân loại nhiều lớp
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)  # bộ cập nhật trọng số
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=a.epochs)  # giảm dần lr theo đường cong cos

    def run(loader, train):  # chạy 1 epoch; train=True thì học, False thì chỉ đo
        model.train(train)  # bật/tắt chế độ train (dropout)
        loss_sum = correct = n = 0  # tổng loss, số đoán đúng, tổng số ảnh
        with torch.set_grad_enabled(train):  # chỉ tính đạo hàm khi train
            for x, y in tqdm(loader, leave=False):  # lặp từng batch
                x, y = x.to(device), y.to(device)  # chuyển lên GPU
                """tính loss, lan truyền ngược và cập nhật trọng số"""
                  # mô hình dự đoán
                loss = criterion(logits, y)  # sai số so với nhãn đúng
                if train:  # chỉ khi train mới cập nhật
                    optimizer.zero_grad(); loss.backward(); optimizer.step()  # xóa đạo hàm cũ, tính mới, cập nhật trọng số
                loss_sum += loss.item() * len(y)  # cộng dồn loss
                correct += (logits.argmax(1) == y).sum().item()  # đếm đoán đúng
                n += len(y)  # cộng dồn số ảnh
        return loss_sum / n, correct / n  # loss trung bình, độ chính xác

    best, history = 0.0, []  # val acc tốt nhất; lịch sử
"""Giúp EfficientNet-B0 học đặc trưng và cập nhật trọng số. Kiểm tra chất lượng mô hình sau mỗi Epoch."""
    for ep in range(1, a.epochs + 1):  # lặp từng epoch
        tl, ta = run(train_loader, True)   # học 1 epoch
        vl, va = run(val_loader, False)    # đo validation
        te_l, te_a = run(test_loader, False) if test_loader else (None, None)  # chỉ ĐO, so sanh moi vong
        scheduler.step()  # giảm learning rate theo lịch
        msg = f"Epoch {ep:02d}/{a.epochs} | train loss {tl:.4f} acc {ta:.4f} | val loss {vl:.4f} acc {va:.4f}"
        if test_loader:
            msg += f" | TEST loss {te_l:.4f} acc {te_a:.4f}"
        print(msg)
        history.append(dict(epoch=ep, train_loss=tl, train_acc=ta, val_loss=vl, val_acc=va,
                            test_loss=te_l, test_acc=te_a))
        if va > best:  # epoch này val tốt nhất từ trước đến giờ
            best = va  # ghi nhận kỷ lục
            torch.save({"model": model.state_dict(), "classes": classes}, out / "best.pth")  # lưu trọng số + tên lớp
            print("  -> lưu best.pth")  # báo đã lưu
        with open(out / "history.json", "w") as f:  # ghi lịch sử sau mỗi epoch (mất kết nối vẫn còn)
            json.dump(history, f, indent=2)
    print("Val acc tốt nhất:", best)  # kết quả cuối


if __name__ == "__main__":  # chỉ chạy khi gõ "python scripts/train.py"
    main()  # gọi hàm chính
