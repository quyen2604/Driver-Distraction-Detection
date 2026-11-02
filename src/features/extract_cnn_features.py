"""Bước 4a: Dùng EfficientNet-B0 làm bộ trích đặc trưng, mỗi ảnh thành một vector 1280 chiều."""  # mô tả file
import argparse   # đọc tham số dòng lệnh
import sys        # chỉnh đường dẫn tìm module
from pathlib import Path  # xử lý đường dẫn

import numpy as np   # lưu mảng số
import torch         # PyTorch
import torch.nn as nn  # dùng nn.Identity để bỏ lớp cuối
from torch.utils.data import DataLoader  # chia batch
from torchvision import datasets, transforms  # đọc ảnh, biến đổi ảnh
from tqdm import tqdm  # thanh tiến trình

ROOT = Path(__file__).resolve().parents[2]  # thư mục gốc repo (features -> src -> gốc)
sys.path.append(str(ROOT))  # để import được "src..."
from src.models.deep_learning.efficientnet_b0 import build_model  # noqa: E402  # hàm tạo B0

# Chuẩn hóa y hệt lúc train; lệch là đặc trưng bị sai
TF = transforms.Compose([transforms.ToTensor(),
                         transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


def extract(model, folder, device):  # hàm: trích đặc trưng cho cả một thư mục ảnh
    ds = datasets.ImageFolder(folder, transform=TF)  # đọc ảnh, tên thư mục con = nhãn
    loader = DataLoader(ds, batch_size=64, num_workers=2)  # chỉ suy luận nên dùng batch lớn; KHÔNG shuffle để thứ tự khớp nhãn
    X, y = [], []  # danh sách đặc trưng và nhãn
    with torch.no_grad():  # tắt đạo hàm cho nhanh, nhẹ
        for imgs, labels in tqdm(loader, desc=Path(folder).name):  # lặp từng batch
            X.append(model(imgs.to(device)).cpu().numpy())  # ra (batch, 1280), chuyển về numpy
            y.append(labels.numpy())  # lưu nhãn
    return np.concatenate(X), np.concatenate(y), ds.classes  # ghép các batch thành một mảng lớn


if __name__ == "__main__":  # chỉ chạy khi gõ lệnh trực tiếp
    p = argparse.ArgumentParser()  # bộ đọc tham số
    p.add_argument("--train_dir", required=True)  # thư mục train đã resize
    p.add_argument("--test_dir", required=True)   # thư mục test đã resize
    p.add_argument("--checkpoint", default=None)  # best.pth; bỏ trống = B0 pretrained ImageNet gốc
    p.add_argument("--output", required=True)    # file .npz đầu ra
    a = p.parse_args()  # đọc tham số

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # GPU nếu có
    if a.checkpoint:  # có checkpoint: dùng B0 đã fine-tune
        ckpt = torch.load(a.checkpoint, map_location=device)  # nạp checkpoint
        model = build_model(len(ckpt["classes"]), pretrained=False)  # tạo khung mô hình
        model.load_state_dict(ckpt["model"])  # nạp trọng số đã train
    else:  # không có: dùng B0 pretrained gốc
        model = build_model(10, pretrained=True)
    model.classifier = nn.Identity()  # BỎ lớp phân loại cuối: đầu ra là vector 1280 chiều
    model = model.to(device).eval()  # lên GPU, tắt dropout

    Xtr, ytr, classes = extract(model, a.train_dir, device)  # đặc trưng tập train
    Xte, yte, _ = extract(model, a.test_dir, device)         # đặc trưng tập test
    np.savez_compressed(a.output, Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte, classes=np.array(classes))  # lưu tất cả vào một file
    print("Xong:", Xtr.shape, Xte.shape)  # phải ra (12555, 1280) và (1923, 1280)