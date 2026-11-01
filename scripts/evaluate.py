"""Bước 3: Chấm điểm best.pth trên tập Test gốc. Chỉ chạy sau khi train xong, không dùng để chỉnh tham số."""  # mô tả file
import argparse  # đọc tham số dòng lệnh
import json      # lưu kết quả
import sys       # chỉnh đường dẫn tìm module
from pathlib import Path  # xử lý đường dẫn

import matplotlib  # vẽ biểu đồ
matplotlib.use("Agg")  # vẽ ra file, không mở cửa sổ
import matplotlib.pyplot as plt  # công cụ vẽ
import torch  # PyTorch
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix, f1_score)  # các metric
from torch.utils.data import DataLoader  # chia batch
from torchvision import datasets, transforms  # đọc ảnh, biến đổi

ROOT = Path(__file__).resolve().parents[1]  # thư mục gốc repo
sys.path.append(str(ROOT))  # để import được "src..."
from src.models.deep_learning.efficientnet_b0 import build_model  # noqa: E402  # hàm tạo mô hình

p = argparse.ArgumentParser()  # bộ đọc tham số
p.add_argument("--test_dir", required=True)    # thư mục test đã resize
p.add_argument("--checkpoint", required=True)  # đường dẫn best.pth
a = p.parse_args()  # đọc tham số

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # GPU nếu có
ckpt = torch.load(a.checkpoint, map_location=device)  # nạp checkpoint đã lưu lúc train
tf = transforms.Compose([transforms.ToTensor(),
                         transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])  # giống validation: không augment, cùng chuẩn hóa
ds = datasets.ImageFolder(a.test_dir, transform=tf)  # đọc ảnh test, tên thư mục con = nhãn
assert ds.classes == ckpt["classes"], "Thứ tự lớp ở test khác lúc train!"  # sai thứ tự lớp thì dừng ngay
loader = DataLoader(ds, batch_size=64, num_workers=2)  # batch 64 (chỉ đánh giá nên dùng batch lớn được)

model = build_model(len(ds.classes), pretrained=False).to(device)  # tạo mô hình trống, không cần tải pretrained
model.load_state_dict(ckpt["model"])  # nạp trọng số đã train
model.eval()  # chế độ đánh giá (tắt dropout)

y_true, y_pred = [], []  # nhãn thật và nhãn dự đoán
with torch.no_grad():  # tắt đạo hàm cho nhanh
    for x, y in loader:  # lặp từng batch
        y_pred += model(x.to(device)).argmax(1).cpu().tolist()  # lớp có điểm cao nhất
        y_true += y.tolist()  # nhãn thật

acc = accuracy_score(y_true, y_pred)  # tỉ lệ đoán đúng
f1 = f1_score(y_true, y_pred, average="macro")  # F1 trung bình, mỗi lớp nặng như nhau
print(f"Test accuracy: {acc:.4f} | Macro F1: {f1:.4f}")  # in 2 chỉ số chính
print(classification_report(y_true, y_pred, target_names=ds.classes, digits=4))  # precision/recall/F1 từng lớp

out = Path(a.checkpoint).parent  # lưu kết quả cạnh best.pth
with open(out / "test_metrics.json", "w") as f:  # ghi chỉ số ra file
    json.dump({"accuracy": acc, "macro_f1": f1}, f, indent=2)
fig, ax = plt.subplots(figsize=(8, 8))  # khung hình vuông
ConfusionMatrixDisplay(confusion_matrix(y_true, y_pred), display_labels=ds.classes).plot(
    ax=ax, cmap="Blues", colorbar=False)  # hàng = nhãn thật, cột = nhãn đoán
plt.tight_layout()  # căn lề
plt.savefig(out / "confusion_matrix.png", dpi=150)  # lưu ảnh