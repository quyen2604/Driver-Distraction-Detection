"""Bước 4b: DT / RF / SVM trên đặc trưng B0, có và không có PCA. UMAP để vẽ hình."""  # mô tả file
import argparse  # đọc tham số dòng lệnh
import json      # lưu kết quả
import time      # đo thời gian chạy từng thuật toán
from pathlib import Path  # xử lý đường dẫn

import matplotlib  # vẽ biểu đồ
matplotlib.use("Agg")  # vẽ ra file, không mở cửa sổ
import matplotlib.pyplot as plt  # công cụ vẽ
import numpy as np  # mảng số
import umap  # UMAP (pip install umap-learn)
from sklearn.decomposition import PCA  # giảm chiều tuyến tính
from sklearn.ensemble import RandomForestClassifier  # rừng ngẫu nhiên
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score  # các metric
from sklearn.preprocessing import StandardScaler  # chuẩn hóa mean 0, std 1
from sklearn.svm import SVC  # máy vector hỗ trợ
from sklearn.tree import DecisionTreeClassifier  # cây quyết định

p = argparse.ArgumentParser()  # bộ đọc tham số
p.add_argument("--features", required=True)    # file .npz từ bước trích đặc trưng
p.add_argument("--output_dir", required=True)  # nơi lưu kết quả
p.add_argument("--seed", type=int, default=42)  # cố định ngẫu nhiên
a = p.parse_args()  # đọc tham số
out = Path(a.output_dir)
out.mkdir(parents=True, exist_ok=True)  # tạo thư mục kết quả

d = np.load(a.features, allow_pickle=True)  # nạp đặc trưng
Xtr, ytr, Xte, yte = d["Xtr"], d["ytr"], d["Xte"], d["yte"]  # tách các mảng
classes = [str(c) for c in d["classes"]]  # tên lớp C0..C9

# Chuẩn hóa: SVM và PCA nhạy với thang đo. FIT chỉ trên train, test chỉ transform (tránh rò rỉ dữ liệu)
scaler = StandardScaler().fit(Xtr)  # học mean/std từ train
Xtr_s, Xte_s = scaler.transform(Xtr), scaler.transform(Xte)  # áp dụng cho cả hai tập

# PCA giữ 95% phương sai; cũng chỉ fit trên train
pca = PCA(n_components=0.95, random_state=a.seed).fit(Xtr_s)  # 0.95: mức phổ biến
Xtr_p, Xte_p = pca.transform(Xtr_s), pca.transform(Xte_s)  # giảm chiều cho cả hai tập
print(f"PCA: {Xtr_s.shape[1]} chiều -> {Xtr_p.shape[1]} chiều")  # cho biết giảm được bao nhiêu

feature_sets = {"no_PCA": (Xtr_s, Xte_s), "PCA": (Xtr_p, Xte_p)}  # 2 bộ đặc trưng để so sánh tác dụng của PCA
models = {  # 3 thuật toán
    "DecisionTree": lambda: DecisionTreeClassifier(max_depth=20, random_state=a.seed),  # giới hạn độ sâu để cây không học vẹt
    "RandomForest": lambda: RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=a.seed),  # 300 cây bỏ phiếu
    "SVM": lambda: SVC(kernel="rbf", C=10, gamma="scale"),  # RBF hợp dữ liệu phi tuyến
}

results = {}  # nơi lưu kết quả
for fs_name, (Xa, Xb) in feature_sets.items():  # lặp: không PCA, có PCA
    for m_name, make in models.items():  # lặp: DT, RF, SVM
        t0 = time.time()  # bắt đầu bấm giờ
        clf = make().fit(Xa, ytr)  # học trên tập Training
        pred = clf.predict(Xb)  # dự đoán trên Testing gốc
        acc = accuracy_score(yte, pred)  # độ chính xác
        f1 = f1_score(yte, pred, average="macro")  # Macro F1
        key = f"{m_name}_{fs_name}"  # tên thí nghiệm, vd SVM_PCA
        results[key] = {"accuracy": acc, "macro_f1": f1, "seconds": round(time.time() - t0, 1)}  # ghi kết quả
        print(f"{key:24s} acc {acc:.4f} | macro F1 {f1:.4f} | {time.time() - t0:.0f}s")  # in ra màn hình
        fig, ax = plt.subplots(figsize=(8, 8))  # khung confusion matrix
        ConfusionMatrixDisplay(confusion_matrix(yte, pred), display_labels=classes).plot(
            ax=ax, cmap="Blues", colorbar=False)  # hàng = nhãn thật, cột = nhãn đoán
        plt.tight_layout()
        plt.savefig(out / f"cm_{key}.png", dpi=150)  # lưu ảnh
        plt.close()  # đóng để đỡ tốn RAM

with open(out / "classical_results.json", "w") as f:  # lưu toàn bộ kết quả
    json.dump(results, f, indent=2)

# UMAP: chỉ để NHÌN, không dùng phân loại. Vẽ trên tập Test đã qua PCA
emb = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, random_state=a.seed).fit_transform(Xte_p)  # 15 và 0.1 là mặc định phổ biến
plt.figure(figsize=(9, 8))
for i, c in enumerate(classes):  # vẽ từng lớp một màu
    m = yte == i  # chọn điểm thuộc lớp i
    plt.scatter(emb[m, 0], emb[m, 1], s=6, label=c)  # mỗi chấm là một ảnh
plt.legend(markerscale=3, title="Lớp")  # chú thích màu
plt.title("UMAP của đặc trưng EfficientNet-B0 (tập Test)")  # tiêu đề
plt.tight_layout()
plt.savefig(out / "umap_test.png", dpi=150)  # lưu ảnh
print("Xong. Kết quả ở:", out)