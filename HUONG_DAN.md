# Driver Distraction Detection — Source code

Phân loại 10 hành vi tài xế (c0–c9) trên bộ dữ liệu AUCD V2 (2 camera, 14.478 ảnh).
So sánh 2 nhóm phương pháp:

- **Học máy truyền thống:** Decision Tree, Random Forest trên vector đặc trưng 1.280 chiều
  trích từ EfficientNet-B0 (`IMAGENET1K_V1`, trọng số cố định — *frozen*, không huấn luyện lại).
- **Học sâu:** EfficientNet-B0, ResNet50, ViT-Tiny (fine-tune trực tiếp trên ảnh).


## Cấu trúc thư mục

```
notebooks/        Tiền xử lý + học máy truyền thống, chạy theo thứ tự 01 → 08 (Google Colab)
deep_learning/    Code huấn luyện 3 mô hình học sâu (EfficientNet-B0, ResNet50, ViT-Tiny)
src/              Module dùng chung (tiền xử lý ảnh, Dataset PyTorch)
scripts/          Script kiểm tra dataset trên máy cá nhân
data_splits/      Danh sách ảnh train/val/test và cấu hình tiền xử lý
results/          Kết quả: traditional_ml/ (DT, RF) và deep_learning/ (3 mô hình)
                  — config đã chọn, chỉ số test, ma trận nhầm lẫn (confusion matrix)
```

## Thứ tự chạy (pipeline)

| # | Notebook | Nội dung |
|---|---|---|
| 01 | `01_P1_image_inspection.ipynb` | Đọc thử ảnh, tạo metadata (kích thước, camera, nhãn) |
| 02 | `02_P2_count_images.ipynb` | Đếm số ảnh theo lớp/camera, đối chiếu với tài liệu |
| 03 | `03_P3_split_v30.ipynb` | Chia train gốc → train/validation (split V3.0); test gốc giữ nguyên |
| 04 | `04_S2_split_balance_leakage.ipynb` | Kiểm tra cân bằng lớp và rò rỉ dữ liệu (*leakage*) giữa train/val |
| 05 | `05_P4_P5_preprocessing.ipynb` | Tiền xử lý ảnh: resize giữ tỉ lệ, padding 224×224, chuẩn hoá ImageNet |
| 06 | `06_extract_features_efficientnet_b0.ipynb` | Trích vector 1.280 chiều (G1) bằng EfficientNet-B0 frozen, lưu `.npz` |
| 07 | `07_decision_tree.ipynb` | Decision Tree: chọn độ sâu theo Macro F1 trên validation, test 1 lần |
| 08 | `08_random_forest.ipynb` | Random Forest: chọn số cây theo validation, test 1 lần |

Notebook 06 dùng `src/preprocessing/image.py` và `src/data/driver_dataset.py`.

**Đặc trưng đã trích sẵn (`*_G1.npz`, ~70 MB):** > — gồm `train_v30_G1.npz`, `val_v30_G1.npz`, `test_G1.npz`,
mỗi file chứa `X` (N × 1280), `y` (nhãn 0–9), `filepath`. Có file này thì chạy notebook 07–08 không cần GPU.

### Học sâu (`deep_learning/`)

Cả 3 mô hình dùng cùng split V3.0 (`data_splits/`), 20 epoch, lr 1e-4, batch 32, seed 42, GPU T4.

| # | Thư mục | Nội dung |
|---|---|---|
| 09 | `EfficientNet_B0/` | Fine-tune EfficientNet-B0 (ImageNet), mở khoá 3 khối cuối (`--mode partial`) |
| 10 | `ResNet50/TrainResnet50_v30_s42_b32_e20.ipynb` | Huấn luyện ResNet50 trên Colab |
| 11 | `ViT_Tiny/ViT_Tiny_train.ipynb` | Huấn luyện ViT-Tiny trên Colab |

Chạy EfficientNet-B0 (từ thư mục `deep_learning/EfficientNet_B0/`):

```
python scripts/train_b0_finetune.py --data-root <thư mục dataset> --split-dir ../../data_splits --mode partial
python scripts/test_b0_finetune.py  --data-root <thư mục dataset> --split-dir ../../data_splits --ckpt results/<run>/best.pt
```

`train_b0_scratch.py` được giữ lại vì chứa hàm `evaluate`, `plot_confusion`, `plot_curves` mà script fine-tune import.

## Chia dữ liệu (`data_splits/`)

| Tập | Số ảnh | Nguồn |
|---|---|---|
| Train | 10.041 | `v30_train.csv` (từ train gốc) |
| Validation | 2.514 | `v30_val.csv` (khối ~20% cuối theo số file trong mỗi ô camera × lớp) |
| Test | 1.923 | `test.csv` (test gốc, không dùng để chọn tham số) |

## Cài đặt và chạy

1. Mở notebook trên Google Colab (GPU T4 cho notebook 05–06).
2. Upload dataset AUCD V2 và thư mục dự án lên Google Drive, sửa đường dẫn `BASE` / `project_dir`
   ở ô đầu mỗi notebook cho đúng Drive của bạn.
3. Cài thư viện: `pip install -r requirements.txt` (Colab đã có sẵn phần lớn).

## Kết quả trên tập test

| Phương pháp | Accuracy | Precision | Recall | Macro F1 |
|---|---|---|---|---|
| Decision Tree (depth 20) | 16,85 | 16,26 | 15,81 | 15,93 |
| Random Forest (400 cây) | 35,10 | 48,61 | 33,28 | 34,73 |
| ViT-Tiny | 47,06 | 55,28 | 48,00 | 44,55 |
| EfficientNet-B0 | 68,33 | 71,22 | 69,69 | 68,43 |
| **ResNet50** | **78,00** | **80,22** | **79,24** | **78,79** |

Precision/Recall/F1 tính theo `average="macro"` (trung bình đều 10 lớp).

`results/traditional_ml/` (trích từ output đã chạy của notebook 07, 08):

| File | Nội dung |
|---|---|
| `comparison_baseline_dt_rf.csv` | So sánh Baseline / DT / RF trên val và test |
| `*/results.json` | Chỉ số val + test, mốc lớp đa số, recall từng lớp trên test |
| `Decision_Tree/depth_search_val.csv` | Dò `max_depth` (5 → 34, None) trên val |
| `Decision_Tree/min_samples_leaf_search_val_3seeds.csv` | Dò `min_samples_leaf`, trung bình 3 seed |
| `Decision_Tree/confusion_matrix_test.csv` | Ma trận nhầm lẫn test (số ảnh) |
| `Random_Forest/n_estimators_search_val.csv` | Dò số cây 1 → 400 trên val |
| `Random_Forest/*_3seeds.csv` | Dò số cây và `min_samples_leaf`, 3 seed |
| `confusion_matrix_*.png` | Ma trận nhầm lẫn val và test (DT test: số đếm; RF test: tỉ lệ theo hàng) |
| `Random_Forest/n_estimators_curve.png` | train Accuracy và val Macro F1 theo số cây |
| `dt_config.json`, `rf_config.json` | Cấu hình cuối cùng đã khoá trước khi chạy test |
Cấu hình học sâu: 20 epoch, lr 1e-4, batch 32, weight decay 1e-4, seed 42, GPU T4.

## Giới hạn

- Dataset không có `driver_id`, nên chưa loại trừ hoàn toàn việc cùng một người xuất hiện ở cả train và validation;
  điểm validation có thể lạc quan.
- Mỗi mô hình chỉ chạy với seed 42.
