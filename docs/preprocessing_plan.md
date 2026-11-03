# Kế hoạch preprocessing — Driver Distraction Detection

## 1. Mục tiêu và phạm vi

Xây dựng metadata, split và pipeline preprocessing dùng chung cho EfficientNet-B0, ResNet-50, ViT-Tiny, Decision Tree, Random Forest và XGBoost. Đánh giá bằng Accuracy, Precision, Recall, Macro-F1 và confusion matrix; ghi rõ cách lấy trung bình của Precision/Recall.

Đây là kế hoạch triển khai T1–T8, không phải báo cáo các task đã hoàn thành. Notebook Phase 3 hiện có là nguồn tham khảo; phải đối chiếu với yêu cầu mới về driver ID, đường dẫn tương đối và pipeline model trước khi tái sử dụng.

**Nguyên tắc:** dataset gốc và đầu ra Phase 1–2 chỉ được đọc. Không xóa, di chuyển, đổi tên hoặc ghi đè ảnh. Việc bỏ bản dư khỏi training chỉ thực hiện thông qua metadata.

## 2. Đầu vào và trạng thái đã biết

Dataset AUCD V2 có khoảng 14.478 ảnh, 2 camera, 10 lớp; mô tả dự án cho biết có 44 tài xế. Cấu trúc: `Dataset/{Camera 1|Camera 2}/{train|test}/{c0..c9}/*`.

| File | Vai trò | Yêu cầu |
|---|---|---|
| `phase2_image_details.csv` | Đường dẫn, nhãn, kích thước, MD5, pHash | Bắt buộc; thiếu thì dừng |
| `phase2_quality_report.json` | Đối chiếu số ảnh và kiểm tra chất lượng | Tùy chọn theo yêu cầu mới; ghi rõ nếu thiếu |
| `phase2_near_duplicates.csv` | Kết quả near-duplicate | Tùy chọn; kiểm tra schema và phạm vi so sánh |
| `phase1_image_counts.csv` | Đối chiếu số lượng | Tùy chọn; ghi rõ nếu thiếu |

CSV chi tiết phải có `filepath`, `filename`, `camera`, `split`, `class`, `width`, `height`, `mode`, `md5`, `phash`. Không suy đoán giá trị thiếu hoặc tự bỏ dòng lỗi để vượt qua validation.

Theo kết quả đã cung cấp: 0 ảnh hỏng; 2 dòng ảnh trùng MD5; 0 nhóm trùng MD5 giữa train/test. Near-duplicate chưa được xác nhận. Giá trị `near_dup_pairs = 0` trong output cũ không chứng minh không có leakage vì cell tính toán/hiển thị Phase 2 có lỗi.

Đầu vào mặc định ở `/content/reports/`. Thư mục này có thể mất khi runtime Colab bị thu hồi; output lưu trong notebook không thay thế CSV/JSON. Cho phép cấu hình nguồn Drive tại `/content/drive/MyDrive/DataMining/Project_middle/reports/`, log chính xác nguồn được chọn, không âm thầm dùng bản khác. Không chạy lại Phase 1–2 trong pipeline này.

## 3. Cấu trúc code dự kiến

```text
src/preprocessing/
├── __init__.py
├── config.py          # Dataclass cấu hình và validation
├── metadata.py        # Input, pHash, union-find, cờ chất lượng
├── splits.py          # Driver/group-aware split và kiểm chứng
├── transforms.py      # Resize, augmentation, normalization
├── datasets.py        # Dataset, sampler và DataLoader
└── features.py        # Pretrained embedding, cache, scaler/PCA
tests/
├── test_metadata.py
├── test_splits.py
├── test_transforms.py
├── test_datasets.py
└── test_features.py
notebooks/
└── preprocessing_pipeline.ipynb
```

Notebook gọi các module tuần tự, không sao chép thuật toán thành nhiều phiên bản. Hàm public có type hint và docstring; dùng logging, xử lý I/O rõ ràng, comment tiếng Việt, tên biến/hàm tiếng Anh. Không viết nhiều lệnh dồn trên một dòng.

## 4. T1 — Config tập trung

Dùng dataclass trong `config.py` làm nguồn cấu hình duy nhất và xuất cấu hình hiệu lực thành `config.yaml`.

| Nhóm | Cấu hình dự kiến |
|---|---|
| Đường dẫn | Dataset root, nguồn Phase 2, output local, backup Drive, cache |
| Tái lập | `seed=42`, chế độ deterministic, seed worker/generator |
| Nhãn | `c0..c9`, tên lớp và `label_id=0..9` |
| Split | `val_ratio=0.20`, số ứng viên, dung sai phân bố và chính sách leakage gốc |
| Near-duplicate | Ngưỡng pHash mặc định 5, kích thước hash, block size, chế độ tính lại |
| Ảnh | `img_size=224`, resize giữ tỷ lệ + padding, cấu hình backbone |
| Augmentation | Crop scale tối thiểu 0.8, rotation tối đa 10 độ, jitter nhẹ, flip mặc định tắt |
| Imbalance | `class_weights`, `weighted_sampler` hoặc `none`; mặc định chỉ class weights |
| DataLoader | Batch size, `num_workers`, `pin_memory`, seed |
| Đặc trưng | Embedding từ backbone pretrained đóng băng, cache, scaler/PCA tùy chọn |

Mean/std lấy từ `pretrained_cfg` của từng model, không dùng một bộ ImageNet mean/std hard-code cho cả ba backbone.

## 5. T2 — Near-duplicate và chất lượng dữ liệu

1. Kiểm tra CSV near-duplicate nếu có: schema, đường dẫn tham chiếu, distance và phạm vi so sánh. Không mặc định file rỗng là kết quả kiểm tra đầy đủ.
2. Nếu chưa có kết quả đáng tin cậy, tính lại pHash từ ảnh theo cấu hình; ghi kết quả vào artifacts mới, không ghi đè Phase 2.
3. So sánh train/test theo từng camera bằng numpy XOR + popcount trên mảng byte/bit, chia block giới hạn RAM. Không tạo ma trận toàn dataset hoặc dùng vòng lặp Python lồng nhau theo từng cặp ảnh.
4. Báo số cặp theo camera và cặp nhãn train/test, phân biệt cùng lớp/khác lớp; cả hai đều có thể là leakage.
5. Gom MD5 thành `dup_group_id`, pHash thành `near_dup_group_id` bằng union-find. Để bảo vệ train/val, tìm cả quan hệ trong train bằng chỉ mục hash chia khối rồi xác nhận Hamming distance; chỉ so sánh chéo train/test là chưa đủ.
6. Hợp nhất các liên kết MD5 và pHash thành `split_group_id`, giữ cả liên kết bắc cầu. Không cắt nhóm để đạt tỷ lệ split.
7. In đường dẫn, nhãn, split của nhóm trùng MD5. Nếu nhóm chỉ thuộc train gốc và cùng nhãn, giữ một bản theo thứ tự đường dẫn ổn định, đánh dấu bản còn lại `drop_in_train=True`. Nếu nhãn mâu thuẫn, gắn cờ và rà soát thay vì tự chọn nhãn.

`leakage_risk=True` cho nhóm hợp nhất chồng train/test gốc. Metadata vẫn giữ mọi dòng; Dataset và pipeline feature bỏ các dòng `drop_in_train=True` khỏi train thực dùng. Class weights và thống kê training tính trên tập thực dùng này.

## 6. T3 — Metadata master

Xuất `metadata.csv`, một dòng cho mỗi ảnh hợp lệ của Phase 2.

| Cột | Quy ước |
|---|---|
| `image_id` | SHA-256 của đường dẫn tương đối chuẩn hóa; duy nhất, ổn định |
| `filepath`, `filename` | Đường dẫn tương đối với dataset root và tên file |
| `camera`, `split_original` | Camera và split gốc |
| `class`, `class_name`, `label_id` | Mapping tập trung, label 0–9 |
| `width`, `height`, `mode` | Thông tin ảnh đã kiểm chứng |
| `md5`, `phash` | Hash hợp lệ, có nguồn và thuật toán rõ ràng |
| `dup_group_id`, `near_dup_group_id` | ID nhóm ổn định; singleton cũng có ID |
| `split_group_id` | Nhóm hợp nhất bảo vệ split |
| `leakage_risk`, `drop_in_train` | Cờ rủi ro và loại bản dư khỏi train |
| `driver_id` | Chỉ điền khi nhận diện đáng tin cậy; cho phép null |
| `split_v2` | `train`, `val` hoặc `test` |

`validate_metadata(df)` kiểm tra đủ cột, không null bắt buộc, đúng 10 lớp, ID duy nhất, mapping nhãn, kích thước dương, hash đúng định dạng, mọi file tồn tại trong dataset root và số dòng khớp CSV Phase 2. `driver_id` là ngoại lệ null có chủ đích, phải thống kê riêng.

## 7. T4 — Driver ID và split

### Khảo sát driver ID

Phân tích filename bằng regex có cấu hình, in ví dụ match/unmatched, tỷ lệ nhận diện và số driver so với 44 trong mô tả. Không dùng số thứ tự ảnh/camera làm driver ID. Số lượng khớp 44 không tự chứng minh regex đúng.

Nếu chỉ nhận diện một phần, báo mức độ bao phủ và rà soát quy tắc trước khi lựa chọn driver-aware split; không thay missing ID bằng cùng một giá trị giả hoặc tuyên bố toàn bộ split độc lập theo tài xế.

### Chia train/val

- Khi driver ID đáng tin cậy: hợp nhất ảnh cùng driver và các liên kết duplicate thành nhóm split, rồi dùng `StratifiedGroupKFold`; không để duplicate nối qua nhiều driver bị cắt giữa hai fold.
- Khi không có driver ID: dùng nhóm hợp nhất MD5/pHash với `StratifiedGroupKFold`; cảnh báo validation có thể lạc quan do cùng tài xế ở train/val.
- Giữ nguyên test gốc. Chọn fold gần tỷ lệ val và phân bố lớp mục tiêu theo seed cố định; cân nhắc camera như mục tiêu bổ sung.
- K-fold chỉ có các tỷ lệ rời rạc: báo tỷ lệ thực tế và dung sai, không hứa đạt chính xác mọi `val_ratio`.
- Kiểm tra nhóm trên toàn metadata, kể cả dòng không dùng để train; thống kê training dùng tập train thực dùng.
- Xuất phân bố lớp × split × camera, imbalance ratio, số dòng bỏ qua và danh sách chồng lấn nhóm/driver.

### Ngoại lệ với test gốc

Quy ước trước đây là giữ nguyên test và gắn cờ duplicate train/test đã có. Nếu còn overlap, báo ngoại lệ và không đánh dấu tiêu chí “không nhóm nào ở nhiều split trên toàn dataset” là đạt.

Yêu cầu mới bổ sung độc lập driver với test. Nếu driver đã có ở cả train/test gốc, không thể đồng thời giữ nguyên mọi ảnh ở tập gốc, dùng đầy đủ train và bảo đảm driver độc lập với test. Cần xác nhận chính sách: dừng để xử lý dữ liệu hoặc chấp nhận ngoại lệ có báo cáo. Không tự chuyển ảnh test hoặc loại toàn bộ driver khỏi train.

## 8. T5 — Pipeline Deep Learning

- `DriverDistractionDataset(metadata_df, split, transform)` trả `(tensor, label_id, image_id)`. Resolve đường dẫn từ dataset root, dùng PIL context manager, ép RGB; lỗi kèm ID và đường dẫn.
- `build_transforms(model_name, train: bool)` lấy mean/std và interpolation từ `timm.pretrained_cfg`. Lưu tên model, pretrained variant và cấu hình thực tế cho từng backbone.
- Val/test: resize giữ tỷ lệ + padding tới 224×224, ToTensor float32, Normalize. Phương án dự kiến giữ toàn cảnh tay/điện thoại/hành khách; kiểm chứng bằng phân bố kích thước từ Phase 2 và hình minh họa trước khi chốt.
- Train: RandomResizedCrop scale tối thiểu 0.8, rotation không quá 10 độ, ColorJitter brightness/contrast nhẹ. Kiểm tra bằng mắt để tránh crop mất dấu hiệu hành vi.
- Horizontal flip mặc định tắt. Nếu bật, đổi đồng thời ảnh và nhãn: `c1 ↔ c3`, `c2 ↔ c4`; các lớp khác giữ nhãn. Test xác suất 0/1 và đổi hai lần trả nhãn gốc; vẫn cần đánh giá tính hợp lý theo camera.
- Class weights chỉ tính trên train thực dùng. WeightedRandomSampler là lựa chọn thay thế, mặc định không dùng đồng thời cả hai; val/test không cân bằng lại bằng sampler.
- DataLoader có `num_workers`, `pin_memory`, `worker_init_fn`, generator seed; seed Python/numpy/torch ở main process và worker. Val/test không shuffle.

## 9. T6 — Pipeline Classical ML

Theo lựa chọn cập nhật của dự án, không dùng HOG hoặc histogram HSV. Dùng embedding từ backbone pretrained đóng băng làm đầu vào cho Decision Tree, Random Forest và XGBoost. Bỏ classification head, đặt eval/inference mode và không augmentation ngẫu nhiên. Mặc định dùng EfficientNet-B0; có thể cấu hình ResNet-50 hoặc ViT-Tiny. Không flatten trực tiếp ảnh RGB 224×224.

Chỉ dùng weights pretrained độc lập với AUCD cho bước này. Nếu dùng backbone đã fine-tune, phải chứng minh nó chỉ được học từ train của cùng split; không dùng checkpoint đã học val/test để trích embedding đánh giá. So sánh các bộ embedding và hyperparameter bằng validation, không chọn dựa trên test.

- Dùng chung metadata, split, mapping nhãn và quy tắc bỏ bản dư với Deep Learning.
- Lưu `.npy` kèm danh sách `image_id` đúng thứ tự; kiểm tra ID khi nạp cache, không chỉ số dòng.
- Cache key gồm ID/nội dung nguồn, cấu hình feature, phiên bản extractor và pretrained variant; thay ảnh hoặc cấu hình phải làm cache cũ mất hiệu lực.
- Có tqdm, xử lý lỗi ảnh rõ ràng; không âm thầm bỏ mẫu làm lệch feature/label.
- Chỉ fit scaler/PCA trên train thực dùng; val/test chỉ transform. Đây là tùy chọn, không bắt mọi mô hình cây phải dùng PCA.
- Lưu scaler/PCA, số chiều, cấu hình và ID tập đã fit để kiểm chứng chống leakage thống kê.

## 10. T7 — Unit test và smoke test

| Phạm vi | Kiểm chứng |
|---|---|
| Input/metadata | Thiếu file/cột, null, hash sai, đường dẫn ngoài root, file mất, ID trùng |
| Near-duplicate | XOR/popcount khớp vét cạn tập nhỏ; biên ngưỡng; hash bằng nhau; nhóm bắc cầu; MD5 nối nhóm pHash |
| Bản dư | Chọn bản giữ lại ổn định, không xóa dòng/ảnh, báo nhãn mâu thuẫn |
| Split | Không nhóm/driver chồng train/val; test giữ nguyên; không leakage mới; báo đúng ngoại lệ gốc |
| Tái lập | Đổi thứ tự input vẫn cùng ID/nhóm/split; hai lần chạy có `splits.json` cùng SHA-256 |
| Transform | Val/test deterministic; RGB, float32, shape đúng; normalization riêng từng backbone |
| Flip | Đổi c1/c3 và c2/c4 đúng; lớp khác giữ nguyên; đổi hai lần trả nhãn gốc |
| DataLoader | Batch `(B,3,224,224)`, nhãn 0–9, seed worker/generator, bỏ bản dư đúng |
| Feature | Căn hàng ID, cache invalidation, không fit scaler/PCA trên val/test |
| Dataset gốc | Danh sách/số file trước sau giống nhau; bổ sung size/mtime để phát hiện thay đổi |

Smoke test lấy một batch từ mỗi split cho cả ba backbone, in shape, dtype, min/max, mean/std sau normalize. Lưu lưới ảnh trước/sau augment, de-normalize trước hiển thị và kiểm tra bằng mắt. Không yêu cầu batch normalize phải có mean=0 và std=1 tuyệt đối.

Unit test dùng fixture nhỏ, không phụ thuộc AUCD thật. Kiểm chứng trên dataset thật và pretrained backbone chỉ được đánh dấu đạt sau khi chạy thực tế; ghi rõ nếu thiếu dữ liệu hoặc không tải được weights.

## 11. T8 — Artifacts và sao lưu

| Artifact | Nội dung |
|---|---|
| `config.yaml` | Cấu hình hiệu lực và seed |
| `metadata.csv` | Metadata, cờ chất lượng và split |
| `splits.json` | ID theo split, thứ tự ổn định |
| `class_mapping.json` | Class code, tên lớp, label ID |
| `class_weights.json` | Công thức, số mẫu train thực dùng, weight theo nhãn |
| `preprocessing_stats.json` | Phân bố kích thước, số mẫu, mean/std theo backbone, kiểm chứng và phiên bản |
| `preprocessing_report.md` | Quyết định, lý do, driver/leakage, kết quả test và hạn chế |
| Bổ sung | Near-duplicate pairs, feature `.npy` + ID, scaler/PCA, lưới ảnh smoke test |

Lưu vào output local riêng rồi sao lưu sang `MyDrive/DataMining/Project_middle/reports/` theo config. Ghi file tạm rồi thay thế, so checksum bản sao; lỗi Drive phải báo rõ bản local nào đã lưu. Không ghi vào dataset root hoặc ghi đè Phase 1–2.

Lưu phiên bản Python và các thư viện trực tiếp dùng: numpy, pandas, Pillow, scipy, scikit-learn, scikit-image, torch, torchvision, timm, tqdm, PyYAML nếu có. Chỉ cài thư viện cần thiết. Tách timestamp khỏi nội dung split để giữ hash tái lập.

## 12. Thứ tự triển khai và nghiệm thu

1. Xác nhận chính sách driver/leakage gốc và nguồn file Phase 2 còn tồn tại.
2. T1: config, validation cấu hình và test.
3. T2–T3: input, near-duplicate, metadata và test nhóm/hash.
4. T4: khảo sát driver, split, kiểm chứng và chạy lại so hash.
5. T5: Dataset/transforms/DataLoader, imbalance và test ba backbone.
6. T6: feature/cache/scaler/PCA, test căn hàng và fit train-only.
7. T7–T8: smoke test, kiểm tra ảnh gốc, báo cáo, artifacts và backup Drive.
8. Báo kết quả sau từng task; bắt đầu baseline khi kiểm chứng bắt buộc đạt hoặc ngoại lệ đã được ghi rõ và chấp thuận.

- [ ] Số dòng metadata khớp ảnh hợp lệ Phase 2; mọi sai lệch có lý do.
- [ ] Không MD5/pHash group chồng train/val; xử lý overlap test theo chính sách xác nhận.
- [ ] Nếu driver ID đáng tin cậy, không driver chồng train/val; báo riêng overlap test gốc.
- [ ] Không tuyên bố độc lập toàn dataset nếu vẫn còn group/driver chồng test.
- [ ] Hai lần chạy tạo `splits.json` cùng SHA-256.
- [ ] Ba backbone nhận batch đúng shape/dtype và normalization riêng.
- [ ] Unit test, smoke test và kiểm tra ảnh gốc đạt trên môi trường ghi nhận.
- [ ] Artifacts đầy đủ cấu hình, phiên bản, quyết định và checksum backup.

## 13. Điểm cần xác nhận và rủi ro

- **Driver ID:** chưa có quy ước filename được xác nhận; cần khảo sát hoặc thông tin nguồn dataset.
- **Test gốc:** cần xác nhận việc mở rộng ngoại lệ duplicate sang driver overlap; không tự thay test hoặc loại driver khỏi train.
- **Nguồn Phase 2:** runtime cũ đã mất file/biến theo kiểm tra trước đó; cần xác nhận CSV đã khôi phục và có bản sao Drive.
- **Nhóm lớn:** driver/component lớn có thể làm thiếu lớp hoặc lệch tỷ lệ ở fold; báo lỗi và phân tích nhóm thay vì phá ràng buộc.
- **Colab free:** giới hạn RAM cho block XOR, cache và batch; tải weights cần mạng và thời gian.
- **Đánh giá:** thiếu driver ID hoặc còn test overlap có thể làm kết quả lạc quan; nêu rõ trong báo cáo baseline.

**Next step:** xác nhận điểm còn mở, triển khai T1–T8, sau đó huấn luyện baseline trên cùng metadata và split cho mọi mô hình.
