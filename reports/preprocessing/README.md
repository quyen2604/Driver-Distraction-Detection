# Preprocessing Report — Driver Distraction Detection

**Author:** Huỳnh Quyên · **Updated:** 2026-11-03 · **Environment:** Google Colab / Google Drive

## 1. Executive summary

Giai đoạn này xây dựng metadata, kiểm tra khả năng đọc ảnh, phát hiện file trùng byte, chia dữ liệu và thử nghiệm preprocessing cho bài toán phân loại hành vi tài xế trên AUCD V2.

**Deliverables:** metadata, split manifests và notebook có Dataset/DataLoader. Output Colab ghi nhận 12.555 mẫu train/validation đã qua kiểm tra đọc và transform, với 0 lỗi. Kết quả training và accuracy/F1 thuộc giai đoạn tiếp theo.

| Evidence | Result | Scope |
|---|---:|---|
| Image inventory | 14,478 files | Hai camera, original train/test, 10 classes |
| Readability | 14,478 readable; 0 errors | Giải mã toàn bộ ảnh bằng Pillow |
| Color mode | RGB | Toàn bộ ảnh được kiểm tra |
| Exact duplicates | 1 group, 2 files, 1 extra copy | SHA-256 trên nội dung byte |
| Final split | 10,045 / 2,510 / 1,923 | Train / validation / test |
| Shared hashes across splits | 0 | Exact-file duplicates |
| Transform check | Passed | Một ảnh và hàm xử lý tương ứng |
| Batch checks | Passed | 8 ảnh đầu của mỗi split |
| Repeatability check | Passed | Đọc một ảnh validation hai lần |
| Dataset audit | 12,555 passed; 0 errors | Toàn bộ train và validation, theo output Colab đã lưu |

Nguồn bằng chứng là code, output được lưu trong notebooks và các CSV/JSON liên kết bên dưới. Khi viết README này, đã đối chiếu lại số dòng, unique paths, SHA-256 overlap và danh sách test từ CSV local; không chạy lại ảnh gốc trên Drive hoặc toàn bộ notebook. Saved outputs document the earlier Colab run, not a new execution.

## 2. Workflow and notebook map

```text
Original images + folder labels
  → P1: inspect one image and a 20-image sample
  → P2: full inventory, decode checks, metadata and SHA-256
  → P3: grouped train/validation split; preserve original test
  → P4: resize, padding, scaling and normalization
  → P5: reusable transform and batch smoke tests
  → P6: handoff instructions and evidence summary
```

| Notebook | Purpose / công việc chính | Main outputs |
|---|---|---|
| [P1 — Image inspection](../../notebooks/P1_image_inspection.ipynb) | Hiểu quan hệ image, array, label và metadata; kiểm tra 1 ảnh rồi mở rộng 20 ảnh | Sample CSVs |
| [P2 — Count image files](../../notebooks/P2_Count%20image%20files.ipynb) | Kiểm kê 40 nhóm camera/split/class; decode ảnh; tính SHA-256 | Metadata, counts, quality summary, duplicate report |
| [P3 — Create a fair split](../../notebooks/P3_Create%20a%20fair%20split.ipynb) | Chia original train theo nhóm hash và phân bố lớp | Split CSVs và split report |
| [P4–P5 — Preprocessing](../../notebooks/P4_P5_Preprocessing.ipynb) | Kiểm chứng transform, kiểm tra ảnh bằng mắt, tạo Dataset/DataLoader và duyệt train/val | Transform config, batch report và output kiểm tra trong notebook |
| [P6 — Handoff](../../notebooks/P6_Handoff.ipynb) | Ghi thứ tự chạy, kết quả và giới hạn để bàn giao | Handoff report |

## 3. P1 — Image inspection and metadata

Ảnh đầu tiên là `Camera 1/train/c0/1000.jpg`: Pillow ghi nhận size `(1920,1080)` theo thứ tự width/height; NumPy array có shape `(1080,1920,3)` theo height/width/channels, kiểu `uint8`.

Sample gồm một file đầu tiên theo thứ tự tên từ mỗi cặp camera/class trong train: 2 cameras × 10 classes = 20 rows. Kiểm tra đủ cặp, unique paths, kích thước dương, mapping nhãn và CSV read-back đều đạt.

**Why this step matters:** xử lý đúng một mẫu trước giúp phát hiện nhầm width/height, label hoặc đường dẫn trước khi mở rộng. Sample được chọn theo tên, không phải random representative sample; không dùng để suy luận chất lượng toàn dataset.

### Metadata contract

| Field | Meaning / quy ước |
|---|---|
| `filepath` | Đường dẫn tương đối với dataset root; dùng làm khóa nhận diện ảnh trong artifacts hiện tại |
| `filename`, `camera` | Tên file gốc và camera nguồn |
| `split_original` | Membership gốc: `train` hoặc `test` |
| `class`, `label_id` | Mã `c0`…`c9` và integer `0`…`9`; lấy từ nhãn thư mục |
| `width`, `height`, `mode` | Kích thước và chế độ màu đọc từ ảnh |
| `driver_id` | Để trống vì chưa có mapping tài xế đáng tin cậy |
| `sha256` | Bổ sung ở P2 để nhóm file có cùng hash |
| `split` | Bổ sung ở P3: `train`, `val`, `test`; không thay `split_original` |

CSV đọc giá trị về dạng chuỗi; chuyển `label_id`, width và height thành số khi cần. Empty driver IDs mean unknown, not a shared driver identity. Folder-label correctness is an assumption; it has not been verified by visual review.

## 4. P2 — Dataset inventory and quality checks

| Camera | Original train | Original test | Total |
|---|---:|---:|---:|
| Camera 1 | 10,555 | 1,123 | 11,678 |
| Camera 2 | 2,000 | 800 | 2,800 |
| **Total** | **12,555** | **1,923** | **14,478** |

Notebook đếm các file `.jpg`, `.jpeg`, `.png` trực tiếp trong từng thư mục camera/split/class. Có đủ 40 nhóm, không có nhóm rỗng. `Image.load()` giải mã toàn bộ dữ liệu pixel: 14,478 ảnh đọc được, 0 lỗi; mode đều RGB. Readability establishes successful decoding, not semantic label accuracy.

### Exact-duplicate detection

SHA-256 được tính bằng cách đọc từng chunk 1 MiB, không giữ toàn bộ file ảnh trong RAM. Nhóm có cùng hash được ghi vào [exact_duplicates.json](exact_duplicates.json). Phương pháp có sẵn trong thư viện chuẩn, dễ tái tạo và phù hợp kiểm tra bản sao file nguyên vẹn.

```text
Camera 1/train/c4/1079.jpg
Camera 1/train/c4/1080.jpg
```

Kết quả: 0 hash errors, 1 duplicate group, 2 files, 1 extra copy. Không xóa ảnh hoặc bỏ dòng; cả hai vẫn có trong manifests. P3 giữ chúng cùng phía train/val. Re-encoded images or visually similar frames can have different hashes; near-duplicate detection has not been performed.

**Report chronology:** [quality_summary.json](quality_summary.json) được tạo sau readability check nhưng trước hashing, nên còn `duplicate_check: "not performed"`. Kết quả duplicate sau đó nằm trong `exact_duplicates.json`; hai file là snapshots của các bước khác nhau.

## 5. P3 — Split strategy and results

Original test được giữ nguyên. Chỉ original train được chia bằng `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`, lấy fold đầu làm validation. Đây là một holdout split; không có quá trình training 5-fold cross-validation.

**Design rationale:** stratification cố giữ tỷ lệ từng class gần nhau; grouping theo SHA-256 giữ file trùng byte ở cùng phía. Random splitting thông thường không bảo vệ nhóm duplicate. Tỷ lệ lớp và số ảnh không được bảo đảm chính xác tuyệt đối.

| Class | Train | Validation | Test |
|---|---:|---:|---:|
| c0 | 2,090 | 550 | 346 |
| c1 | 1,213 | 292 | 213 |
| c2 | 850 | 212 | 194 |
| c3 | 751 | 193 | 180 |
| c4 | 922 | 228 | 170 |
| c5 | 773 | 180 | 170 |
| c6 | 742 | 191 | 143 |
| c7 | 725 | 166 | 143 |
| c8 | 734 | 164 | 146 |
| c9 | 1,245 | 334 | 218 |
| **Total** | **10,045** | **2,510** | **1,923** |

Validation chiếm **19.99% original train**. Checks xác nhận coverage original train, test paths giữ nguyên, đủ 10 classes trong từng split, không shared hashes giữa ba tập và không nhóm hash mâu thuẫn nhãn trong đầu vào.

**Interpretation boundary:** no SHA-256 overlap does not establish general leakage-free evaluation. Toàn bộ `driver_id` đang trống; cùng tài xế hoặc các frame gần giống có thể xuất hiện ở nhiều split. Camera distribution is not an explicit stratification constraint in the current implementation.

## 6. P4 — Image transformation

```text
RGB image
 → aspect-ratio resize (bilinear)
 → centered black padding to 224 × 224
 → float32 scaling: pixel / 255
 → HWC to CHW
 → channel normalization: (x − mean) / std
```

| Configuration | Value |
|---|---|
| Reference model / weights | `efficientnet_b0` / `IMAGENET1K_V1` |
| Output tensor | `(3,224,224)`, `torch.float32` |
| Mean, RGB order | `[0.485, 0.456, 0.406]` |
| Std, RGB order | `[0.229, 0.224, 0.225]` |
| Padding | Centered, black `[0,0,0]` |
| Random augmentation | None |

Ảnh 1920×1080 được resize thành 224×126 rồi thêm 49 pixels viền trên và dưới. Cách này giữ toàn bộ field of view, tránh ép méo hình; đánh đổi là giảm độ phân giải chi tiết và đưa vùng viền vào input. Hiệu quả đối với classification chưa được đo.

Mean/std được đọc từ weights preset, không fit từ AUCD hoặc test. Việc truy cập preset chỉ lấy cấu hình; notebook chưa khởi tạo model hoặc train pretrained weights. Resize/padding là lựa chọn custom, khác resize/center-crop của preset chính thức.

**Numerical evidence:** normalized tensor có range khoảng `[-2.117904, 2.640000]` trên ảnh mẫu, không bắt buộc nằm trong `[0,1]`. Inverse normalization trả lại tensor sau padding với max error `5.96e-08`, dưới tolerance `1e-6`; không khôi phục độ phân giải gốc hoặc chứng minh chất lượng nhãn.

Hàm `preprocess_image(image_path, config)` khớp kết quả xử lý từng bước. Hiện hàm hard-code bilinear và phép chia 255; các tên strategy/layout trong JSON mang tính mô tả, không phải mọi lựa chọn đều được hàm diễn giải tự động. Khi đổi config hoặc backbone cần đối chiếu và sửa implementation tương ứng.

## 7. P5 — Batch smoke tests

`torch.stack` ghép 8 tensors thành `X: (8,3,224,224)`; nhãn tương ứng là `y: (8,)`, kiểu `torch.int64`. Shape, dtype, finite values và label range 0–9 đều được kiểm tra.

| Split | Images shape | Labels shape | Recorded labels |
|---|---|---|---|
| Train | `(8,3,224,224)` | `(8,)` | All c0 |
| Validation | `(8,3,224,224)` | `(8,)` | All c0 |
| Test | `(8,3,224,224)` | `(8,)` | All c0 |

Các batch lấy 8 dòng đầu, không shuffle hoặc cân bằng lớp. Vì vậy đây là smoke tests về luồng dữ liệu, không phải kiểm chứng transforms trên mọi class/camera. Một ảnh validation được đọc hai lần và cho tensors bằng nhau chính xác.

Test batch chỉ dùng để kiểm tra kỹ thuật ở lượt P5 ban đầu. `batch_check.json` ghi kết quả của lượt đó.

### Dataset, DataLoader và kiểm tra toàn bộ train/val

`DriverDataset` đọc ảnh và `label_id` từ cùng một dòng CSV, rồi gọi `preprocess_image`. Cả hai DataLoader dùng batch size 8, train xáo trộn mẫu và validation giữ thứ tự CSV. Output Colab ghi nhận shape ảnh `(8,3,224,224)` kiểu `float32` và shape nhãn `(8,)` kiểu `int64` ở cả hai tập.

| Split | Số mẫu đạt | Lỗi |
|---|---:|---:|
| Train | 10.045 / 10.045 | 0 |
| Validation | 2.510 / 2.510 | 0 |

Cell duyệt Dataset kiểm tra khả năng đọc và transform ảnh, shape, dtype, giá trị hữu hạn, nhãn trong khoảng 0–9 và khớp CSV. Số liệu lấy từ output Colab đã lưu. Phạm vi lượt duyệt này là train và validation.

Visual review theo mẫu ghi nhận điện thoại ở một ảnh `c1` rõ hơn trong ảnh gốc theo quan sát trong buổi thực hành. Filepath của đúng mẫu `c1` chưa được xác nhận trong notebook. Ở mẫu `c6` `Camera 1/train/c6/1004.jpg`, vùng sáng khiến chai nước khó thấy ngay trong ảnh gốc. Hai quan sát này dành cho phân tích lỗi sau khi có dự đoán của model.

## 8. Artifact index

| Artifact | Produced by | How to use |
|---|---|---|
| [metadata_sample_one_image.csv](metadata_sample_one_image.csv) | P1 | Một dòng metadata để học và đối chiếu |
| [metadata_sample.csv](metadata_sample.csv) | P1 | Sample 20 ảnh, mỗi camera/class một ảnh |
| [image_counts.csv](image_counts.csv) | P2 | Số ảnh theo 40 nhóm camera/split/class |
| [metadata.csv](metadata.csv) | P2 | Full metadata trước hashing; 14,478 rows |
| [quality_summary.json](quality_summary.json) | P2 | Snapshot inventory/readability trước duplicate check |
| [metadata_with_hash.csv](metadata_with_hash.csv) | P2 | Full metadata + SHA-256; input cho P3 |
| [exact_duplicates.json](exact_duplicates.json) | P2 | Hash groups, số bản dư và phạm vi kiểm tra |
| [train.csv](train.csv), [val.csv](val.csv), [test.csv](test.csv) | P3 | Manifests dùng chung cho các model; không chứa pixel ảnh |
| [split_report.json](split_report.json) | P3 | Method, seed, counts, class distribution và limitations |
| [preprocessing_config.json](preprocessing_config.json) | P4 | Thông số image transforms và normalization |
| [batch_check.json](batch_check.json) | P5 | Shape/label checks của các batch nhỏ |
| [preprocessing_report.md](preprocessing_report.md) | P6 | Hướng dẫn bàn giao ngắn được sinh từ notebook |

README này là báo cáo giải thích tổng hợp; các CSV/JSON vẫn là artifacts của lần chạy đã lưu. Raw images remain external to the repository; transformed full-dataset images or tensors have not been exported.

## 9. Reproduction and handoff

1. Mở notebooks bằng Google Colab, theo thứ tự P1 → P2 → P3 → P4–P5 → P6. Lưu notebooks để giữ code, không chỉ reports.
2. Mount Drive ở mỗi runtime mới và khai báo `dataset_root` trỏ vào thư mục có `Camera 1`, `Camera 2`. Khai báo `output_dir` trỏ vào thư mục artifacts.
3. Run cells from top to bottom. P3 hiện bắt đầu bằng khai báo output path; nếu dùng session mới, thêm/chạy mount Drive trước khi đọc file. P4/P5 phải dựng lại config, hàm và các biến cần thiết khi runtime reset.
4. Nếu artifacts đã có, đọc lại CSV/JSON để tiếp tục; bỏ qua các save cells không cần chạy lại. Các cell ghi dùng mode `"x"` sẽ báo `FileExistsError` khi file tồn tại. Với một lượt chạy mới có chủ đích, chọn output directory mới thay vì ghi đè kết quả cũ.
5. Khi tái tạo split từ đầu, giữ input membership/thứ tự dòng, thuật toán, seed và ghi nhận phiên bản scikit-learn. Seed alone is not a guarantee across reordered inputs or library changes. Reuse saved manifests for fair model comparisons.
6. Khi chuyển machine hoặc Drive location, sửa root paths; giữ nguyên relative paths trong CSV. Không cần copy ảnh sang thư mục train/val/test mới.

**Recorded runtime:** PyTorch `2.11.0+cpu`, torchvision `0.26.0+cpu`. Chưa có environment lock đầy đủ cho Python, Pillow, NumPy và scikit-learn; chưa xác nhận clean-runtime end-to-end rerun. Current evidence supports the saved Colab workflow, not a packaged production pipeline.

## 10. Limitations and next steps

| Current limitation | Implication / bước tiếp theo |
|---|---|
| Visual review theo mẫu | Ghi nhận các chi tiết khó nhận diện ở `c1` và `c6`; độ đúng của nhãn trên toàn bộ dữ liệu vẫn chưa được xác nhận |
| Driver IDs unavailable | Không tuyên bố driver-independent performance; cần metadata nguồn đáng tin cậy |
| Near-duplicates unchecked | Frame gần giống có thể chồng split dù SHA-256 khác |
| Transform coverage | Đã duyệt toàn bộ train/val; bằng chứng cho test là batch check P5 |
| Duplicate copies retained | Cùng nhóm không chồng split nhưng bản sao vẫn có thể tăng trọng số mẫu |
| No training evidence | Chưa có accuracy, precision, recall, Macro-F1 hoặc confusion matrix |

**Next engineering milestone.** Chạy sanity training trên một nhóm nhỏ ảnh train để kiểm tra luồng ảnh → nhãn → dự đoán → loss trước baseline EfficientNet-B0. Dùng validation để chọn cấu hình và test để đánh giá cuối.
