# Kết quả Phase 3 — Metadata Generation

Các artifact được chuyển từ `notebooks/` sang thư mục này. Notebook thực thi vẫn ở `notebooks/phase3_metadata_generation.ipynb`. Việc di chuyển không thay đổi nội dung các artifact hoặc đường dẫn ảnh trong CSV.

| File | Vai trò |
|---|---|
| `phase3_metadata.csv` | Metadata master và split cho 14.478 ảnh |
| `phase3_class_weights.json` | Class weights tính từ train mới |
| `phase3_split_summary.json` | Cấu hình, phân bố, nhóm leakage và kiểm chứng của lần chạy |

## Kết quả kiểm tra

- Train: 9.859 ảnh; val: 2.696 ảnh; test: 1.923 ảnh.
- Validation chiếm 21,4735% train gốc, trong dung sai 2 điểm phần trăm quanh mục tiêu 20%.
- Độ lệch phân bố lớp lớn nhất: 0,0767 điểm phần trăm so với train gốc.
- Kiểm tra lại CSV không phát hiện nhóm MD5, pHash hoặc nhóm hợp nhất xuất hiện đồng thời ở train và val.
- Notebook ghi nhận chạy lại metadata/split giống nhau; test gốc được giữ nguyên.

## Các giới hạn phải giữ trong báo cáo

- Có 3 nhóm near-duplicate chồng train/test gốc, ảnh hưởng 2.671 dòng theo cờ `leakage_risk`. Tiêu chí không nhóm nào xuất hiện ở nhiều split trên toàn dataset chưa đạt; không mô tả kết quả là hoàn toàn không leakage.
- Có 13.870 dòng thuộc nhóm near-duplicate và 10.239 dòng có `label_conflict`. Đây là cờ theo connected component, không phải số cặp hoặc số ảnh chắc chắn gán nhãn sai. Cần rà soát ngưỡng pHash và các component lớn trước training.
- Output kiểm kê ghi nhận 0 file ảnh. Hai manifest rỗng bằng nhau không chứng minh 14.478 ảnh gốc không đổi. Cờ `dataset_manifest_unchanged=true` trong JSON cần được diễn giải với giới hạn này; cần sửa kiểm kê shortcut Drive và chạy lại bước kiểm chứng trước khi tuyên bố đạt tiêu chí bảo toàn dataset.
- Local và backup trong output đều trỏ cùng thư mục Drive. Checksum bằng nhau chưa chứng minh có hai bản sao ở hai nơi độc lập.
- Chưa có kiểm chứng độc lập theo driver ID. Validation vẫn có thể lạc quan do cùng tài xế.

Các artifact là kết quả Colab do người dùng cung cấp; không chạy lại toàn bộ trên dataset thật trong môi trường local này. Không sửa nội dung JSON để biến các kiểm chứng chưa đủ bằng chứng thành kết quả đạt.

## 1. Phase 3 giải quyết vấn đề gì?

Phase 2 kiểm tra ảnh và cung cấp thông tin như kích thước, MD5, pHash. Phase 3 sử dụng những thông tin đó để tạo metadata thống nhất, gắn nhóm chất lượng, tạo validation từ train gốc và tính class weights. Mục tiêu là để các mô hình dùng cùng ảnh, cùng mapping nhãn và cùng cách chia tập.

Phase 3 hiện tại chưa resize, augmentation, trích đặc trưng hoặc huấn luyện model. Đây cũng chưa phải toàn bộ pipeline preprocessing T1–T8 trong tài liệu kế hoạch.

### Vì sao đã có test vẫn cần validation?

- **Train:** dùng để học tham số model.
- **Validation:** dùng để chọn cấu hình, checkpoint hoặc model.
- **Test:** đánh giá cuối sau khi chốt các lựa chọn.

Ví dụ học thi: train là bài học, validation là đề luyện để chọn cách học, test là bài thi cuối. Nếu liên tục xem điểm test rồi sửa model để tăng điểm, test đang bị sử dụng như validation.

Nếu ảnh A ở train và bản sao B ở validation, model có thể làm đúng B nhờ nội dung đã gặp. Điểm validation khi đó có thể khiến ta chọn sai model. Vì vậy cần nhận diện các quan hệ trùng trước khi chia tập.

## 2. Phase 2 đã tìm thấy 2 ảnh trùng, vì sao Phase 3 còn cần kiểm tra?

Hai loại quan hệ đang được kiểm tra có ý nghĩa khác nhau:

| Phương pháp | Đối tượng so sánh | Diễn giải |
|---|---|---|
| MD5 | Nội dung byte của file | Tìm các file trùng nội dung byte |
| pHash | Biểu diễn thị giác 64 bit | Tìm các ảnh có biểu diễn gần nhau |

Hai khung hình liên tiếp hoặc một ảnh được nén lại có thể có MD5 khác nhưng pHash gần nhau. Vì vậy 2 dòng trùng MD5 và 13.870 dòng thuộc nhóm near-duplicate không mâu thuẫn: chúng đo hai loại quan hệ khác nhau.

Khoảng cách Hamming đếm số bit khác nhau giữa hai pHash. Ngưỡng hiện tại là **≤5 bit**; đây là ngưỡng cấu hình, không phải xác nhận chắc chắn hai ảnh có cùng hành vi. Nền xe giống nhau có thể làm pHash gần dù chi tiết bàn tay/điện thoại khác nhau.

Phase 3 dùng chỉ mục hash chia khối để tìm ứng viên, rồi xác nhận khoảng cách. Nó không tạo ma trận khoảng cách toàn bộ ảnh trong RAM. Lần chạy ghi nhận 8.003 hash khác nhau, 2.502.265 phép so sánh ứng viên và 39.088 cặp hash khác nhau đạt ngưỡng. Số cặp hash này không phải số cặp file ảnh, vì nhiều ảnh có thể cùng hash.

## 3. Gom nhóm như thế nào và vì sao hợp nhất MD5 với pHash?

Xem mỗi ảnh là một đỉnh. Cùng MD5 hoặc pHash đạt ngưỡng tạo ra quan hệ nối ảnh. Union-find gom các ảnh liên thông thành nhóm.

```text
A ── cùng MD5 ── B ── pHash gần ── C       D

Nhóm chia tập 1: {A, B, C}
Nhóm chia tập 2: {D}
```

Nếu chỉ giữ nhóm MD5, C có thể bị đưa sang validation dù gần B trong train. Hợp nhất cả hai quan hệ thành `split_group_id` giúp bảo vệ toàn bộ liên kết.

A và C không nhất thiết trực tiếp có khoảng cách pHash ≤5. Nhóm là connected component: liên thông qua B cũng đủ để cùng nhóm. Đây là lý do các chuỗi ảnh gần nhau có thể tạo component lớn và chứa nhiều nhãn.

## 4. Dựa vào đâu quyết định `split_v2`?

1. Ảnh thuộc test gốc luôn nhận `split_v2=test`.
2. Các ảnh train gốc được gom theo `split_group_id`.
3. `GroupShuffleSplit` tạo nhiều ứng viên, mỗi ứng viên đặt nguyên nhóm vào train hoặc val.
4. Hàm chấm điểm ưu tiên đủ lớp, tỷ lệ val gần 20% và tỷ trọng từng lớp gần train gốc; phân bố lớp × camera là mục tiêu bổ sung.
5. Tinh chỉnh bằng chuyển nguyên nhóm; kiểm tra ràng buộc trước khi xuất. Seed 42 và thứ tự nhóm cố định giúp tái lập.

Không chia 80/20 bên trong từng nhóm. Ví dụ nhóm có 3 ảnh c0 và 1 ảnh c1 thì cả 4 ảnh đi cùng phía. Các nhóm cũng không bắt buộc chỉ chứa một nhãn.

Đây là thuật toán GroupShuffleSplit cộng tinh chỉnh, chưa phải StratifiedGroupKFold theo driver của kế hoạch mới. Với nhóm đã chồng train/test gốc, test giữ nguyên; chỉ phần train được chọn train/val và cờ rủi ro vẫn tồn tại.

### Tỷ lệ lớp và camera

Validation được lấy từ 12.555 ảnh train gốc, nên tỷ lệ thực tế là `2696 / 12555 = 21,4735%`, không phải chia cho tổng 14.478. Chuyển nguyên nhóm khiến tỷ lệ không nhất thiết đúng 20%.

| Camera | Train gốc | Train mới | Val | Test giữ nguyên | Val / train gốc |
|---|---:|---:|---:|---:|---:|
| Camera 1 | 10.555 | 8.084 | 2.471 | 1.123 | 23,41% |
| Camera 2 | 2.000 | 1.775 | 225 | 800 | 11,25% |
| Tổng | 12.555 | 9.859 | 2.696 | 1.923 | 21,47% |

Phân bố lớp được giữ sát train gốc, lệch lớn nhất 0,0767 **điểm phần trăm**. Không nhầm con số này với sai số tương đối. Hai camera không được chia độc lập bắt buộc đúng 20%; cần báo metric riêng từng camera vì validation chủ yếu là Camera 1.

## 5. Từ điển các cột metadata

Mỗi dòng ứng với một ảnh hợp lệ từ Phase 2.

| Cột | Ý nghĩa |
|---|---|
| `image_id` | SHA-256 của đường dẫn tương đối; danh tính bản ghi |
| `filepath` | Đường dẫn tương đối với dataset root trong bản chạy đã cập nhật |
| `filename` | Tên file |
| `camera` | Camera chụp ảnh |
| `split_original` | Train/test trước Phase 3 |
| `class` | Mã hành vi c0–c9 |
| `class_name` | Tên hành vi dễ đọc |
| `label_id` | Số 0–9 để model sử dụng |
| `width`, `height`, `mode` | Chiều rộng, chiều cao pixel và chế độ màu |
| `md5` | Hash nội dung file |
| `phash` | Hash thị giác |
| `duplicate_group_id` | Nhóm theo MD5, kể cả singleton |
| `is_exact_duplicate` | Nhóm MD5 có nhiều hơn một ảnh |
| `near_dup_group_id` | Component theo quan hệ pHash, kể cả singleton |
| `is_near_duplicate` | Component pHash có nhiều hơn một ảnh |
| `split_group_id` | Nhóm hợp nhất MD5/pHash dùng để chia tập |
| `leakage_risk` | Nhóm hợp nhất có thành viên ở cả train/test gốc |
| `label_conflict` | Nhóm hợp nhất có nhiều mã lớp |
| `split_v2` | Train/val/test sau Phase 3 |

ID theo đường dẫn không chứng minh nội dung ảnh không đổi: giữ tên nhưng thay ảnh có thể giữ nguyên ID. MD5 bổ sung thông tin về nội dung. Khi dùng `filepath` tương đối, loader phải ghép với dataset root cấu hình.

| Class / label ID | Hành vi |
|---|---|
| c0 / 0 | Lái xe an toàn |
| c1 / 1 | Nhắn tin bằng tay phải |
| c2 / 2 | Nói điện thoại bằng tay phải |
| c3 / 3 | Nhắn tin bằng tay trái |
| c4 / 4 | Nói điện thoại bằng tay trái |
| c5 / 5 | Điều khiển radio |
| c6 / 6 | Uống nước |
| c7 / 7 | Với tay ra phía sau |
| c8 / 8 | Sửa tóc hoặc trang điểm |
| c9 / 9 | Nói chuyện với hành khách |

## 6. Hiểu đúng hai cờ cảnh báo

`leakage_risk` trả lời **nhóm nằm ở những tập gốc nào**. Ví dụ A ở train, B ở test và cùng component: cả hai được gắn cờ. Có 3 nhóm và 2.671 dòng mang cờ, gồm ảnh ở cả hai phía; không phải 2.671 ảnh test bị trùng. Đây là rủi ro, chưa đo được mức tăng giả của accuracy.

`label_conflict` trả lời **nhóm mang những nhãn nào**. Ví dụ A là c0, B là c1 nhưng cùng component: nhóm có nhiều nhãn. Với ảnh trùng byte đây là dấu hiệu nhãn mâu thuẫn đáng rà soát; với nhóm pHash có thể do khác hành vi trong cảnh tương tự hoặc chuỗi liên kết bắc cầu. Không tự đổi nhãn hoặc xóa 10.239 dòng mang cờ.

Hai cờ độc lập: nhóm cùng nhãn vẫn có thể chồng train/test; nhóm nhiều nhãn vẫn có thể chỉ nằm trong train.

## 7. Vì sao chưa xóa ảnh trùng?

Giữ file gốc giúp truy vết và kiểm tra lại quyết định. Có thể loại bản dư khỏi quá trình học bằng cờ metadata mà không xóa ảnh trên Drive.

Ví dụ hai bản trùng cùng train: giữ A, đánh dấu B `drop_in_train=True`, Dataset bỏ qua B. Đây là phương án dự kiến cho pipeline tiếp theo, **chưa được triển khai trong kết quả Phase 3 hiện tại**. CSV hiện chưa có cột này; mọi ảnh train vẫn nằm trong danh sách train.

Gom nhóm bảo vệ ranh giới train/val, nhưng không loại ảnh dư bên trong train. Học nhiều bản trùng khiến nội dung đó có mức đóng góp lớn hơn; không đảm bảo accuracy tăng. Nếu bản sao xuất hiện ở tập đánh giá, phép đánh giá có thể trở nên lạc quan.

Nếu sau này loại bản dư khỏi train, phải tính lại class weights từ tập train thực dùng. Khi nhóm đã chồng test gốc, cần chính sách xử lý riêng; gom nhóm không tự làm hết overlap với test.

## 8. Class weights là gì và sử dụng khi nào?

Class weights điều chỉnh mức đóng góp tương đối của lỗi từng lớp vào loss. Lớp ít ảnh nhận weight lớn hơn. Công thức đang dùng:

```text
weight_c = N_train / (10 * count_c)
```

Ví dụ c0 có 2.075 ảnh, weight khoảng 0,475; c7 có 700 ảnh, weight khoảng 1,408. Công thức chuẩn hóa trung bình weight theo các mẫu train bằng 1; không yêu cầu trung bình đơn giản của 10 weights bằng 1.

Phase 3 chỉ lưu weights vào JSON. Code training phải đọc và truyền vào hàm loss thì chúng mới có tác dụng. Weights không đổi split, không loại duplicate và không sửa leakage. WeightedRandomSampler là cơ chế thay đổi xác suất lấy mẫu; không mặc định kết hợp cả sampler và weights để tránh bù lớp hiếm quá mạnh.

Weights chỉ dùng tần suất train. Tương tự, scaler/PCA ở phase sau chỉ được fit trên train rồi transform val/test. Các mô hình cần dùng cùng mapping và split để so sánh công bằng; nên đánh giá thêm Macro-F1 và confusion matrix bên cạnh accuracy.

## 9. Điều gì đã được chứng minh và điều gì chưa?

| Kiểm chứng | Diễn giải |
|---|---|
| Đủ 14.478 dòng, ID duy nhất | Kiểm tra từ artifact được cung cấp |
| Không nhóm chồng train/val | Kiểm tra lại CSV theo ba cột group ID |
| Phân bố lớp và tỷ lệ val | Đạt dung sai cấu hình của lần chạy |
| Tái lập | Notebook ghi nhận replay bằng nhau; chưa chạy lại AUCD trên local |
| Không leakage toàn dataset | Chưa đạt vì 3 nhóm chồng test gốc |
| Độc lập theo driver | Chưa kiểm chứng; không có driver-aware split |
| Ảnh gốc không đổi | Chưa đủ bằng chứng vì kiểm kê 0 file |
| Hai bản sao độc lập | Chưa chứng minh vì local/backup trỏ cùng thư mục Drive |

Seed cố định là một phần của tái lập; còn cần input, thứ tự nhóm, cấu hình và phiên bản thư viện. Chạy lại giống nhau không chứng minh thuật toán đúng: một lỗi cũng có thể lặp lại giống hệt.

## 10. Dùng kết quả cho bước tiếp theo

1. Rà ảnh đại diện của component pHash lớn và nhóm nhiều nhãn để đánh giá ngưỡng 5; nếu đổi ngưỡng phải tạo lại nhóm, split và báo cáo liên quan.
2. Chốt cách đánh giá khi còn overlap test gốc và tìm quy ước driver ID đáng tin cậy.
3. Sửa kiểm kê để bảo đảm có độ bao phủ ảnh thực tế, rồi kiểm chứng bảo toàn dataset.
4. Xây Dataset/feature extractor đọc metadata và `split_v2`, ghép đường dẫn tương đối với dataset root; bổ sung chính sách loại bản dư nếu được chọn.
5. Tính lại weights nếu tập train thực dùng thay đổi; fit mọi thống kê học được chỉ trên train.
6. Huấn luyện baseline với cùng split cho các mô hình, báo metric chung và riêng từng camera cùng mọi giới hạn nêu trên.

Các file đã được chuyển từ `notebooks/` vào thư mục báo cáo này, không sửa nội dung gốc. Notebook chỉ dùng để thực thi; CSV/JSON là artifact bàn giao, README giải thích cách diễn giải và giới hạn của chúng.
