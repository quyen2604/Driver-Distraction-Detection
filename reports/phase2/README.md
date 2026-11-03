# Kết quả Phase 2 — Data Quality

Thư mục lưu đầu ra Phase 2 do người dùng cung cấp, được chuyển từ `reports/` để thống nhất với `reports/phase3/`. Nội dung CSV và JSON gốc được giữ nguyên.

| File | Nội dung |
|---|---|
| `phase2_image_details.csv` | Một dòng mỗi ảnh hợp lệ: đường dẫn, tên file, camera, split, lớp, kích thước, mode, MD5, pHash |
| `phase2_quality_report.json` | Dictionary báo cáo chất lượng do notebook Phase 2 xuất |

## Dictionary kết quả

```python
phase2_results = {
    "total_images": 14478,
    "valid_images": 14478,
    "corrupted_images_count": 0,
    "non_rgb_images": 0,
    "unique_sizes": 2,
    "exact_duplicate_images": 2,
    "near_duplicate_status": "not_verified_in_phase2",
    "split_counts": {"train": 12555, "test": 1923},
    "camera_split_counts": {
        "Camera 1": {"train": 10555, "test": 1123},
        "Camera 2": {"train": 2000, "test": 800},
    },
    "image_sizes": {
        "1920x1080": 11678,
        "640x480": 2800,
    },
}
```

Số dòng, phân bố camera/split và kích thước được kiểm tra trực tiếp từ CSV. Số ảnh hỏng bằng 0 là kết quả được ghi trong JSON Phase 2; không đọc lại ảnh gốc để kiểm chứng trong lần rà soát local này.

## Giới hạn khi diễn giải

- JSON gốc ghi `near_dup_pairs=0` và `near_dup_leakage=0`, nhưng cell near-duplicate Phase 2 có lỗi tính/hiển thị đã xác định. Không dùng hai giá trị này để kết luận không có near-duplicate hoặc leakage.
- Không có `phase2_near_duplicates.csv` trong bộ file được cung cấp. Tham khảo kết quả dò lại từ pHash tại `../phase3/phase3_split_summary.json`, giữ rõ nguồn kết quả Phase 3 thay vì sửa báo cáo lịch sử Phase 2.
- CSV chứa đường dẫn tuyệt đối trên Colab/Drive, không phải đường dẫn ảnh local. Việc chuyển các báo cáo không di chuyển hoặc thay đổi dataset.
- Khi đọc trên máy local, dùng `reports/phase2/phase2_image_details.csv` và `reports/phase2/phase2_quality_report.json`. Đường dẫn cấu hình trên Colab phải trỏ nơi thực tế lưu báo cáo trên Drive/runtime, không tự thay đổi theo vị trí file trong Git repo.
