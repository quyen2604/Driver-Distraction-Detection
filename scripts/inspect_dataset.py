"""
Phase 1 — Dataset Inspection Script
=====================================
Mục đích : Kiểm tra và thống kê toàn bộ dataset AUCD V2.
Nguyên tắc: READ-ONLY — không sửa, không xóa, không di chuyển file nào.
Output    : reports/phase1_dataset_overview.txt

Cách chạy:
    python scripts/inspect_dataset.py
"""

import os
import sys
from pathlib import Path
from collections import defaultdict

# ===========================================================================
# 1. CẤU HÌNH — Chỉnh đường dẫn tại đây, không sửa phần còn lại
# ===========================================================================

# Đường dẫn tới thư mục gốc của dataset (ngoài Git repo)
DATASET_ROOT = Path(r"D:\Nam3_HK1\Data Mining\Middle_Project\Dataset")

# Đường dẫn tới thư mục project (chứa script này)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Thư mục lưu kết quả báo cáo
REPORT_DIR = PROJECT_ROOT / "reports"

# Tên các camera, split, class đã biết từ Phase 1.1
CAMERAS = ["Camera 1", "Camera 2"]
SPLITS  = ["train", "test"]
CLASSES = [f"c{i}" for i in range(10)]  # c0 -> c9

# Định dạng ảnh hợp lệ
VALID_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}

# Tên class đầy đủ (để báo cáo dễ đọc)
CLASS_NAMES = {
    "c0": "Safe driving",
    "c1": "Texting (right hand)",
    "c2": "Talking on phone (right)",
    "c3": "Texting (left hand)",
    "c4": "Talking on phone (left)",
    "c5": "Operating radio",
    "c6": "Drinking",
    "c7": "Reaching behind",
    "c8": "Hair & makeup",
    "c9": "Talking to passenger",
}


# ===========================================================================
# 2. HÀM TIỆN ÍCH
# ===========================================================================

def count_files_in_dir(directory: Path) -> dict:
    """
    Đếm số file trong một thư mục, phân loại theo:
    - image_count : file ảnh hợp lệ
    - other_files : file không phải ảnh (cần kiểm tra)
    """
    if not directory.exists():
        return {"image_count": 0, "other_files": [], "missing": True}

    image_count = 0
    other_files = []

    for f in directory.iterdir():
        if f.is_file():
            if f.suffix.lower() in VALID_IMAGE_EXTENSIONS:
                image_count += 1
            else:
                other_files.append(f.name)

    return {
        "image_count": image_count,
        "other_files": other_files,
        "missing": False,
    }


def compute_imbalance_ratio(counts: list) -> float:
    """
    Tính tỷ lệ mất cân bằng = max / min.
    Nếu = 1.0 -> perfectly balanced.
    Nếu > 3.0 -> cần xử lý class imbalance.
    """
    if not counts or min(counts) == 0:
        return float("inf")
    return max(counts) / min(counts)


def separator(char="-", width=70) -> str:
    return char * width


# ===========================================================================
# 3. LOGIC CHÍNH — Thu thập thống kê
# ===========================================================================

def collect_statistics() -> dict:
    """
    Duyệt toàn bộ cấu trúc Dataset/Camera/Split/Class
    và trả về dict chứa mọi thống kê cần thiết.
    """
    stats = {
        "dataset_root"   : str(DATASET_ROOT),
        "cameras"        : {},
        "total_images"   : 0,
        "missing_dirs"   : [],
        "non_image_files": defaultdict(list),
    }

    for cam in CAMERAS:
        stats["cameras"][cam] = {}

        for split in SPLITS:
            stats["cameras"][cam][split] = {}

            for cls in CLASSES:
                dir_path = DATASET_ROOT / cam / split / cls
                result   = count_files_in_dir(dir_path)

                stats["cameras"][cam][split][cls] = result["image_count"]
                stats["total_images"]            += result["image_count"]

                # Ghi nhận thư mục bị thiếu
                if result.get("missing"):
                    stats["missing_dirs"].append(str(dir_path))

                # Ghi nhận file không phải ảnh
                if result["other_files"]:
                    key = f"{cam}/{split}/{cls}"
                    stats["non_image_files"][key] = result["other_files"]

    return stats


# ===========================================================================
# 4. TẠO BÁO CÁO VĂN BẢN
# ===========================================================================

def generate_report(stats: dict) -> str:
    """Tạo báo cáo dạng plain-text từ dict thống kê."""

    lines = []

    lines.append(separator("="))
    lines.append("PHASE 1 — DATASET INSPECTION REPORT")
    lines.append("Project : Driver Distraction Detection (AUCD V2)")
    lines.append(separator("="))
    lines.append(f"Dataset Root : {stats['dataset_root']}")
    lines.append(f"Total Images : {stats['total_images']:,}")
    lines.append("")

    # -------------------------------------------------------------------
    # Bảng chi tiết: từng camera x split x class
    # -------------------------------------------------------------------
    for cam in CAMERAS:
        lines.append(separator())
        lines.append(f"CAMERA: {cam.upper()}")
        lines.append(separator())

        for split in SPLITS:
            class_counts = stats["cameras"][cam][split]
            split_total  = sum(class_counts.values())
            counts_list  = list(class_counts.values())
            ratio        = compute_imbalance_ratio(counts_list)

            lines.append(f"\n  [{split.upper()}]  Total: {split_total:,} images")
            lines.append(f"  {'Class':<6} {'Name':<30} {'Count':>6}  {'%':>6}")
            lines.append(f"  {'-'*6} {'-'*30} {'-'*6}  {'-'*6}")

            for cls in CLASSES:
                count = class_counts[cls]
                pct   = (count / split_total * 100) if split_total > 0 else 0
                name  = CLASS_NAMES.get(cls, "Unknown")
                lines.append(f"  {cls:<6} {name:<30} {count:>6}  {pct:>5.1f}%")

            lines.append(f"\n  Imbalance Ratio (max/min): {ratio:.2f}x")
            if ratio > 3.0:
                lines.append("  WARNING: High class imbalance detected!")
            elif ratio > 1.5:
                lines.append("  NOTICE: Mild imbalance — monitor during training.")
            else:
                lines.append("  OK: Balanced.")

    # -------------------------------------------------------------------
    # Tóm tắt toàn bộ dataset (gộp 2 cameras)
    # -------------------------------------------------------------------
    lines.append("")
    lines.append(separator("="))
    lines.append("SUMMARY — ALL CAMERAS COMBINED")
    lines.append(separator("="))

    combined = {split: defaultdict(int) for split in SPLITS}
    for cam in CAMERAS:
        for split in SPLITS:
            for cls in CLASSES:
                combined[split][cls] += stats["cameras"][cam][split][cls]

    for split in SPLITS:
        split_total  = sum(combined[split].values())
        counts_list  = list(combined[split].values())
        ratio        = compute_imbalance_ratio(counts_list)

        lines.append(f"\n  [{split.upper()} — ALL CAMERAS]  Total: {split_total:,}")
        lines.append(f"  {'Class':<6} {'Name':<30} {'Count':>6}  {'%':>6}")
        lines.append(f"  {'-'*6} {'-'*30} {'-'*6}  {'-'*6}")

        for cls in CLASSES:
            count = combined[split][cls]
            pct   = (count / split_total * 100) if split_total > 0 else 0
            name  = CLASS_NAMES.get(cls, "Unknown")
            lines.append(f"  {cls:<6} {name:<30} {count:>6}  {pct:>5.1f}%")

        lines.append(f"\n  Combined Imbalance Ratio: {ratio:.2f}x")

    # -------------------------------------------------------------------
    # Vấn đề phát hiện được
    # -------------------------------------------------------------------
    lines.append("")
    lines.append(separator("="))
    lines.append("ISSUES DETECTED")
    lines.append(separator("="))

    if stats["missing_dirs"]:
        lines.append(f"\nMissing directories ({len(stats['missing_dirs'])}):")
        for d in stats["missing_dirs"]:
            lines.append(f"   - {d}")
    else:
        lines.append("\nOK: No missing directories.")

    if stats["non_image_files"]:
        lines.append(f"\nWARNING: Non-image files found in:")
        for path, files in stats["non_image_files"].items():
            lines.append(f"   [{path}]")
            for f in files[:5]:
                lines.append(f"      - {f}")
            if len(files) > 5:
                lines.append(f"      ... and {len(files)-5} more")
    else:
        lines.append("OK: No unexpected non-image files in class folders.")

    lines.append("")
    lines.append(separator("="))
    lines.append("END OF REPORT")
    lines.append(separator("="))

    return "\n".join(lines)


# ===========================================================================
# 5. ENTRY POINT
# ===========================================================================

def main():
    print("Phase 1 — Inspecting dataset...")
    print(f"   Dataset: {DATASET_ROOT}")

    # Kiểm tra dataset tồn tại
    if not DATASET_ROOT.exists():
        print(f"\nERROR: Dataset root không tồn tại: {DATASET_ROOT}")
        print("   -> Kiểm tra lại biến DATASET_ROOT trong script.")
        sys.exit(1)

    # Thu thập thống kê
    print("   Counting images in all directories...")
    stats = collect_statistics()

    # Tạo report
    report_text = generate_report(stats)

    # In ra console
    print("\n" + report_text)

    # Lưu ra file
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORT_DIR / "phase1_dataset_overview.txt"
    report_path.write_text(report_text, encoding="utf-8")

    print(f"\nReport saved to: {report_path}")
    print("Phase 1 inspection complete.")


if __name__ == "__main__":
    main()
