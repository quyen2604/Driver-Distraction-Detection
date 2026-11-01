"""Bước 1: Resize ảnh về 224x224, giữ nguyên split Training/Testing gốc."""  # mô tả file, Python không chạy dòng này
import argparse   # đọc tham số gõ sau tên file (ví dụ --train_dir ...)
import hashlib    # tạo mã băm ngắn để đặt tên file không bị trùng
import re         # tìm chuỗi theo mẫu (dùng để nhận ra tên lớp C0..C9)
from collections import Counter  # bộ đếm: đếm số ảnh mỗi lớp
from pathlib import Path         # xử lý đường dẫn gọn hơn dùng chuỗi

from PIL import Image    # thư viện mở, resize, lưu ảnh
from tqdm import tqdm     # hiện thanh tiến trình khi chạy vòng lặp

EXTS = {".jpg", ".jpeg", ".png", ".bmp"}  # các đuôi file được coi là ảnh


def find_class(rel_path):  # hàm: tìm tên lớp trong đường dẫn của một ảnh
    for part in rel_path.parts:  # duyệt từng thành phần đường dẫn (vd: Camera1, C3, a.jpg)
        if re.fullmatch(r"c\d", part, re.I):  # thành phần là "c" + 1 chữ số, không phân biệt hoa/thường
            return part.upper()  # trả về tên lớp viết hoa, ví dụ "C3"
    return None  # không thấy lớp nào thì trả None (ảnh này sẽ bị bỏ qua)


def process(src_dir, dst_dir, size):  # hàm: xử lý toàn bộ ảnh của 1 thư mục (Training hoặc Testing)
    src_dir, dst_dir = Path(src_dir), Path(dst_dir)  # đổi chuỗi đường dẫn thành đối tượng Path
    files = [f for f in src_dir.rglob("*") if f.suffix.lower() in EXTS]  # tìm mọi file ảnh, kể cả trong thư mục con
    count, skipped = Counter(), 0  # bộ đếm ảnh mỗi lớp; số ảnh bị bỏ qua
    for f in tqdm(files, desc=src_dir.name):  # lặp từng ảnh, có thanh tiến trình
        rel = f.relative_to(src_dir)  # đường dẫn tính từ thư mục gốc (vd: Camera1/C3/a.jpg)
        cls = find_class(rel)  # lấy tên lớp từ đường dẫn đó
        if cls is None:  # nếu không xác định được lớp
            skipped += 1  # ghi nhận 1 ảnh bị bỏ
            continue  # sang ảnh kế tiếp
        tag = hashlib.md5(str(f).encode()).hexdigest()[:8]  # mã theo đường dẫn ĐẦY ĐỦ (có Camera 1/2) nên không trùng giữa 2 camera        out = dst_dir / cls  # thư mục đích của lớp, vd: processed/train/C3
        out = dst_dir / cls  # thư mục đích của lớp, vd: processed/train/C3
        out.mkdir(parents=True, exist_ok=True)  # tạo thư mục nếu chưa có (đã có thì không báo lỗi)
        with Image.open(f) as im:  # mở ảnh, dùng "with" để tự đóng file, đỡ tốn RAM
            im = im.convert("RGB").resize((size, size), Image.BILINEAR)  # ép về 3 kênh màu RGB rồi resize size x size
            im.save(out / f"{f.stem}_{tag}.jpg", quality=95)  # lưu: tên gốc + mã, JPEG chất lượng 95%
        count[cls] += 1  # tăng bộ đếm của lớp này thêm 1
    print(src_dir.name, "->", dict(sorted(count.items())))  # in số ảnh từng lớp
    print("  Tổng:", sum(count.values()), "| Bị bỏ qua (không tìm thấy lớp):", skipped)  # tổng ảnh đã xử lý, và số ảnh rơi


if __name__ == "__main__":  # chỉ chạy khi gõ lệnh trực tiếp, không chạy khi file bị import
    p = argparse.ArgumentParser()  # tạo bộ đọc tham số
    p.add_argument("--train_dir", required=True)   # đường dẫn Training gốc (bắt buộc)
    p.add_argument("--test_dir", required=True)    # đường dẫn Testing gốc (bắt buộc)
    p.add_argument("--out_dir", required=True)     # nơi lưu ảnh đã resize (bắt buộc)
    p.add_argument("--size", type=int, default=224)  # kích thước đích, mặc định 224
    a = p.parse_args()  # đọc các tham số người dùng gõ
    process(a.train_dir, Path(a.out_dir) / "train", a.size)  # xử lý Training -> out_dir/train
    process(a.test_dir, Path(a.out_dir) / "test", a.size)    # xử lý Testing  -> out_dir/test