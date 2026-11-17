from PIL import Image
import numpy as np
import torch

def preprocess_image(image_path, config):
    """WHAT — Chuẩn bị một ảnh tài xế để đưa vào bộ trích đặc trưng.

    INPUT — `image_path` trỏ đến ảnh gốc. `config` chứa kích thước đích
    theo thứ tự cao, rộng, chế độ màu, màu viền và `mean`/`std` của ba kênh.

    OUTPUT — Tensor `torch.float32` theo thứ tự kênh, cao, rộng.
    Với cấu hình P4–P5, shape là `(3, 224, 224)`.

    HOW
    1. Đọc ảnh, chuyển chế độ màu và resize theo tỷ lệ gốc bằng nội suy bilinear.
    2. Căn giữa ảnh trên nền có kích thước và màu viền theo cấu hình.
    3. Chia pixel cho 255, rồi đưa chiều kênh màu lên đầu.
    4. Chuẩn hóa mỗi kênh bằng `(giá trị - mean) / std`.
    """
    target_h, target_w = config["target_size_hw"]

    with Image.open(image_path) as image:
        image = image.convert(config["color_mode"])

        scale = min(target_w / image.width, target_h / image.height)
        new_size = (
            max(1, round(image.width * scale)),
            max(1, round(image.height * scale)),
        )

        resized = image.resize(
            new_size, Image.Resampling.BILINEAR
        )

    canvas = Image.new(
        "RGB", (target_w, target_h),
        color=tuple(config["padding_rgb"]),
    )
    canvas.paste(resized, (
        (target_w - resized.width) // 2,
        (target_h - resized.height) // 2,
    ))

    pixels = np.array(canvas).astype(np.float32) / 255.0
    tensor = torch.from_numpy(pixels.transpose(2, 0, 1).copy())

    mean = tensor.new_tensor(config["mean"]).view(3, 1, 1)
    std = tensor.new_tensor(config["std"]).view(3, 1, 1)

    return (tensor - mean) / std
