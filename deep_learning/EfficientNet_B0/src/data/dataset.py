"""Dataset và tiền xử lý ảnh cho Driver Distraction Detection.

Pipeline (khớp P4/P5): RGB -> resize giữ tỉ lệ -> padding đen căn giữa
-> (augment, chỉ train) -> float32/255 -> CHW -> normalize ImageNet.
"""
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms as T


def load_config(path):
    with Path(path).open(encoding="utf-8") as f:
        return json.load(f)


def load_split_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build_train_augment():
    """Augment nhẹ, chỉ dùng cho train.

    KHÔNG dùng RandomHorizontalFlip: lật ảnh làm đổi nghĩa nhãn
    (tay phải <-> tay trái) nếu bộ nhãn phân biệt hai bên.
    """
    return T.Compose([
        T.RandomAffine(degrees=8, translate=(0.05, 0.05),
                       scale=(0.9, 1.1), fill=0),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
    ])


def preprocess_image(image_path, config, augment=None):
    target_h, target_w = config["target_size_hw"]

    with Image.open(image_path) as image:
        # Mặc định tắt để khớp kết quả P4/P5 đã kiểm chứng.
        if config.get("exif_transpose", False):
            image = ImageOps.exif_transpose(image)
        image = image.convert(config["color_mode"])

        scale = min(target_w / image.width, target_h / image.height)
        new_size = (
            max(1, round(image.width * scale)),
            max(1, round(image.height * scale)),
        )
        resized = image.resize(new_size, Image.Resampling.BILINEAR)

    canvas = Image.new("RGB", (target_w, target_h),
                       color=tuple(config["padding_rgb"]))
    canvas.paste(resized, ((target_w - resized.width) // 2,
                           (target_h - resized.height) // 2))

    if augment is not None:
        canvas = augment(canvas)

    pixels = np.asarray(canvas, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(pixels.transpose(2, 0, 1).copy())

    mean = tensor.new_tensor(config["mean"]).view(3, 1, 1)
    std = tensor.new_tensor(config["std"]).view(3, 1, 1)
    return (tensor - mean) / std


class DriverDataset(Dataset):
    """rows: list dict đọc từ train.csv / val.csv / test.csv.

    return_meta=True trả thêm (camera, filepath) để đánh giá theo camera
    và liệt kê ảnh đoán sai.
    """

    def __init__(self, rows, dataset_root, config,
                 augment=None, return_meta=False):
        self.rows = rows
        self.dataset_root = Path(dataset_root)
        self.config = config
        self.augment = augment
        self.return_meta = return_meta

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image = preprocess_image(
            self.dataset_root / row["filepath"], self.config, self.augment
        )
        label = torch.tensor(int(row["label_id"]), dtype=torch.long)

        if self.return_meta:
            return image, label, row["camera"], row["filepath"]
        return image, label