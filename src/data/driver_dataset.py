import torch
from torch.utils.data import Dataset

from src.preprocessing.image import preprocess_image


class DriverDataset(Dataset):
    """WHAT — Cung cấp từng ảnh tài xế và nhãn cho DataLoader.

    INPUT — Danh sách dòng có `filepath` và `label_id`, thư mục ảnh
    `dataset_root` và `config` tiền xử lý.
    OUTPUT — Mỗi mẫu gồm tensor ảnh `float32` và nhãn vô hướng `int64`.
    HOW — Tra dòng theo vị trí, gọi `preprocess_image` và chuyển nhãn thành tensor.
    """

    def __init__(self, rows, dataset_root, config):
        self.rows = rows
        self.dataset_root = dataset_root
        self.config = config

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image_path = self.dataset_root / row["filepath"]

        image = preprocess_image(image_path, self.config)
        label = torch.tensor(int(row["label_id"]), dtype=torch.long)

        return image, label
