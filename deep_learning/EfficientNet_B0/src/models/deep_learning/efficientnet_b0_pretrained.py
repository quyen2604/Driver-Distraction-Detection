"""EfficientNet-B0 pretrained ImageNet: nạp trọng số ImageNet, train toàn bộ mạng."""
import torch.nn as nn
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights


def build_b0_pretrained(num_classes=10, dropout=0.2, load_imagenet=True):
    """load_imagenet=False: bỏ qua tải trọng số (dùng khi sắp nạp best.pt)."""
    weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if load_imagenet else None
    model = efficientnet_b0(weights=weights)

    # Head giống hệt bản scratch để so sánh công bằng
    model.classifier = nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(1280, num_classes),
    )
    return model  # không đóng băng lớp nào