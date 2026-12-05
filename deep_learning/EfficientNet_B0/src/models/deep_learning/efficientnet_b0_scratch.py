"""EfficientNet-B0 nguyên thủy: kiến trúc B0, trọng số ngẫu nhiên, không ImageNet."""
import torch.nn as nn
from torchvision.models import efficientnet_b0


def build_b0_scratch(num_classes=10, dropout=0.2):
    model = efficientnet_b0(weights=None)  # weights=None -> khởi tạo ngẫu nhiên
    model.classifier = nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(1280, num_classes),
    )
    return model