"""EfficientNet-B0 nguyên thủy: kiến trúc B0, trọng số ngẫu nhiên, không ImageNet."""
import math

import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0


def build_b0_scratch(num_classes=10, dropout=0.2):
    model = efficientnet_b0(weights=None)  # weights=None -> khởi tạo ngẫu nhiên
    model.classifier = nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(1280, num_classes),
    )
    return model


if __name__ == "__main__":
    # Smoke test: không cần dữ liệu
    torch.manual_seed(42)
    model = build_b0_scratch()

    total = sum(p.numel() for p in model.parameters())
    print(f"Tham số: {total:,}")

    model.eval()
    with torch.no_grad():
        x = torch.randn(64, 3, 224, 224)
        y = torch.randint(0, 10, (64,))
        logits = model(x)
        loss = nn.functional.cross_entropy(logits, y)

    print("Output:", tuple(logits.shape))
    print(f"Loss ban đầu: {loss.item():.3f}  (kỳ vọng ~ ln(10) = {math.log(10):.3f})")