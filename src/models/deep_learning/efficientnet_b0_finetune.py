"""EfficientNet-B0 fine-tune: nạp trọng số ImageNet, train theo hai giai đoạn.

Kiến trúc giống hệt bản pretrained. Việc đóng băng/mở backbone do script
train điều khiển qua set_backbone_trainable().
"""
import torch.nn as nn
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights


def build_b0_finetune(num_classes=10, dropout=0.2, load_imagenet=True):
    """load_imagenet=False: bỏ qua tải trọng số (dùng khi sắp nạp best.pt)."""
    weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if load_imagenet else None
    model = efficientnet_b0(weights=weights)

    # Head giống hệt các bản scratch và pretrained
    model.classifier = nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(1280, num_classes),
    )
    return model


def set_backbone_trainable(model, flag):
    """flag=False: đóng băng backbone; flag=True: mở lại để fine-tune."""
    for q in model.features.parameters():
        q.requires_grad = flag