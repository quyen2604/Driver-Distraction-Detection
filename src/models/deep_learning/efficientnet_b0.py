"""EfficientNet-B0 pretrained, thay lớp cuối thành 10 lớp."""  # mô tả file
import torch.nn as nn            # các lớp mạng nơ-ron của PyTorch (Linear, Dropout...)
from torchvision import models   # kho mô hình có sẵn của torchvision


def build_model(num_classes=10, pretrained=True):  # hàm tạo mô hình; mặc định 10 lớp, có dùng trọng số pretrained
    weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None  # trọng số đã học từ ImageNet, hoặc None nếu không dùng
    model = models.efficientnet_b0(weights=weights)  # tạo EfficientNet-B0 với trọng số đã chọn
    in_features = model.classifier[1].in_features    # số đặc trưng đầu vào của lớp cuối (1280)
    model.classifier = nn.Sequential(  # thay "đầu phân loại" cũ (1000 lớp ImageNet) bằng đầu mới
        nn.Dropout(0.3),   # tắt ngẫu nhiên 30% nơ-ron khi train, giúp mô hình bớt học vẹt
        nn.Linear(in_features, num_classes),  # lớp tuyến tính: 1280 đặc trưng -> 10 lớp hành vi
    )
    return model  # trả mô hình về cho nơi gọi