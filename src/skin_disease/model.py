from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_binary_model(backbone: str = "resnet34", freeze_backbone: bool = True) -> nn.Module:
    """Create an ImageNet-pretrained CNN with a single-logit binary classification head."""
    if backbone == "resnet34":
        model = models.resnet34(weights=models.ResNet34_Weights.DEFAULT)
        if freeze_backbone:
            for param in model.parameters():
                param.requires_grad = False
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(in_features, 1),
        )
        return model

    if backbone == "efficientnet_b0":
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        if freeze_backbone:
            for param in model.parameters():
                param.requires_grad = False
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(in_features, 1),
        )
        return model

    raise ValueError(f"Unsupported backbone: {backbone}. Choose 'resnet34' or 'efficientnet_b0'.")


def unfreeze_all_layers(model: nn.Module) -> None:
    for param in model.parameters():
        param.requires_grad = True
