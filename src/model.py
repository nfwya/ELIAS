"""
ELIAS — Eyelid Lesion Intelligent Analysis System
src/model.py

ResNet-18 frozen backbone with task-specific classification head.
Supports multiple disease modules (hot-swappable architecture).
"""

import torch
import torch.nn as nn
from torchvision import models
from typing import Optional


class ELIASClassifier(nn.Module):
    """
    Clinician-guided eyelid disease classifier.

    Architecture:
        - Frozen ImageNet-pretrained ResNet-18 backbone
        - Task-specific linear classification head
        - Supports binary and multi-class outputs

    Design rationale:
        Freezing the backbone encourages the model to rely on
        low-level texture and edge features already encoded in
        ImageNet pretraining, reducing the effective data requirement
        and improving generalization in small-data regimes.
    """

    def __init__(
        self,
        num_classes: int = 1,
        freeze_backbone: bool = True,
        dropout_p: float = 0.3,
        disease_name: str = "epiblepharon",
    ):
        """
        Args:
            num_classes:      1 for binary (BCEWithLogitsLoss),
                              >1 for multi-class (CrossEntropyLoss)
            freeze_backbone:  If True, all ResNet-18 layers except the
                              classification head are frozen.
            dropout_p:        Dropout probability before the FC head.
            disease_name:     Label for model metadata / logging.
        """
        super().__init__()
        self.disease_name = disease_name
        self.num_classes = num_classes

        # ── Backbone ───────────────────────────────────────────────
        backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.feature_extractor = nn.Sequential(*list(backbone.children())[:-1])
        # Output: (B, 512, 1, 1) after global average pool

        if freeze_backbone:
            for param in self.feature_extractor.parameters():
                param.requires_grad = False

        # ── Classification Head ────────────────────────────────────
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout_p),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (B, 3, 224, 224)
        Returns:
            Logits of shape (B, num_classes) or (B, 1)
        """
        features = self.feature_extractor(x)   # (B, 512, 1, 1)
        logits = self.head(features)            # (B, num_classes)
        return logits

    def get_layer4(self) -> nn.Module:
        """Return the final convolutional block for Grad-CAM hooking."""
        # feature_extractor children: conv1, bn1, relu, maxpool,
        #   layer1, layer2, layer3, layer4, avgpool
        return list(self.feature_extractor.children())[7]  # layer4

    def unfreeze_layer4(self):
        """Optionally fine-tune the last convolutional block."""
        for param in self.get_layer4().parameters():
            param.requires_grad = True

    def trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def total_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def __repr__(self) -> str:
        return (
            f"ELIASClassifier(disease={self.disease_name}, "
            f"num_classes={self.num_classes}, "
            f"trainable={self.trainable_params():,}/{self.total_params():,})"
        )


def build_model(
    disease: str = "epiblepharon",
    num_classes: int = 1,
    freeze: bool = True,
    device: Optional[str] = None,
) -> ELIASClassifier:
    """
    Factory function for ELIAS disease modules.

    Usage:
        model = build_model(disease="epiblepharon")
        model = build_model(disease="ptosis", num_classes=1)
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = ELIASClassifier(
        num_classes=num_classes,
        freeze_backbone=freeze,
        disease_name=disease,
    ).to(device)

    print(f"[ELIAS] Model: {model}")
    print(f"[ELIAS] Device: {device}")
    return model


if __name__ == "__main__":
    model = build_model()
    x = torch.randn(4, 3, 224, 224)
    out = model(x)
    print(f"Output shape: {out.shape}")  # (4, 1)
