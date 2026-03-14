"""
ELIAS — Eyelid Lesion Intelligent Analysis System
src/dataset.py

Dataset loader supporting:
  - Binary classification (epiblepharon vs. control)
  - ROI ablation preprocessing (Gaussian blur on ROI / non-ROI)
  - Standard ImageNet normalization for ResNet-18 compatibility
"""

import json
import os
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


# ── ImageNet statistics (matching ResNet-18 pretraining) ──────────────────────
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]
IMAGE_SIZE    = 224


def get_transforms(split: str = "train") -> transforms.Compose:
    """
    Returns augmentation pipeline.

    Train: random horizontal flip + color jitter + normalize
    Val:   center crop + normalize (no stochastic augmentation)
    """
    if split == "train":
        return transforms.Compose([
            transforms.Resize((IMAGE_SIZE + 16, IMAGE_SIZE + 16)),
            transforms.RandomCrop(IMAGE_SIZE),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(
                brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
    else:  # val / test
        return transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])


class EyelidDataset(Dataset):
    """
    Eyelid disease dataset for ELIAS.

    Directory structure expected:
        data_dir/
            epiblepharon/   (positive class, label=1)
            control/        (negative class, label=0)

    Supports three ablation modes:
        'full'    — original image (baseline)
        'roi'     — ROI region blurred (lower eyelid margin)
        'non_roi' — area-matched non-ROI region blurred
    """

    CLASSES = {"control": 0, "epiblepharon": 1}

    def __init__(
        self,
        data_dir: str,
        indices: Optional[List[int]] = None,
        split: str = "train",
        ablation_mode: str = "full",
        roi_config: Optional[Dict] = None,
        blur_kernel: int = 51,
        blur_sigma: float = 15.0,
    ):
        """
        Args:
            data_dir:      Root directory with class subdirectories.
            indices:       Subset indices for cross-validation splitting.
            split:         'train' or 'val' — selects augmentation pipeline.
            ablation_mode: 'full' | 'roi' | 'non_roi'
            roi_config:    Dict with 'y_start', 'y_end', 'x_start', 'x_end'
                           (normalized 0–1 coordinates of the ROI).
            blur_kernel:   Gaussian kernel size for ablation.
            blur_sigma:    Gaussian sigma for ablation.
        """
        self.data_dir = Path(data_dir)
        self.split = split
        self.ablation_mode = ablation_mode
        self.roi_config = roi_config or {
            "y_start": 0.50, "y_end": 0.80,  # lower eyelid margin region
            "x_start": 0.15, "x_end": 0.85,
        }
        self.blur_kernel = blur_kernel
        self.blur_sigma  = blur_sigma
        self.transform   = get_transforms(split)

        self.samples: List[Tuple[Path, int]] = []
        for cls_name, cls_idx in self.CLASSES.items():
            cls_dir = self.data_dir / cls_name
            if not cls_dir.exists():
                continue
            for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"):
                for p in cls_dir.glob(ext):
                    self.samples.append((p, cls_idx))

        if indices is not None:
            self.samples = [self.samples[i] for i in indices]

    def __len__(self) -> int:
        return len(self.samples)

    def _apply_ablation(self, img_np: np.ndarray) -> np.ndarray:
        """Apply Gaussian blur to ROI or non-ROI region (pixel-matched area)."""
        h, w = img_np.shape[:2]
        cfg = self.roi_config

        y0 = int(cfg["y_start"] * h)
        y1 = int(cfg["y_end"]   * h)
        x0 = int(cfg["x_start"] * w)
        x1 = int(cfg["x_end"]   * w)

        # Ensure kernel size is odd
        k = self.blur_kernel if self.blur_kernel % 2 == 1 else self.blur_kernel + 1
        blurred = cv2.GaussianBlur(img_np, (k, k), self.blur_sigma)

        mask = np.zeros((h, w), dtype=bool)

        if self.ablation_mode == "roi":
            mask[y0:y1, x0:x1] = True
        elif self.ablation_mode == "non_roi":
            # Area-matched region above the ROI
            roi_area = (y1 - y0) * (x1 - x0)
            h_non = int(roi_area / (x1 - x0))
            y0_non = max(0, y0 - h_non)
            mask[y0_non:y0, x0:x1] = True

        out = img_np.copy()
        out[mask] = blurred[mask]
        return out

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")

        if self.ablation_mode != "full":
            img_np = np.array(img)
            img_np = self._apply_ablation(img_np)
            img = Image.fromarray(img_np)

        tensor = self.transform(img)
        return tensor, torch.tensor(label, dtype=torch.float32)

    @classmethod
    def from_roi_config_file(cls, data_dir: str, roi_json: str, **kwargs):
        with open(roi_json) as f:
            roi_config = json.load(f)
        return cls(data_dir=data_dir, roi_config=roi_config, **kwargs)
