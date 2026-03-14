"""
ELIAS — Eyelid Lesion Intelligent Analysis System
src/gradcam.py

Native PyTorch Grad-CAM implementation (no Captum dependency).
Targets ResNet-18 layer4 for spatial attention visualization.

Reference:
    Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks
    via Gradient-Based Localization," ICCV 2017.
"""

import os
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import EyelidDataset, IMAGENET_MEAN, IMAGENET_STD
from model import ELIASClassifier, build_model


# ── Grad-CAM Core ─────────────────────────────────────────────────────────────

class GradCAM:
    """
    Gradient-weighted Class Activation Mapping for binary classifiers.

    Hooks into the target layer to capture:
      - Forward pass feature maps (activations)
      - Backward pass gradients w.r.t. the binary logit
    """

    def __init__(self, model: ELIASClassifier):
        self.model = model
        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None
        self._hooks: List = []
        self._register_hooks()

    def _register_hooks(self):
        target_layer = self.model.get_layer4()

        def fwd_hook(module, inp, out):
            self._activations = out.detach()

        def bwd_hook(module, grad_in, grad_out):
            self._gradients = grad_out[0].detach()

        self._hooks.append(target_layer.register_forward_hook(fwd_hook))
        self._hooks.append(target_layer.register_full_backward_hook(bwd_hook))

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()

    def generate(self, image: torch.Tensor) -> Tuple[np.ndarray, float]:
        """
        Compute Grad-CAM heatmap for a single image.

        Args:
            image: Tensor of shape (1, 3, 224, 224), already normalized.

        Returns:
            heatmap: np.ndarray (224, 224) in [0, 1]
            prob:    predicted probability (sigmoid of logit)
        """
        self.model.eval()
        image = image.clone().requires_grad_(False)

        # Forward
        logit = self.model(image)          # (1, 1)
        prob  = torch.sigmoid(logit).item()

        # Backward on the single binary logit
        self.model.zero_grad()
        logit.backward()

        # Channel weights = global average pooled gradients
        grads  = self._gradients           # (1, C, H, W)
        acts   = self._activations         # (1, C, H, W)
        weights = grads.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)

        # Weighted sum + ReLU
        cam = (weights * acts).sum(dim=1, keepdim=True)  # (1, 1, H, W)
        cam = F.relu(cam)

        # Upsample to input resolution
        cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()

        # Min-max normalize per image
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        return cam, prob


# ── Visualization Utilities ───────────────────────────────────────────────────

def denormalize(tensor: torch.Tensor) -> np.ndarray:
    """Convert normalized tensor back to uint8 RGB image."""
    mean = np.array(IMAGENET_MEAN)
    std  = np.array(IMAGENET_STD)
    img  = tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
    img  = img * std + mean
    img  = np.clip(img * 255, 0, 255).astype(np.uint8)
    return img


def overlay_heatmap(
    img_rgb: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.45,
    colormap: int = cv2.COLORMAP_JET,
) -> np.ndarray:
    """
    Overlay Grad-CAM heatmap on the original image.

    Args:
        alpha: Heatmap transparency (0.45 matches training-side visualization).
    """
    heat_uint8 = (heatmap * 255).astype(np.uint8)
    heat_color = cv2.applyColorMap(heat_uint8, colormap)
    heat_color = cv2.cvtColor(heat_color, cv2.COLOR_BGR2RGB)

    overlay = (alpha * heat_color + (1 - alpha) * img_rgb).astype(np.uint8)
    return overlay


def save_triptych(
    img_rgb: np.ndarray,
    heatmap: np.ndarray,
    overlay: np.ndarray,
    save_path: str,
    title: str = "",
    prob: float = 0.0,
    true_label: int = -1,
):
    """Save original | heatmap | overlay triptych."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, img, ttl in zip(
        axes,
        [img_rgb, heatmap, overlay],
        ["Original", "Grad-CAM Mask", f"Overlay (p={prob:.3f})"],
    ):
        if img.ndim == 2:  # heatmap
            ax.imshow(img, cmap="jet", vmin=0, vmax=1)
        else:
            ax.imshow(img)
        ax.set_title(ttl, fontsize=10)
        ax.axis("off")

    label_str = "Epiblepharon" if true_label == 1 else "Control" if true_label == 0 else "?"
    fig.suptitle(f"{title}  |  True: {label_str}", fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()


# ── Main Visualization Script ─────────────────────────────────────────────────

def generate_gradcam_for_fold(
    checkpoint_path: str,
    data_dir: str,
    val_indices: List[int],
    output_dir: str,
    fold_idx: int,
    n_images: int = 8,
    device: str = "cpu",
):
    """Generate and save Grad-CAM triptychs for a validation fold."""
    out = Path(output_dir) / f"fold_{fold_idx + 1:02d}_gradcam"
    out.mkdir(parents=True, exist_ok=True)

    model = build_model(device=device)
    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state)

    val_ds = EyelidDataset(data_dir, indices=val_indices, split="val")
    loader = DataLoader(val_ds, batch_size=1, shuffle=False)

    gcam = GradCAM(model)
    count = 0

    for img_tensor, label_tensor in loader:
        if count >= n_images:
            break

        img_tensor = img_tensor.to(device)
        heatmap, prob = gcam.generate(img_tensor)

        img_rgb = denormalize(img_tensor)
        overlay = overlay_heatmap(img_rgb, heatmap, alpha=0.45)
        true_lbl = int(label_tensor.item())

        fname = f"fold{fold_idx+1:02d}_{count:03d}_label{true_lbl}_p{prob:.3f}.png"
        save_triptych(
            img_rgb, heatmap, overlay,
            save_path=str(out / fname),
            title=f"Fold {fold_idx+1} | #{count}",
            prob=prob,
            true_label=true_lbl,
        )
        count += 1

    gcam.remove_hooks()
    print(f"[GradCAM] Fold {fold_idx+1}: {count} triptychs saved → {out}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data_dir",   required=True)
    parser.add_argument("--output_dir", default="outputs/gradcam/")
    parser.add_argument("--n_images",   type=int, default=8)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ds = EyelidDataset(args.data_dir, split="val")
    all_idx = list(range(len(ds)))

    generate_gradcam_for_fold(
        checkpoint_path=args.checkpoint,
        data_dir=args.data_dir,
        val_indices=all_idx,
        output_dir=args.output_dir,
        fold_idx=0,
        n_images=args.n_images,
        device=device,
    )
