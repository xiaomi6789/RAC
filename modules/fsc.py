from __future__ import annotations

"""FSC: the exact zero-parameter Fixed Statistical Calibration layer.

Frozen policy: ``global::gw030_soft010_block025_sat1005``.
The uint8 path intentionally matches LSUI Stage61 and the transferred UIEB
implementation. FSC is inference-only and has no learnable parameters.
"""

import cv2
import numpy as np
import torch
from torch import nn


FSC_CONSTANTS = {
    "grayworld": 0.03,
    "saturation": 1.005,
    "block_size": 10,
    "block_target": 0.3678794412,
    "block_blend": 0.025,
    "soft_range_amount": 0.10,
    "soft_range_target": 0.30,
    "soft_range_kernel": 5,
    "soft_range_sigma": 2.0,
}


def apply_fsc(rgb: np.ndarray) -> np.ndarray:
    """Apply FSC to one uint8 RGB HWC image and return uint8 RGB."""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError(f"expected uint8 RGB HxWx3, got {rgb.shape} {rgb.dtype}")
    x = rgb.astype(np.float32) / 255.0

    means = np.mean(x, axis=(0, 1))
    target = float(np.mean(means))
    gains = np.clip(target / np.maximum(means, 1e-4), 0.82, 1.18)
    corrected = x * gains.reshape(1, 1, 3)
    amount = float(FSC_CONSTANTS["grayworld"])
    x = np.clip((1.0 - amount) * x + amount * corrected, 0.0, 1.0)

    hsv = cv2.cvtColor(x, cv2.COLOR_RGB2HSV)
    hsv[..., 1] = np.clip(hsv[..., 1] * float(FSC_CONSTANTS["saturation"]), 0.0, 1.0)
    x = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

    block = int(FSC_CONSTANTS["block_size"])
    height = (x.shape[0] // block) * block
    width = (x.shape[1] // block) * block
    if height > 0 and width > 0:
        crop = x[:height, :width]
        blocks = crop.reshape(height // block, block, width // block, block, 3).transpose(0, 2, 1, 3, 4)
        minimum = np.min(blocks, axis=(2, 3, 4), keepdims=True)
        maximum = np.max(blocks, axis=(2, 3, 4), keepdims=True)
        center = 0.5 * (maximum + minimum)
        ratio = (maximum - minimum) / np.maximum(maximum + minimum, 1.0 / 255.0)
        desired = np.clip(float(FSC_CONSTANTS["block_target"]) / np.maximum(ratio, 1.0 / 255.0), 0.65, 1.80)
        scale = 1.0 + float(FSC_CONSTANTS["block_blend"]) * (desired - 1.0)
        adjusted = center + scale * (blocks - center)
        x = x.copy()
        x[:height, :width] = adjusted.transpose(0, 2, 1, 3, 4).reshape(height, width, 3)
        x = np.clip(x, 0.0, 1.0)

    gray = cv2.cvtColor(np.clip(x, 0.0, 1.0), cv2.COLOR_RGB2GRAY)
    kernel_size = int(FSC_CONSTANTS["soft_range_kernel"])
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    local_min = cv2.erode(gray, kernel)
    local_max = cv2.dilate(gray, kernel)
    local_ratio = (local_max - local_min) / np.maximum(local_max + local_min, 1.0 / 255.0)
    scale = np.clip(
        float(FSC_CONSTANTS["soft_range_target"]) / np.maximum(local_ratio, 1.0 / 255.0),
        0.75,
        1.55,
    )
    sigma = float(FSC_CONSTANTS["soft_range_sigma"])
    scale = cv2.GaussianBlur(scale, (0, 0), sigmaX=sigma, sigmaY=sigma)
    center = 0.5 * (local_max + local_min)
    adjusted_gray = center + scale * (gray - center)
    delta_gray = adjusted_gray - gray
    x = np.clip(x + float(FSC_CONSTANTS["soft_range_amount"]) * delta_gray[..., None], 0.0, 1.0)
    return np.rint(x * 255.0).astype(np.uint8)


class FixedStatisticalCalibration(nn.Module):
    """Frozen tensor wrapper around the exact uint8 FSC path.

    ``stage61_truncate`` matches ``torchvision.to_pil_image`` in the formal
    LSUI A0-tensor-to-PNG handoff. ``round`` is retained for the compact UIEB
    wrapper that quantizes with ``+0.5`` before converting to uint8.
    """

    def __init__(self, quantization: str = "stage61_truncate") -> None:
        super().__init__()
        if quantization not in {"stage61_truncate", "round"}:
            raise ValueError(f"unsupported FSC quantization: {quantization}")
        self.constants = dict(FSC_CONSTANTS)
        self.quantization = quantization

    @torch.no_grad()
    def forward(self, output: torch.Tensor) -> torch.Tensor:
        if output.ndim != 4 or output.shape[1] != 3:
            raise ValueError(f"expected NCHW RGB tensor, got {tuple(output.shape)}")
        device, dtype = output.device, output.dtype
        scaled = output.detach().clamp(0.0, 1.0).float().cpu().numpy() * 255.0
        if self.quantization == "round":
            scaled = scaled + 0.5
        quantized = scaled.astype(np.uint8)
        calibrated = [apply_fsc(chw.transpose(1, 2, 0)).transpose(2, 0, 1) for chw in quantized]
        stacked = np.stack(calibrated, axis=0).astype(np.float32) / 255.0
        return torch.from_numpy(stacked).to(device=device, dtype=dtype)

    def extra_repr(self) -> str:
        return (
            "policy=global::gw030_soft010_block025_sat1005, "
            f"quantization={self.quantization}, learnable_params=0"
        )


class RACWithFSC(nn.Module):
    """Complete RAC inference chain with the internal FSC tail enabled."""

    method_name = "RAC"

    def __init__(self, rac_backbone: nn.Module, quantization: str = "stage61_truncate") -> None:
        super().__init__()
        self.rac_backbone = rac_backbone
        self.fsc = FixedStatisticalCalibration(quantization=quantization)

    def forward(self, raw: torch.Tensor, base: torch.Tensor | None = None):
        if base is None:
            base = raw
        backbone_result = self.rac_backbone(raw, base)
        if isinstance(backbone_result, dict):
            pre_fsc = backbone_result["output"].clamp(0.0, 1.0)
            result = dict(backbone_result)
            result["output_pre_fsc"] = pre_fsc
            result["output"] = self.fsc(pre_fsc)
            return result
        return self.fsc(backbone_result.clamp(0.0, 1.0))
