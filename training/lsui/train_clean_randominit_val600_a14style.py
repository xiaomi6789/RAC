from __future__ import annotations

import argparse
import csv
import inspect
import math
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from pytorch_msssim import ms_ssim as torch_ms_ssim
from pytorch_msssim import ssim as torch_ssim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms
from torchvision.transforms import functional as TVF

from ssuie_fdl import FDL
from ssuie_ssim import ssim as ssuie_ssim
from train_general_dadf_unet import (
    DADFGeneralUNet,
    edge_strength,
    laplacian_strength,
    load_tensor,
    luminance_detail,
    physical_maps,
    rgb_edge_strength,
    structure_context,
)


def read_names(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def resize_tensor(tensor: torch.Tensor, size: int) -> torch.Tensor:
    return F.interpolate(tensor.unsqueeze(0), size=(size, size), mode="bilinear", align_corners=False).squeeze(0)


def psnr_value(pred: torch.Tensor, ref: torch.Tensor) -> float:
    mse = torch.mean((pred - ref) ** 2).item()
    return 99.0 if mse <= 1e-12 else 10.0 * math.log10(1.0 / mse)


def rgb_to_y(x: torch.Tensor) -> torch.Tensor:
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def selected_ssim(
    pred: torch.Tensor,
    ref: torch.Tensor,
    impl: str,
    size_average: bool = True,
) -> torch.Tensor:
    if impl == "ssuie":
        return ssuie_ssim(pred.clamp(0, 1), ref.clamp(0, 1), size_average=size_average)
    if impl == "msssim":
        return torch_ssim(pred.clamp(0, 1), ref.clamp(0, 1), data_range=1.0, size_average=size_average)
    raise ValueError(f"Unsupported SSIM implementation: {impl}")


def charbonnier(pred: torch.Tensor, ref: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    return torch.mean(torch.sqrt((pred - ref) ** 2 + eps * eps))


class DepthwiseSeparableConv2d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dilation: int = 1) -> None:
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_ch,
            in_ch,
            3,
            padding=dilation,
            dilation=dilation,
            groups=in_ch,
            padding_mode="reflect",
        )
        self.pointwise = nn.Conv2d(in_ch, out_ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pointwise(self.depthwise(x))


def conv_gn_silu(in_ch: int, out_ch: int, width: int, *, separable: bool = False, dilation: int = 1) -> nn.Sequential:
    conv: nn.Module
    if separable:
        conv = DepthwiseSeparableConv2d(in_ch, out_ch, dilation=dilation)
    else:
        conv = nn.Conv2d(in_ch, out_ch, 3, padding=dilation, dilation=dilation, padding_mode="reflect")
    return nn.Sequential(conv, nn.GroupNorm(8, width), nn.SiLU(inplace=True))


def conv_gn(in_ch: int, out_ch: int, width: int, *, separable: bool = False, dilation: int = 1) -> nn.Sequential:
    conv: nn.Module
    if separable:
        conv = DepthwiseSeparableConv2d(in_ch, out_ch, dilation=dilation)
    else:
        conv = nn.Conv2d(in_ch, out_ch, 3, padding=dilation, dilation=dilation, padding_mode="reflect")
    return nn.Sequential(conv, nn.GroupNorm(8, width))


class SSIMStructureRefiner(nn.Module):
    def __init__(
        self,
        width: int = 64,
        scale: float = 0.12,
        gate_bias: float = -0.4,
        feature_version: str = "global_v2",
        kind: str = "standard",
    ) -> None:
        super().__init__()
        self.scale = scale
        if feature_version not in {"local_v1", "global_v2"}:
            raise ValueError("feature_version must be 'local_v1' or 'global_v2'")
        if kind not in {"standard", "separable"}:
            raise ValueError("kind must be 'standard' or 'separable'")
        self.feature_version = feature_version
        self.kind = kind
        in_ch = 46 if feature_version == "local_v1" else 84
        separable = kind == "separable"
        if separable:
            self.stem = nn.Sequential(
                conv_gn_silu(in_ch, width, width, separable=True),
                conv_gn_silu(width, width, width, separable=True),
            )
            self.dilated = nn.ModuleList(
                [
                    nn.Sequential(
                        conv_gn_silu(width, width, width, separable=True, dilation=dilation),
                        conv_gn(width, width, width, separable=True),
                    )
                    for dilation in (1, 2, 4)
                ]
            )
            self.low_context = nn.Sequential(
                conv_gn_silu(in_ch, width, width, separable=True),
                conv_gn_silu(width, width, width, separable=True),
            )
            self.fuse = nn.Sequential(
                nn.Conv2d(width * 2, width, 1),
                nn.GroupNorm(8, width),
                nn.SiLU(inplace=True),
                conv_gn_silu(width, width, width, separable=True),
            )
        else:
            self.stem = nn.Sequential(
                nn.Conv2d(in_ch, width, 3, padding=1, padding_mode="reflect"),
                nn.GroupNorm(8, width),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, width, 3, padding=1, padding_mode="reflect"),
                nn.GroupNorm(8, width),
                nn.SiLU(inplace=True),
            )
            self.dilated = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Conv2d(width, width, 3, padding=dilation, dilation=dilation, padding_mode="reflect"),
                        nn.GroupNorm(8, width),
                        nn.SiLU(inplace=True),
                        nn.Conv2d(width, width, 3, padding=1, padding_mode="reflect"),
                        nn.GroupNorm(8, width),
                    )
                    for dilation in (1, 2, 4)
                ]
            )
            self.low_context = nn.Sequential(
                nn.Conv2d(in_ch, width, 3, padding=1, padding_mode="reflect"),
                nn.GroupNorm(8, width),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, width, 3, padding=1, padding_mode="reflect"),
                nn.GroupNorm(8, width),
                nn.SiLU(inplace=True),
            )
            self.fuse = nn.Sequential(
                nn.Conv2d(width * 2, width, 1),
                nn.GroupNorm(8, width),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, width, 3, padding=1, padding_mode="reflect"),
                nn.GroupNorm(8, width),
                nn.SiLU(inplace=True),
            )
        self.out = nn.Conv2d(width, 4, 3, padding=1, padding_mode="reflect")
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        with torch.no_grad():
            self.out.bias[3] = gate_bias

    @staticmethod
    def broadcast_mean(x: torch.Tensor) -> torch.Tensor:
        return x.mean(dim=(2, 3), keepdim=True).expand_as(x)

    @staticmethod
    def broadcast_std(x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=(2, 3), keepdim=True)
        std = torch.sqrt(torch.mean((x - mean) ** 2, dim=(2, 3), keepdim=True) + 1e-6)
        return std.expand_as(x)

    @staticmethod
    def coord_maps(x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        yy = torch.linspace(-1.0, 1.0, h, device=x.device, dtype=x.dtype).view(1, 1, h, 1).expand(b, 1, h, w)
        xx = torch.linspace(-1.0, 1.0, w, device=x.device, dtype=x.dtype).view(1, 1, 1, w).expand(b, 1, h, w)
        return torch.cat([xx, yy], dim=1)

    @staticmethod
    def broadcast_channel_mean(x: torch.Tensor, height: int, width: int) -> torch.Tensor:
        return x.mean(dim=(2, 3), keepdim=True).expand(-1, -1, height, width)

    def features(self, raw: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
        raw_low = F.avg_pool2d(raw, 15, stride=1, padding=7)
        source_low = F.avg_pool2d(source, 15, stride=1, padding=7)
        diff = source - raw
        raw_phys = physical_maps(raw)
        source_phys = physical_maps(source)
        raw_struct = structure_context(raw)
        source_struct = structure_context(source)
        local = [
            raw,
            source,
            diff,
            raw_low,
            source_low,
            source_low - raw_low,
            raw_phys,
            source_phys,
            raw_struct,
            source_struct,
            rgb_edge_strength(raw),
            rgb_edge_strength(source),
            luminance_detail(raw, 9),
            luminance_detail(source, 9),
            laplacian_strength(raw),
            laplacian_strength(source),
        ]
        if self.feature_version == "local_v1":
            return torch.cat(local, dim=1)
        h, w = raw.shape[-2:]
        return torch.cat(
            [
                *local,
                self.coord_maps(raw),
                self.broadcast_mean(raw),
                self.broadcast_mean(source),
                self.broadcast_mean(diff),
                self.broadcast_std(raw),
                self.broadcast_std(source),
                self.broadcast_std(diff),
                self.broadcast_channel_mean(raw_phys, h, w),
                self.broadcast_channel_mean(source_phys, h, w),
                self.broadcast_channel_mean(raw_struct, h, w),
                self.broadcast_channel_mean(source_struct, h, w),
            ],
            dim=1,
        )

    def forward(self, raw: torch.Tensor, source: torch.Tensor) -> dict[str, torch.Tensor]:
        feat = self.features(raw, source)
        x = self.stem(feat)
        for block in self.dilated:
            x = x + block(x)
        low = F.avg_pool2d(feat, 3, stride=2, padding=1)
        low = self.low_context(low)
        low = F.interpolate(low, size=x.shape[-2:], mode="bilinear", align_corners=False)
        x = self.fuse(torch.cat([x, low], dim=1))
        residual_raw, gate_logits = torch.split(self.out(x), [3, 1], dim=1)
        gate = torch.sigmoid(gate_logits)
        residual = torch.tanh(residual_raw) * self.scale
        return {"residual": residual, "gate": gate}


class GlobalColorAffine(nn.Module):
    def __init__(self, width: int = 64, scale_limit: float = 0.08, bias_limit: float = 0.04) -> None:
        super().__init__()
        self.scale_limit = float(scale_limit)
        self.bias_limit = float(bias_limit)
        self.net = nn.Sequential(
            nn.Linear(18, width),
            nn.SiLU(inplace=True),
            nn.Linear(width, width),
            nn.SiLU(inplace=True),
            nn.Linear(width, 6),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    @staticmethod
    def stats(x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=(2, 3))
        std = torch.sqrt(torch.mean((x - mean[:, :, None, None]) ** 2, dim=(2, 3)) + 1e-6)
        return torch.cat([mean, std], dim=1)

    def forward(self, raw: torch.Tensor, source: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        diff = source - raw
        feat = torch.cat([self.stats(raw), self.stats(source), self.stats(diff)], dim=1)
        out = self.net(feat)
        scale_raw, bias_raw = torch.split(out, [3, 3], dim=1)
        scale = torch.tanh(scale_raw).view(-1, 3, 1, 1) * self.scale_limit
        bias = torch.tanh(bias_raw).view(-1, 3, 1, 1) * self.bias_limit
        return scale, bias


class RBLocalRefiner(nn.Module):
    def __init__(self, width: int = 32, scale: float = 0.08, gate_bias: float = -2.0) -> None:
        super().__init__()
        self.scale = float(scale)
        in_ch = 28
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, width, 3, padding=1, padding_mode="reflect"),
            nn.GroupNorm(8, width),
            nn.SiLU(inplace=True),
            nn.Conv2d(width, width, 3, padding=1, padding_mode="reflect"),
            nn.GroupNorm(8, width),
            nn.SiLU(inplace=True),
            nn.Conv2d(width, width, 3, padding=2, dilation=2, padding_mode="reflect"),
            nn.GroupNorm(8, width),
            nn.SiLU(inplace=True),
            nn.Conv2d(width, 3, 3, padding=1, padding_mode="reflect"),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        with torch.no_grad():
            self.net[-1].bias[2] = gate_bias

    def features(self, raw: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
        raw_low = F.avg_pool2d(raw, 15, stride=1, padding=7)
        source_low = F.avg_pool2d(source, 15, stride=1, padding=7)
        diff = source - raw
        return torch.cat(
            [
                raw,
                source,
                diff,
                raw_low,
                source_low,
                source_low - raw_low,
                rgb_edge_strength(raw),
                rgb_edge_strength(source),
                luminance_detail(raw, 9),
                luminance_detail(source, 9),
                laplacian_strength(raw),
                laplacian_strength(source),
            ],
            dim=1,
        )

    def forward(self, raw: torch.Tensor, source: torch.Tensor) -> dict[str, torch.Tensor]:
        residual_raw, gate_logits = torch.split(self.net(self.features(raw, source)), [2, 1], dim=1)
        return {
            "residual": torch.tanh(residual_raw) * self.scale,
            "gate": torch.sigmoid(gate_logits),
        }


class ResidualConvBlock(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1, padding_mode="reflect"),
            nn.GroupNorm(8, width),
            nn.SiLU(inplace=True),
            nn.Conv2d(width, width, 3, padding=1, padding_mode="reflect"),
            nn.GroupNorm(8, width),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(x + self.net(x), inplace=True)


class MultiScaleRGBRefiner(nn.Module):
    def __init__(self, width: int = 40, scale: float = 0.10, gate_bias: float = -2.0) -> None:
        super().__init__()
        self.scale = float(scale)
        in_ch = 28
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, width, 3, padding=1, padding_mode="reflect"),
            nn.GroupNorm(8, width),
            nn.SiLU(inplace=True),
            ResidualConvBlock(width),
        )
        self.down1 = nn.Sequential(
            nn.Conv2d(width, width, 3, stride=2, padding=1, padding_mode="reflect"),
            nn.GroupNorm(8, width),
            nn.SiLU(inplace=True),
            ResidualConvBlock(width),
        )
        self.down2 = nn.Sequential(
            nn.Conv2d(width, width, 3, stride=2, padding=1, padding_mode="reflect"),
            nn.GroupNorm(8, width),
            nn.SiLU(inplace=True),
            ResidualConvBlock(width),
        )
        self.up1 = nn.Sequential(
            nn.Conv2d(width * 2, width, 1),
            nn.GroupNorm(8, width),
            nn.SiLU(inplace=True),
            ResidualConvBlock(width),
        )
        self.up2 = nn.Sequential(
            nn.Conv2d(width * 2, width, 1),
            nn.GroupNorm(8, width),
            nn.SiLU(inplace=True),
            ResidualConvBlock(width),
        )
        self.out = nn.Conv2d(width, 4, 3, padding=1, padding_mode="reflect")
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        with torch.no_grad():
            self.out.bias[3] = gate_bias

    def features(self, raw: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
        raw_low = F.avg_pool2d(raw, 15, stride=1, padding=7)
        source_low = F.avg_pool2d(source, 15, stride=1, padding=7)
        diff = source - raw
        return torch.cat(
            [
                raw,
                source,
                diff,
                raw_low,
                source_low,
                source_low - raw_low,
                rgb_edge_strength(raw),
                rgb_edge_strength(source),
                luminance_detail(raw, 9),
                luminance_detail(source, 9),
                laplacian_strength(raw),
                laplacian_strength(source),
            ],
            dim=1,
        )

    def forward(self, raw: torch.Tensor, source: torch.Tensor) -> dict[str, torch.Tensor]:
        x0 = self.stem(self.features(raw, source))
        x1 = self.down1(x0)
        x2 = self.down2(x1)
        y1 = F.interpolate(x2, size=x1.shape[-2:], mode="bilinear", align_corners=False)
        y1 = self.up1(torch.cat([y1, x1], dim=1))
        y0 = F.interpolate(y1, size=x0.shape[-2:], mode="bilinear", align_corners=False)
        y0 = self.up2(torch.cat([y0, x0], dim=1))
        residual_raw, gate_logits = torch.split(self.out(y0), [3, 1], dim=1)
        return {
            "residual": torch.tanh(residual_raw) * self.scale,
            "gate": torch.sigmoid(gate_logits),
        }


class MicroStructureRefiner(nn.Module):
    def __init__(self, width: int = 16, scale: float = 0.035, gate_bias: float = -3.2) -> None:
        super().__init__()
        self.scale = float(scale)
        in_ch = 28
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, width, 1),
            nn.GroupNorm(4, width),
            nn.SiLU(inplace=True),
            DepthwiseSeparableConv2d(width, width),
            nn.GroupNorm(4, width),
            nn.SiLU(inplace=True),
            nn.Conv2d(width, 4, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        with torch.no_grad():
            self.net[-1].bias[3] = gate_bias

    def features(self, raw: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
        raw_low = F.avg_pool2d(raw, 15, stride=1, padding=7)
        source_low = F.avg_pool2d(source, 15, stride=1, padding=7)
        diff = source - raw
        return torch.cat(
            [
                raw,
                source,
                diff,
                raw_low,
                source_low,
                source_low - raw_low,
                rgb_edge_strength(raw),
                rgb_edge_strength(source),
                luminance_detail(raw, 9),
                luminance_detail(source, 9),
                laplacian_strength(raw),
                laplacian_strength(source),
            ],
            dim=1,
        )

    def forward(self, raw: torch.Tensor, source: torch.Tensor) -> dict[str, torch.Tensor]:
        residual_raw, gate_logits = torch.split(self.net(self.features(raw, source)), [3, 1], dim=1)
        return {
            "residual": torch.tanh(residual_raw) * self.scale,
            "gate": torch.sigmoid(gate_logits),
        }


class EndToEndSSIMRefinedDADF(nn.Module):
    def __init__(
        self,
        backbone: DADFGeneralUNet,
        refiner_width: int = 64,
        refiner_scale: float = 0.12,
        refiner_gate_bias: float = -0.4,
        refiner_feature_version: str = "global_v2",
        refiner_kind: str = "standard",
        freeze_backbone_forward: bool = False,
        refiner_protect_mode: str = "none",
        refiner_protect_strength: float = 0.0,
        refiner_protect_raw_span_thr: float = 0.32,
        refiner_protect_source_std_thr: float = 0.19,
        refiner_protect_lowtail_local_thr: float = 0.029,
        refiner_protect_slope: float = 32.0,
        refiner_protect_local_slope: float = 320.0,
        color_affine: bool = False,
        color_affine_width: int = 64,
        color_affine_scale_limit: float = 0.08,
        color_affine_bias_limit: float = 0.04,
        rb_local_refiner: bool = False,
        rb_local_width: int = 32,
        rb_local_scale: float = 0.08,
        rb_local_gate_bias: float = -2.0,
        ms_rgb_refiner: bool = False,
        ms_rgb_width: int = 40,
        ms_rgb_scale: float = 0.10,
        ms_rgb_gate_bias: float = -2.0,
        micro_structure_refiner: bool = False,
        micro_structure_width: int = 16,
        micro_structure_scale: float = 0.035,
        micro_structure_gate_bias: float = -3.2,
        aux_structure_refiner: bool = False,
        aux_structure_width: int = 40,
        aux_structure_scale: float = 0.055,
        aux_structure_gate_bias: float = -3.0,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.refiner = SSIMStructureRefiner(
            refiner_width,
            refiner_scale,
            refiner_gate_bias,
            refiner_feature_version,
            kind=refiner_kind,
        )
        self.color_affine = (
            GlobalColorAffine(color_affine_width, color_affine_scale_limit, color_affine_bias_limit)
            if color_affine
            else None
        )
        self.rb_local_refiner = RBLocalRefiner(rb_local_width, rb_local_scale, rb_local_gate_bias) if rb_local_refiner else None
        self.ms_rgb_refiner = MultiScaleRGBRefiner(ms_rgb_width, ms_rgb_scale, ms_rgb_gate_bias) if ms_rgb_refiner else None
        self.micro_structure_refiner = (
            MicroStructureRefiner(micro_structure_width, micro_structure_scale, micro_structure_gate_bias)
            if micro_structure_refiner
            else None
        )
        self.aux_structure_refiner = (
            SSIMStructureRefiner(
                aux_structure_width,
                aux_structure_scale,
                aux_structure_gate_bias,
                refiner_feature_version,
                kind="standard",
            )
            if aux_structure_refiner
            else None
        )
        self.freeze_backbone_forward = freeze_backbone_forward
        self.refiner_protect_mode = refiner_protect_mode
        self.refiner_protect_strength = float(refiner_protect_strength)
        self.refiner_protect_raw_span_thr = float(refiner_protect_raw_span_thr)
        self.refiner_protect_source_std_thr = float(refiner_protect_source_std_thr)
        self.refiner_protect_lowtail_local_thr = float(refiner_protect_lowtail_local_thr)
        self.refiner_protect_slope = float(refiner_protect_slope)
        self.refiner_protect_local_slope = float(refiner_protect_local_slope)

    def refiner_protect_multiplier(self, raw: torch.Tensor, source: torch.Tensor, result: dict[str, torch.Tensor]) -> torch.Tensor:
        if self.refiner_protect_mode != "high_color_contrast" or self.refiner_protect_strength <= 0.0:
            return torch.ones(raw.shape[0], 1, 1, 1, device=raw.device, dtype=raw.dtype)
        raw_means = raw.mean(dim=(2, 3))
        raw_span = (raw_means.max(dim=1).values - raw_means.min(dim=1).values).view(-1, 1, 1, 1)
        source_y = rgb_to_y(source)
        source_mean = source_y.mean(dim=(2, 3), keepdim=True)
        source_std = torch.sqrt(torch.mean((source_y - source_mean) ** 2, dim=(2, 3), keepdim=True) + 1e-6)
        raw_risk = torch.sigmoid((raw_span - self.refiner_protect_raw_span_thr) * self.refiner_protect_slope)
        source_risk = torch.sigmoid((source_std - self.refiner_protect_source_std_thr) * self.refiner_protect_slope)
        local_gate = result.get("low_tail_teacher_local_gate")
        if local_gate is None:
            local_risk = torch.ones_like(raw_risk)
        else:
            local_mean = local_gate.detach().float().mean(dim=(1, 2, 3), keepdim=True).to(dtype=raw.dtype)
            local_risk = torch.sigmoid(
                (local_mean - self.refiner_protect_lowtail_local_thr) * self.refiner_protect_local_slope
            )
        risk = raw_risk * source_risk * local_risk
        protect = 1.0 - self.refiner_protect_strength * risk
        return protect.clamp(0.0, 1.0)

    def forward(self, raw: torch.Tensor, base: torch.Tensor) -> dict[str, torch.Tensor]:
        if self.freeze_backbone_forward:
            with torch.no_grad():
                result = self.backbone(raw, base)
                source = result["output"].clamp(0, 1)
        else:
            result = self.backbone(raw, base)
            source = result["output"].clamp(0, 1)
        refined = self.refiner(raw, source)
        protect = self.refiner_protect_multiplier(raw, source, result)
        local_output = source + protect * refined["gate"] * refined["residual"]
        if self.color_affine is not None:
            color_scale, color_bias = self.color_affine(raw, local_output.clamp(0, 1))
            local_output = local_output + color_scale * local_output + color_bias
        if self.rb_local_refiner is not None:
            rb_refined = self.rb_local_refiner(raw, local_output.clamp(0, 1))
            rb_delta = torch.zeros_like(local_output)
            rb_delta[:, 0:1] = rb_refined["residual"][:, 0:1]
            rb_delta[:, 2:3] = rb_refined["residual"][:, 1:2]
            local_output = local_output + rb_refined["gate"] * rb_delta
        if self.ms_rgb_refiner is not None:
            ms_refined = self.ms_rgb_refiner(raw, local_output.clamp(0, 1))
            local_output = local_output + ms_refined["gate"] * ms_refined["residual"]
        if self.micro_structure_refiner is not None:
            micro_refined = self.micro_structure_refiner(raw, local_output.clamp(0, 1))
            local_output = local_output + micro_refined["gate"] * micro_refined["residual"]
        if self.aux_structure_refiner is not None:
            aux_refined = self.aux_structure_refiner(raw, local_output.clamp(0, 1))
            local_output = local_output + aux_refined["gate"] * aux_refined["residual"]
        output = torch.clamp(local_output, 0.0, 1.0)
        out = dict(result)
        out["pre_refine_output"] = source
        out["ssim_refiner_residual"] = refined["residual"]
        out["ssim_refiner_gate"] = refined["gate"]
        out["ssim_refiner_protect"] = protect
        if self.rb_local_refiner is not None:
            out["rb_local_refiner_residual"] = rb_refined["residual"]
            out["rb_local_refiner_gate"] = rb_refined["gate"]
        if self.ms_rgb_refiner is not None:
            out["ms_rgb_refiner_residual"] = ms_refined["residual"]
            out["ms_rgb_refiner_gate"] = ms_refined["gate"]
        if self.micro_structure_refiner is not None:
            out["micro_structure_refiner_residual"] = micro_refined["residual"]
            out["micro_structure_refiner_gate"] = micro_refined["gate"]
        if self.aux_structure_refiner is not None:
            out["aux_structure_refiner_residual"] = aux_refined["residual"]
            out["aux_structure_refiner_gate"] = aux_refined["gate"]
        out["output"] = output
        return out


class Test400Pairs(torch.utils.data.Dataset):
    def __init__(
        self,
        names: list[str],
        raw_dir: Path,
        ref_dir: Path,
        size: int,
        sample_weights: dict[str, float] | None = None,
        resize_mode: str = "tensor",
    ) -> None:
        self.names = [name for name in names if (raw_dir / name).exists() and (ref_dir / name).exists()]
        self.raw_dir = raw_dir
        self.ref_dir = ref_dir
        self.size = size
        self.sample_weights = sample_weights or {}
        self.resize_mode = resize_mode

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str]:
        name = self.names[idx]
        if self.resize_mode == "pil":
            with Image.open(self.raw_dir / name) as image:
                raw = TVF.to_tensor(TVF.resize(image.convert("RGB"), (self.size, self.size)))
            with Image.open(self.ref_dir / name) as image:
                ref = TVF.to_tensor(TVF.resize(image.convert("RGB"), (self.size, self.size)))
        else:
            raw = resize_tensor(load_tensor(self.raw_dir / name), self.size)
            ref = resize_tensor(load_tensor(self.ref_dir / name), self.size)
        weight = float(self.sample_weights.get(name, 1.0))
        return {"name": name, "raw": raw, "ref": ref, "sample_weight": torch.tensor(weight, dtype=torch.float32)}


def load_sample_weights(path: Path | None, column: str, min_weight: float, max_weight: float) -> dict[str, float]:
    if path is None:
        return {}
    out: dict[str, float] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        name_key = "image" if "image" in fieldnames else "name"
        if name_key not in fieldnames:
            raise ValueError(f"{path} must contain image/name column")
        if column not in fieldnames:
            raise ValueError(f"{path} must contain {column!r}")
        for row in reader:
            out[row[name_key]] = min(max(float(row[column]), min_weight), max_weight)
    return out


SCHEDULE_FLOAT_KEYS = {
    "lr",
    "refiner_lr",
    "weight_decay",
    "w_mse",
    "w_l1",
    "w_ssim",
    "w_ssim_floor",
    "ssim_floor_target",
    "ssim_floor_power",
    "w_rb_ssim",
    "w_ms_ssim",
    "w_y_mse",
    "w_rb_mse",
    "w_edge",
    "w_gate_l1",
    "w_lpips",
    "w_fdl",
    "grad_clip",
    "c20b_delta_alpha",
    "c20b_delta_weight_deepcore",
    "c20b_delta_weight_bridge",
    "c20b_delta_weight_aux",
    "c20b_delta_weight_stable",
    "c20b_delta_weight_default",
}

SCHEDULE_STRING_KEYS = {"score_mode", "ssim_impl"}


def load_epoch_schedule(path: Path | None) -> list[dict[str, str]]:
    if path is None:
        return []
    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if not row.get("start_epoch") or not row.get("end_epoch"):
                raise ValueError(f"{path} schedule rows must contain start_epoch and end_epoch")
            rows.append(row)
    return rows


def schedule_row_for_epoch(rows: list[dict[str, str]], epoch: int) -> dict[str, str] | None:
    for row in rows:
        start = int(row["start_epoch"])
        end = int(row["end_epoch"])
        if start <= epoch <= end:
            return row
    return None


def apply_epoch_schedule(args: argparse.Namespace, opt: torch.optim.Optimizer, rows: list[dict[str, str]], epoch: int) -> None:
    row = schedule_row_for_epoch(rows, epoch)
    if row is None:
        return
    changed: dict[str, float | str] = {"epoch": epoch}
    for key in SCHEDULE_FLOAT_KEYS:
        value = row.get(key, "")
        if value != "":
            parsed = float(value)
            setattr(args, key, parsed)
            changed[key] = parsed
    for key in SCHEDULE_STRING_KEYS:
        value = row.get(key, "")
        if value != "":
            setattr(args, key, value)
            changed[key] = value
    if "lr" in changed:
        base_lr = float(changed["lr"])
        for group in opt.param_groups:
            lr_scale = float(group.get("lr_scale", 1.0))
            freeze_until = int(group.get("stable_lr_freeze_until", 0))
            if freeze_until > 0 and epoch <= freeze_until:
                lr_scale = 0.0
            group["lr"] = base_lr * lr_scale
    if "weight_decay" in changed:
        for group in opt.param_groups:
            group["weight_decay"] = float(changed["weight_decay"])
    print({"epoch_schedule": changed}, flush=True)


def build_layerwise_param_groups(model: nn.Module, args: argparse.Namespace) -> list[dict[str, object]]:
    if args.layerwise_lr_policy != "deepcore_v1":
        return [{"params": [p for p in model.parameters() if p.requires_grad], "lr": args.lr, "lr_scale": 1.0, "group_name": "all"}]

    deepcore = {"mid", "enc3", "dec2"}
    bridge = {"enc2", "dec1"}
    aux = {
        "raw_fallback",
        "tail_local_router",
        "degradation_controller",
        "local_chroma",
        "raw_global_fallback",
        "degradation_color",
    }
    stable = {"enc1", "out", "gate"}
    buckets: dict[str, list[nn.Parameter]] = {
        "deepcore": [],
        "bridge": [],
        "aux": [],
        "stable": [],
        "default": [],
    }

    def root_name(name: str) -> str:
        for prefix in ("module.", "model.", "net.", "backbone."):
            if name.startswith(prefix):
                name = name[len(prefix) :]
        return name.split(".", 1)[0]

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        root = root_name(name)
        if root in deepcore:
            buckets["deepcore"].append(param)
        elif root in bridge:
            buckets["bridge"].append(param)
        elif root in aux:
            buckets["aux"].append(param)
        elif root in stable:
            buckets["stable"].append(param)
        else:
            buckets["default"].append(param)

    scales = {
        "deepcore": float(args.layerwise_deepcore_scale),
        "bridge": float(args.layerwise_bridge_scale),
        "aux": float(args.layerwise_aux_scale),
        "stable": float(args.layerwise_stable_scale),
        "default": float(args.layerwise_default_scale),
    }
    groups: list[dict[str, object]] = []
    summary: dict[str, dict[str, float | int]] = {}
    for group_name, params in buckets.items():
        if not params:
            continue
        lr_scale = scales[group_name]
        group: dict[str, object] = {
            "params": params,
            "lr": float(args.lr) * lr_scale,
            "lr_scale": lr_scale,
            "group_name": group_name,
        }
        if group_name == "stable" and int(args.layerwise_stable_freeze_epochs) > 0:
            group["stable_lr_freeze_until"] = int(args.layerwise_stable_freeze_epochs)
            group["lr"] = 0.0
        groups.append(group)
        summary[group_name] = {
            "tensors": len(params),
            "params": int(sum(p.numel() for p in params)),
            "lr_scale": lr_scale,
            "initial_lr": float(group["lr"]),
        }
    print({"layerwise_lr_policy": args.layerwise_lr_policy, "groups": summary}, flush=True)
    return groups


def module_root_name(name: str) -> str:
    for prefix in ("module.", "model.", "net.", "backbone."):
        if name.startswith(prefix):
            name = name[len(prefix) :]
    return name.split(".", 1)[0]


def trust_region_group_name(name: str) -> str:
    root = module_root_name(name)
    if root in {"mid", "enc3", "dec2"}:
        return "deepcore"
    if root in {"enc2", "dec1"}:
        return "bridge"
    if root in {
        "raw_fallback",
        "tail_local_router",
        "degradation_controller",
        "local_chroma",
        "raw_global_fallback",
        "degradation_color",
    }:
        return "aux"
    if root in {"enc1", "out", "gate"}:
        return "stable"
    return "default"


def build_trust_region_anchor(model: nn.Module, args: argparse.Namespace) -> dict[str, torch.Tensor]:
    if args.init_anchor_policy == "none":
        return {}
    anchor = {
        name: param.detach().clone()
        for name, param in model.named_parameters()
        if param.requires_grad
    }
    grouped: dict[str, int] = defaultdict(int)
    for name, tensor in anchor.items():
        grouped[trust_region_group_name(name)] += int(tensor.numel())
    print({"init_anchor_policy": args.init_anchor_policy, "anchor_params": grouped}, flush=True)
    return anchor


def trust_region_anchor_loss(
    model: nn.Module,
    args: argparse.Namespace,
    anchor: dict[str, torch.Tensor],
    epoch: int,
) -> torch.Tensor | None:
    if not anchor or args.init_anchor_policy == "none" or epoch < int(args.init_anchor_start_epoch):
        return None
    weights = {
        "deepcore": float(args.anchor_deepcore_weight),
        "bridge": float(args.anchor_bridge_weight),
        "aux": float(args.anchor_aux_weight),
        "stable": float(args.anchor_stable_weight),
        "default": float(args.anchor_default_weight),
    }
    total: torch.Tensor | None = None
    for name, param in model.named_parameters():
        if not param.requires_grad or name not in anchor:
            continue
        weight = weights.get(trust_region_group_name(name), weights["default"])
        if weight <= 0:
            continue
        ref = anchor[name].to(device=param.device, dtype=param.dtype)
        term = weight * torch.mean((param - ref) ** 2)
        total = term if total is None else total + term
    return total


def portable_metadata(value: object) -> object:
    """Convert argparse metadata to weights-only-safe built-in containers."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): portable_metadata(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [portable_metadata(item) for item in value]
    if isinstance(value, list):
        return [portable_metadata(item) for item in value]
    return value


def load_guidance_state(checkpoint: Path) -> dict[str, torch.Tensor]:
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state: object = ckpt
    if isinstance(ckpt, dict):
        for key in ("state_dict", "model", "model_state_dict", "ema", "net", "params"):
            maybe = ckpt.get(key)
            if isinstance(maybe, dict):
                state = maybe
                break
    if not isinstance(state, dict):
        raise ValueError(f"Could not find tensor state in {checkpoint}")
    out: dict[str, torch.Tensor] = {}
    for name, value in state.items():
        if not torch.is_tensor(value):
            continue
        clean = str(name)
        for prefix in ("module.", "model.", "net."):
            if clean.startswith(prefix):
                clean = clean[len(prefix) :]
        out[clean] = value.detach().cpu().float()
    return out


def build_c20b_delta_guide(model: nn.Module, args: argparse.Namespace) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    if args.c20b_delta_guide_policy == "none":
        return {}
    if args.c20b_delta_target_checkpoint is None or args.c20b_delta_origin_checkpoint is None:
        raise ValueError("C20B delta guidance requires both --c20b-delta-origin-checkpoint and --c20b-delta-target-checkpoint")
    origin_state = load_guidance_state(args.c20b_delta_origin_checkpoint)
    target_state = load_guidance_state(args.c20b_delta_target_checkpoint)
    guide: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    grouped: dict[str, int] = defaultdict(int)
    missing: list[str] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        clean = module_root_name(name)
        state_name = name
        for prefix in ("module.", "model.", "net."):
            if state_name.startswith(prefix):
                state_name = state_name[len(prefix) :]
        if state_name not in origin_state or state_name not in target_state:
            missing.append(state_name)
            continue
        origin = origin_state[state_name]
        target = target_state[state_name]
        if tuple(origin.shape) != tuple(param.shape) or tuple(target.shape) != tuple(param.shape):
            missing.append(state_name)
            continue
        guide[name] = (origin, target)
        grouped[trust_region_group_name(name)] += int(param.numel())
    if missing:
        print({"c20b_delta_guide_missing": len(missing), "examples": missing[:10]}, flush=True)
    print(
        {
            "c20b_delta_guide_policy": args.c20b_delta_guide_policy,
            "origin": str(args.c20b_delta_origin_checkpoint),
            "target": str(args.c20b_delta_target_checkpoint),
            "guided_params": grouped,
        },
        flush=True,
    )
    return guide


def c20b_delta_guidance_loss(
    model: nn.Module,
    args: argparse.Namespace,
    guide: dict[str, tuple[torch.Tensor, torch.Tensor]],
    epoch: int,
) -> torch.Tensor | None:
    if not guide or args.c20b_delta_guide_policy == "none" or epoch < int(args.c20b_delta_start_epoch):
        return None
    alpha = float(args.c20b_delta_alpha)
    weights = {
        "deepcore": float(args.c20b_delta_weight_deepcore),
        "bridge": float(args.c20b_delta_weight_bridge),
        "aux": float(args.c20b_delta_weight_aux),
        "stable": float(args.c20b_delta_weight_stable),
        "default": float(args.c20b_delta_weight_default),
    }
    total: torch.Tensor | None = None
    for name, param in model.named_parameters():
        if not param.requires_grad or name not in guide:
            continue
        weight = weights.get(trust_region_group_name(name), weights["default"])
        if weight <= 0:
            continue
        origin, target = guide[name]
        origin = origin.to(device=param.device, dtype=param.dtype)
        target = target.to(device=param.device, dtype=param.dtype)
        desired = origin + alpha * (target - origin)
        term = weight * torch.mean((param - desired) ** 2)
        total = term if total is None else total + term
    return total


RAC_FIXED_FEATURE_ARGS: dict[str, object] = {
    "tail_local_structure_router": True,
    "tail_local_router_bias": -4.0,
    "degradation_guided_controller": True,
    "degradation_color_head": True,
    "local_chroma_head": True,
    "raw_fallback_head": True,
    "raw_fallback_gate_bias": -4.0,
    "raw_global_fallback_head": True,
    "raw_global_fallback_gate_bias": -4.5,
}


def build_model(checkpoint: Path, device: str, args: argparse.Namespace) -> tuple[nn.Module, dict[str, object], dict[str, object]]:
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    saved_args = ckpt.get(
        "architecture",
        ckpt.get("base_args", ckpt.get("args", {})),
    )
    if not isinstance(saved_args, dict):
        saved_args = vars(saved_args)
    kwargs: dict[str, object] = {}
    for name, param in inspect.signature(DADFGeneralUNet.__init__).parameters.items():
        if name == "self":
            continue
        if name in saved_args:
            kwargs[name] = saved_args[name]
        elif name in RAC_FIXED_FEATURE_ARGS:
            kwargs[name] = RAC_FIXED_FEATURE_ARGS[name]
        elif param.default is not inspect.Parameter.empty:
            kwargs[name] = param.default
    base_overrides: dict[str, object] = {}
    native_override_map = {
        "base_residual_scale": "residual_scale",
        "base_tail_local_router_scale": "tail_local_router_scale",
        "base_tail_local_router_bias": "tail_local_router_bias",
        "base_degradation_controller_scale": "degradation_controller_scale",
        "base_degradation_gate_scale": "degradation_gate_scale",
        "base_degradation_gain_scale": "degradation_gain_scale",
        "base_degradation_bias_scale": "degradation_bias_scale",
        "base_degradation_sat_scale": "degradation_sat_scale",
        "base_local_chroma_scale": "local_chroma_scale",
        "base_local_chroma_edge_suppress": "local_chroma_edge_suppress",
        "base_local_chroma_edge_floor": "local_chroma_edge_floor",
        "base_local_chroma_tail_boost": "local_chroma_tail_boost",
        "base_raw_fallback_scale": "raw_fallback_scale",
        "base_raw_fallback_gate_bias": "raw_fallback_gate_bias",
        "base_raw_fallback_delta_scale": "raw_fallback_delta_scale",
        "base_raw_fallback_tail_scale": "raw_fallback_tail_scale",
        "base_raw_fallback_edge_scale": "raw_fallback_edge_scale",
        "base_raw_global_fallback_scale": "raw_global_fallback_scale",
        "base_raw_global_fallback_gate_bias": "raw_global_fallback_gate_bias",
    }
    for arg_name, key in native_override_map.items():
        value = getattr(args, arg_name, None)
        if value is not None:
            base_overrides[key] = float(value)
    if bool(getattr(args, "base_low_score_repair_adapter", False)):
        base_overrides.update(
            {
                "low_score_repair_adapter": True,
                "low_score_repair_color_scale": float(args.base_low_score_repair_color_scale),
                "low_score_repair_detail_scale": float(args.base_low_score_repair_detail_scale),
                "low_score_repair_gate_bias": float(args.base_low_score_repair_gate_bias),
                "low_score_repair_gate_floor": float(args.base_low_score_repair_gate_floor),
                "low_score_repair_hidden": int(args.base_low_score_repair_hidden),
                "low_score_repair_post_output": bool(args.base_low_score_repair_post_output),
                "low_score_repair_risk_scale": float(args.base_low_score_repair_risk_scale),
            }
        )
    if bool(getattr(args, "base_low_tail_teacher_expert", False)):
        base_overrides.update(
            {
                "low_tail_teacher_expert": True,
                "low_tail_teacher_hidden": int(args.base_low_tail_teacher_hidden),
                "low_tail_teacher_low_scale": float(args.base_low_tail_teacher_low_scale),
                "low_tail_teacher_detail_scale": float(args.base_low_tail_teacher_detail_scale),
                "low_tail_teacher_gate_bias": float(args.base_low_tail_teacher_gate_bias),
                "low_tail_teacher_gate_scale": float(args.base_low_tail_teacher_gate_scale),
                "low_tail_teacher_risk_scale": float(args.base_low_tail_teacher_risk_scale),
                "low_tail_teacher_source_quality_guard": bool(args.base_low_tail_teacher_source_quality_guard),
                "low_tail_teacher_source_quality_min_keep": float(args.base_low_tail_teacher_source_quality_min_keep),
                "low_tail_teacher_source_quality_scale": float(args.base_low_tail_teacher_source_quality_scale),
                "low_tail_teacher_source_quality_power": float(args.base_low_tail_teacher_source_quality_power),
                "low_tail_teacher_global_router": bool(args.base_low_tail_teacher_global_router),
                "low_tail_teacher_global_stat_pool": bool(args.base_low_tail_teacher_global_stat_pool),
                "low_tail_teacher_global_hidden": int(args.base_low_tail_teacher_global_hidden),
                "low_tail_teacher_global_gate_bias": float(args.base_low_tail_teacher_global_gate_bias),
                "low_tail_teacher_global_gate_scale": float(args.base_low_tail_teacher_global_gate_scale),
                "low_tail_teacher_global_min_gate": float(args.base_low_tail_teacher_global_min_gate),
                "low_tail_teacher_accept_router": bool(args.base_low_tail_teacher_accept_router),
                "low_tail_teacher_accept_gate_bias": float(args.base_low_tail_teacher_accept_gate_bias),
                "low_tail_teacher_accept_min_keep": float(args.base_low_tail_teacher_accept_min_keep),
            }
        )
    if bool(getattr(args, "base_image_category_raw_router", False)):
        base_overrides.update(
            {
                "image_category_raw_router": True,
                "image_category_raw_router_hidden": int(args.base_image_category_raw_router_hidden),
                "image_category_low_bias": float(args.base_image_category_low_bias),
                "image_category_high_bias": float(args.base_image_category_high_bias),
                "image_category_normal_bias": float(args.base_image_category_normal_bias),
                "image_category_low_gate_boost": float(args.base_image_category_low_gate_boost),
                "image_category_low_gate_floor": float(args.base_image_category_low_gate_floor),
                "image_category_high_gate_suppress": float(args.base_image_category_high_gate_suppress),
                "image_category_high_preserve_scale": float(args.base_image_category_high_preserve_scale),
                "image_category_independent_sigmoid": bool(args.base_image_category_independent_sigmoid),
                "image_category_raw_router_replace_logits": bool(args.base_image_category_raw_router_replace_logits),
            }
        )
    if bool(getattr(args, "base_image_category_router", False)):
        base_overrides.update(
            {
                "image_category_router": True,
                "image_category_router_hidden": int(args.base_image_category_router_hidden),
                "image_category_low_bias": float(args.base_image_category_low_bias),
                "image_category_high_bias": float(args.base_image_category_high_bias),
                "image_category_normal_bias": float(args.base_image_category_normal_bias),
                "image_category_low_gate_boost": float(args.base_image_category_low_gate_boost),
                "image_category_low_gate_floor": float(args.base_image_category_low_gate_floor),
                "image_category_high_gate_suppress": float(args.base_image_category_high_gate_suppress),
                "image_category_high_preserve_scale": float(args.base_image_category_high_preserve_scale),
                "image_category_independent_sigmoid": bool(args.base_image_category_independent_sigmoid),
                "image_category_raw_router_replace_logits": bool(args.base_image_category_raw_router_replace_logits),
            }
        )
    if bool(getattr(args, "base_dual_structure_decoder", False)):
        base_overrides.update(
            {
                "dual_structure_decoder": True,
                "structure_scale": float(args.base_structure_scale),
            }
        )
    if bool(getattr(args, "base_structure_head", False)):
        base_overrides.update(
            {
                "structure_head": True,
                "structure_scale": float(args.base_structure_scale),
                "contrast_aware_head": bool(args.base_contrast_aware_head),
            }
        )
    if bool(getattr(args, "base_depth_aware_structure_gate", False)):
        base_overrides.update(
            {
                "depth_aware_structure_gate": True,
                "depth_structure_scale": float(args.base_depth_structure_scale),
            }
        )
    if bool(getattr(args, "base_decoder_structure_fusion", False)):
        base_overrides["decoder_structure_fusion"] = True
    if bool(getattr(args, "base_structure_pyramid", False)):
        base_overrides["structure_pyramid"] = True
    if bool(getattr(args, "base_gated_skip_fusion", False)):
        base_overrides["gated_skip_fusion"] = True
    if bool(getattr(args, "base_edge_preserving_skip_fusion", False)):
        base_overrides.update(
            {
                "edge_preserving_skip_fusion": True,
                "edge_skip_scale": float(args.base_edge_skip_scale),
            }
        )
    if bool(getattr(args, "base_decoder_accept_structure_adapter", False)):
        base_overrides.update(
            {
                "decoder_accept_structure_adapter": True,
                "decoder_accept_width": int(args.base_decoder_accept_width),
                "decoder_accept_scale": float(args.base_decoder_accept_scale),
                "decoder_accept_gate_bias": float(args.base_decoder_accept_gate_bias),
                "decoder_accept_gate_scale": float(args.base_decoder_accept_gate_scale),
                "decoder_accept_min_gate": float(args.base_decoder_accept_min_gate),
                "decoder_accept_pool": int(args.base_decoder_accept_pool),
                "decoder_accept_color_guard_scale": float(args.base_decoder_accept_color_guard_scale),
                "decoder_accept_color_guard_min_keep": float(args.base_decoder_accept_color_guard_min_keep),
            }
        )
    if bool(getattr(args, "base_rgb_structure_head", False)):
        base_overrides.update(
            {
                "rgb_structure_head": True,
                "rgb_structure_scale": float(args.base_rgb_structure_scale),
                "rgb_structure_gate_bias": float(args.base_rgb_structure_gate_bias),
                "rgb_structure_color_guard": bool(args.base_rgb_structure_color_guard),
                "rgb_structure_color_guard_scale": float(args.base_rgb_structure_color_guard_scale),
                "rgb_structure_color_guard_min_keep": float(args.base_rgb_structure_color_guard_min_keep),
                "rgb_structure_color_guard_pool": int(args.base_rgb_structure_color_guard_pool),
                "rgb_structure_water_risk": bool(args.base_rgb_structure_water_risk),
                "rgb_structure_water_risk_scale": float(args.base_rgb_structure_water_risk_scale),
                "rgb_structure_water_risk_pool": int(args.base_rgb_structure_water_risk_pool),
                "rgb_structure_hard_risk_boost": bool(args.base_rgb_structure_hard_risk_boost),
                "rgb_structure_hard_risk_scale": float(args.base_rgb_structure_hard_risk_scale),
                "rgb_structure_hard_risk_pool": int(args.base_rgb_structure_hard_risk_pool),
                "rgb_structure_hard_guard_relief": float(args.base_rgb_structure_hard_guard_relief),
                "rgb_structure_hard_gate_floor": float(args.base_rgb_structure_hard_gate_floor),
                "rgb_structure_luma_detail_mode": bool(args.base_rgb_structure_luma_detail_mode),
                "rgb_structure_luma_detail_pool": int(args.base_rgb_structure_luma_detail_pool),
                "rgb_structure_raw_detail_mode": bool(args.base_rgb_structure_raw_detail_mode),
                "rgb_structure_raw_detail_pool": int(args.base_rgb_structure_raw_detail_pool),
                "rgb_structure_raw_detail_clip": float(args.base_rgb_structure_raw_detail_clip),
            }
        )
    if bool(getattr(args, "base_raw_structure_anchor_head", False)):
        base_overrides.update(
            {
                "raw_structure_anchor_head": True,
                "raw_structure_anchor_scale": float(args.base_raw_structure_anchor_scale),
                "raw_structure_anchor_gate_bias": float(args.base_raw_structure_anchor_gate_bias),
                "raw_structure_anchor_gate_scale": float(args.base_raw_structure_anchor_gate_scale),
                "raw_structure_anchor_min_gate": float(args.base_raw_structure_anchor_min_gate),
                "raw_structure_anchor_pool": int(args.base_raw_structure_anchor_pool),
                "raw_structure_anchor_detail_clip": float(args.base_raw_structure_anchor_detail_clip),
                "raw_structure_anchor_color_guard_scale": float(args.base_raw_structure_anchor_color_guard_scale),
                "raw_structure_anchor_color_guard_min_keep": float(args.base_raw_structure_anchor_color_guard_min_keep),
            }
        )
    if bool(getattr(args, "base_detail_confidence_feature_fusion", False)):
        base_overrides.update(
            {
                "detail_confidence_feature_fusion": True,
                "detail_confidence_feature_scale": float(args.base_detail_confidence_feature_scale),
                "detail_confidence_feature_gate_bias": float(args.base_detail_confidence_feature_gate_bias),
            }
        )
    if bool(getattr(args, "base_feature_stable_native_branches", False)):
        base_overrides.update(
            {
                "feature_stable_native_branches": True,
                "feature_stable_native_branch_scale": float(args.base_feature_stable_native_branch_scale),
                "feature_stable_native_min_keep": float(args.base_feature_stable_native_min_keep),
                "feature_stable_residual_pool": int(args.base_feature_stable_residual_pool),
            }
        )
    if bool(getattr(args, "base_detail_skip_fusion_head", False)):
        base_overrides.update(
            {
                "detail_skip_fusion_head": True,
                "detail_skip_scale": float(args.base_detail_skip_scale),
                "detail_skip_gate_bias": float(args.base_detail_skip_gate_bias),
            }
        )
    if bool(getattr(args, "base_edge_gap_refine_head", False)):
        base_overrides.update(
            {
                "edge_gap_refine_head": True,
                "edge_gap_refine_scale": float(args.base_edge_gap_refine_scale),
                "edge_gap_refine_gate_bias": float(args.base_edge_gap_refine_gate_bias),
            }
        )
    if bool(getattr(args, "base_laplacian_refine_head", False)):
        base_overrides.update(
            {
                "laplacian_refine_head": True,
                "laplacian_refine_scale": float(args.base_laplacian_refine_scale),
                "laplacian_refine_gate_bias": float(args.base_laplacian_refine_gate_bias),
            }
        )
    if base_overrides:
        for key, value in base_overrides.items():
            if key in kwargs:
                kwargs[key] = value
        saved_args = dict(saved_args)
        saved_args.update(base_overrides)
        print({"base_overrides": base_overrides}, flush=True)
    model_state = ckpt.get("state_dict", ckpt.get("model"))
    if not isinstance(model_state, dict):
        raise ValueError(f"Checkpoint lacks a state dictionary: {checkpoint}")
    saved_refiner_args = ckpt.get("refiner_args", {})
    if not isinstance(saved_refiner_args, dict):
        saved_refiner_args = vars(saved_refiner_args)
    is_wrapper_state = any(str(key).startswith("backbone.") for key in model_state)
    expand_local_to_global = bool(args.expand_local_refiner_to_global)
    if is_wrapper_state and expand_local_to_global:
        refiner_width = int(args.refiner_width)
        refiner_scale = float(args.refiner_scale)
        refiner_gate_bias = float(args.refiner_gate_bias)
        inferred_feature_version = str(args.refiner_feature_version)
    else:
        refiner_width = int(saved_refiner_args.get("refiner_width", args.refiner_width)) if is_wrapper_state else int(args.refiner_width)
        refiner_scale = float(saved_refiner_args.get("refiner_scale", args.refiner_scale)) if is_wrapper_state else float(args.refiner_scale)
        refiner_gate_bias = (
            float(saved_refiner_args.get("refiner_gate_bias", args.refiner_gate_bias)) if is_wrapper_state else float(args.refiner_gate_bias)
        )
        inferred_feature_version = str(saved_refiner_args.get("refiner_feature_version", args.refiner_feature_version))
    refiner_kind = str(saved_refiner_args.get("refiner_kind", "standard")) if is_wrapper_state else str(args.refiner_kind)
    if args.refiner_kind != "standard":
        refiner_kind = str(args.refiner_kind)
    stem_weight = model_state.get("refiner.stem.0.weight")
    if stem_weight is not None and not expand_local_to_global:
        stem_in_ch = int(stem_weight.shape[1])
        refiner_width = int(stem_weight.shape[0])
        if stem_in_ch == 46:
            inferred_feature_version = "local_v1"
        elif stem_in_ch == 84:
            inferred_feature_version = "global_v2"
        else:
            raise ValueError(f"unsupported refiner input channels: {stem_in_ch}")
    if getattr(args, "force_refiner_scale", None) is not None:
        refiner_scale = float(args.force_refiner_scale)
    if getattr(args, "force_refiner_gate_bias", None) is not None:
        refiner_gate_bias = float(args.force_refiner_gate_bias)
    if getattr(args, "force_refiner_width", None) is not None:
        refiner_width = int(args.force_refiner_width)
    refiner_args = {
        "refiner_width": refiner_width,
        "refiner_scale": refiner_scale,
        "refiner_gate_bias": refiner_gate_bias,
        "refiner_feature_version": inferred_feature_version,
        "refiner_kind": refiner_kind,
    }
    has_color_affine_state = any(str(key).startswith("color_affine.") for key in model_state)
    use_color_affine = bool(
        not bool(getattr(args, "drop_color_affine", False))
        and (saved_refiner_args.get("color_affine", False) or args.color_affine or has_color_affine_state)
    )
    color_affine_width = int(saved_refiner_args.get("color_affine_width", args.color_affine_width))
    color_affine_scale_limit = float(saved_refiner_args.get("color_affine_scale_limit", args.color_affine_scale_limit))
    color_affine_bias_limit = float(saved_refiner_args.get("color_affine_bias_limit", args.color_affine_bias_limit))
    has_rb_local_state = any(str(key).startswith("rb_local_refiner.") for key in model_state)
    use_rb_local_refiner = bool(
        not bool(getattr(args, "drop_rb_local_refiner", False))
        and (saved_refiner_args.get("rb_local_refiner", False) or args.rb_local_refiner or has_rb_local_state)
    )
    rb_local_width = int(saved_refiner_args.get("rb_local_width", args.rb_local_width))
    rb_local_scale = float(saved_refiner_args.get("rb_local_scale", args.rb_local_scale))
    rb_local_gate_bias = float(saved_refiner_args.get("rb_local_gate_bias", args.rb_local_gate_bias))
    if getattr(args, "force_rb_local_scale", None) is not None:
        rb_local_scale = float(args.force_rb_local_scale)
    if getattr(args, "force_rb_local_gate_bias", None) is not None:
        rb_local_gate_bias = float(args.force_rb_local_gate_bias)
    has_ms_rgb_state = any(str(key).startswith("ms_rgb_refiner.") for key in model_state)
    use_ms_rgb_refiner = bool(
        not bool(getattr(args, "drop_ms_rgb_refiner", False))
        and (saved_refiner_args.get("ms_rgb_refiner", False) or args.ms_rgb_refiner or has_ms_rgb_state)
    )
    ms_rgb_width = int(saved_refiner_args.get("ms_rgb_width", args.ms_rgb_width))
    ms_rgb_scale = float(saved_refiner_args.get("ms_rgb_scale", args.ms_rgb_scale))
    ms_rgb_gate_bias = float(saved_refiner_args.get("ms_rgb_gate_bias", args.ms_rgb_gate_bias))
    if getattr(args, "force_ms_rgb_scale", None) is not None:
        ms_rgb_scale = float(args.force_ms_rgb_scale)
    if getattr(args, "force_ms_rgb_gate_bias", None) is not None:
        ms_rgb_gate_bias = float(args.force_ms_rgb_gate_bias)
    refiner_protect_mode = str(saved_refiner_args.get("refiner_protect_mode", args.refiner_protect_mode))
    refiner_protect_strength = float(saved_refiner_args.get("refiner_protect_strength", args.refiner_protect_strength))
    refiner_protect_raw_span_thr = float(saved_refiner_args.get("refiner_protect_raw_span_thr", args.refiner_protect_raw_span_thr))
    refiner_protect_source_std_thr = float(saved_refiner_args.get("refiner_protect_source_std_thr", args.refiner_protect_source_std_thr))
    refiner_protect_lowtail_local_thr = float(
        saved_refiner_args.get("refiner_protect_lowtail_local_thr", args.refiner_protect_lowtail_local_thr)
    )
    refiner_protect_slope = float(saved_refiner_args.get("refiner_protect_slope", args.refiner_protect_slope))
    refiner_protect_local_slope = float(saved_refiner_args.get("refiner_protect_local_slope", args.refiner_protect_local_slope))
    if args.refiner_protect_mode != "none" or args.refiner_protect_strength > 0.0:
        refiner_protect_mode = str(args.refiner_protect_mode)
        refiner_protect_strength = float(args.refiner_protect_strength)
        refiner_protect_raw_span_thr = float(args.refiner_protect_raw_span_thr)
        refiner_protect_source_std_thr = float(args.refiner_protect_source_std_thr)
        refiner_protect_lowtail_local_thr = float(args.refiner_protect_lowtail_local_thr)
        refiner_protect_slope = float(args.refiner_protect_slope)
        refiner_protect_local_slope = float(args.refiner_protect_local_slope)
    refiner_args.update(
        {
            "refiner_protect_mode": refiner_protect_mode,
            "refiner_protect_strength": refiner_protect_strength,
            "refiner_protect_raw_span_thr": refiner_protect_raw_span_thr,
            "refiner_protect_source_std_thr": refiner_protect_source_std_thr,
            "refiner_protect_lowtail_local_thr": refiner_protect_lowtail_local_thr,
            "refiner_protect_slope": refiner_protect_slope,
            "refiner_protect_local_slope": refiner_protect_local_slope,
        }
    )
    if use_color_affine:
        refiner_args.update(
            {
                "color_affine": True,
                "color_affine_width": color_affine_width,
                "color_affine_scale_limit": color_affine_scale_limit,
                "color_affine_bias_limit": color_affine_bias_limit,
            }
        )
    if use_rb_local_refiner:
        refiner_args.update(
            {
                "rb_local_refiner": True,
                "rb_local_width": rb_local_width,
                "rb_local_scale": rb_local_scale,
                "rb_local_gate_bias": rb_local_gate_bias,
            }
        )
    if use_ms_rgb_refiner:
        refiner_args.update(
            {
                "ms_rgb_refiner": True,
                "ms_rgb_width": ms_rgb_width,
                "ms_rgb_scale": ms_rgb_scale,
                "ms_rgb_gate_bias": ms_rgb_gate_bias,
            }
        )
    has_micro_structure_state = any(str(key).startswith("micro_structure_refiner.") for key in model_state)
    use_micro_structure_refiner = bool(
        saved_refiner_args.get("micro_structure_refiner", False)
        or args.micro_structure_refiner
        or has_micro_structure_state
    )
    micro_structure_width = int(saved_refiner_args.get("micro_structure_width", args.micro_structure_width))
    micro_structure_scale = float(saved_refiner_args.get("micro_structure_scale", args.micro_structure_scale))
    micro_structure_gate_bias = float(saved_refiner_args.get("micro_structure_gate_bias", args.micro_structure_gate_bias))
    if use_micro_structure_refiner:
        refiner_args.update(
            {
                "micro_structure_refiner": True,
                "micro_structure_width": micro_structure_width,
                "micro_structure_scale": micro_structure_scale,
                "micro_structure_gate_bias": micro_structure_gate_bias,
            }
        )
    has_aux_structure_state = any(str(key).startswith("aux_structure_refiner.") for key in model_state)
    use_aux_structure_refiner = bool(
        saved_refiner_args.get("aux_structure_refiner", False)
        or args.aux_structure_refiner
        or has_aux_structure_state
    )
    aux_structure_width = int(saved_refiner_args.get("aux_structure_width", args.aux_structure_width))
    aux_structure_scale = float(saved_refiner_args.get("aux_structure_scale", args.aux_structure_scale))
    aux_structure_gate_bias = float(saved_refiner_args.get("aux_structure_gate_bias", args.aux_structure_gate_bias))
    if use_aux_structure_refiner:
        refiner_args.update(
            {
                "aux_structure_refiner": True,
                "aux_structure_width": aux_structure_width,
                "aux_structure_scale": aux_structure_scale,
                "aux_structure_gate_bias": aux_structure_gate_bias,
            }
        )
    if args.ssim_refiner or is_wrapper_state:
        backbone = DADFGeneralUNet(**kwargs)
        model = EndToEndSSIMRefinedDADF(
            backbone,
            refiner_width=refiner_width,
            refiner_scale=refiner_scale,
            refiner_gate_bias=refiner_gate_bias,
            refiner_feature_version=inferred_feature_version,
            refiner_kind=refiner_kind,
            freeze_backbone_forward=args.freeze_backbone,
            refiner_protect_mode=refiner_protect_mode,
            refiner_protect_strength=refiner_protect_strength,
            refiner_protect_raw_span_thr=refiner_protect_raw_span_thr,
            refiner_protect_source_std_thr=refiner_protect_source_std_thr,
            refiner_protect_lowtail_local_thr=refiner_protect_lowtail_local_thr,
            refiner_protect_slope=refiner_protect_slope,
            refiner_protect_local_slope=refiner_protect_local_slope,
            color_affine=use_color_affine,
            color_affine_width=color_affine_width,
            color_affine_scale_limit=color_affine_scale_limit,
            color_affine_bias_limit=color_affine_bias_limit,
            rb_local_refiner=use_rb_local_refiner,
            rb_local_width=rb_local_width,
            rb_local_scale=rb_local_scale,
            rb_local_gate_bias=rb_local_gate_bias,
            ms_rgb_refiner=use_ms_rgb_refiner,
            ms_rgb_width=ms_rgb_width,
            ms_rgb_scale=ms_rgb_scale,
            ms_rgb_gate_bias=ms_rgb_gate_bias,
            micro_structure_refiner=use_micro_structure_refiner,
            micro_structure_width=micro_structure_width,
            micro_structure_scale=micro_structure_scale,
            micro_structure_gate_bias=micro_structure_gate_bias,
            aux_structure_refiner=use_aux_structure_refiner,
            aux_structure_width=aux_structure_width,
            aux_structure_scale=aux_structure_scale,
            aux_structure_gate_bias=aux_structure_gate_bias,
        )
        if is_wrapper_state:
            if expand_local_to_global:
                converted_state = model.state_dict()
                copied = 0
                padded = 0
                skipped: list[str] = []
                for key, value in model_state.items():
                    if key not in converted_state:
                        continue
                    target = converted_state[key]
                    if target.shape == value.shape:
                        converted_state[key] = value
                        copied += 1
                    elif (
                        key in {"refiner.stem.0.weight", "refiner.low_context.0.weight"}
                        and target.ndim == 4
                        and value.ndim == 4
                        and target.shape[0] == value.shape[0]
                        and target.shape[2:] == value.shape[2:]
                        and target.shape[1] > value.shape[1]
                    ):
                        expanded = torch.zeros_like(target)
                        expanded[:, : value.shape[1], :, :] = value
                        converted_state[key] = expanded
                        padded += 1
                    else:
                        skipped.append(key)
                missing, unexpected = model.load_state_dict(converted_state, strict=True)
                print(
                    {
                        "expand_local_refiner_to_global": True,
                        "copied_tensors": copied,
                        "padded_input_tensors": padded,
                        "skipped_shape_mismatch": skipped,
                    },
                    flush=True,
                )
            else:
                current_state = model.state_dict()
                compatible_state = {}
                skipped_shape_mismatch: list[str] = []
                for key, value in model_state.items():
                    target = current_state.get(key)
                    if target is not None and target.shape != value.shape:
                        skipped_shape_mismatch.append(key)
                        continue
                    compatible_state[key] = value
                missing, unexpected = model.load_state_dict(compatible_state, strict=False)
                if skipped_shape_mismatch:
                    print({"load_skipped_shape_mismatch": skipped_shape_mismatch}, flush=True)
        else:
            missing, unexpected = model.backbone.load_state_dict(model_state, strict=True)
        if missing or unexpected:
            print({"load_missing": missing, "load_unexpected": unexpected}, flush=True)
    else:
        model = DADFGeneralUNet(**kwargs)
        missing, unexpected = model.load_state_dict(model_state, strict=not bool(base_overrides))
        if missing or unexpected:
            print({"load_missing": missing, "load_unexpected": unexpected}, flush=True)
        refiner_args = {}
    native_target = model.backbone if isinstance(model, EndToEndSSIMRefinedDADF) else model
    with torch.no_grad():
        post_load_bias_changes: dict[str, float] = {}
        if getattr(args, "base_main_gate_bias", None) is not None and hasattr(native_target, "gate"):
            native_target.gate.bias.fill_(float(args.base_main_gate_bias))
            post_load_bias_changes["base_main_gate_bias"] = float(args.base_main_gate_bias)
        if getattr(args, "base_main_gate_bias_delta", None) is not None and hasattr(native_target, "gate"):
            native_target.gate.bias.add_(float(args.base_main_gate_bias_delta))
            post_load_bias_changes["base_main_gate_bias_delta"] = float(args.base_main_gate_bias_delta)
        if getattr(args, "base_tail_local_router_bias", None) is not None and hasattr(native_target, "tail_local_router"):
            native_target.tail_local_router[-1].bias.fill_(float(args.base_tail_local_router_bias))
            post_load_bias_changes["base_tail_local_router_bias"] = float(args.base_tail_local_router_bias)
        if getattr(args, "base_tail_local_router_bias_delta", None) is not None and hasattr(native_target, "tail_local_router"):
            native_target.tail_local_router[-1].bias.add_(float(args.base_tail_local_router_bias_delta))
            post_load_bias_changes["base_tail_local_router_bias_delta"] = float(args.base_tail_local_router_bias_delta)
        if getattr(args, "base_raw_fallback_gate_bias", None) is not None and hasattr(native_target, "raw_fallback"):
            native_target.raw_fallback[-1].bias.fill_(float(args.base_raw_fallback_gate_bias))
            post_load_bias_changes["base_raw_fallback_gate_bias"] = float(args.base_raw_fallback_gate_bias)
        if getattr(args, "base_raw_fallback_gate_bias_delta", None) is not None and hasattr(native_target, "raw_fallback"):
            native_target.raw_fallback[-1].bias.add_(float(args.base_raw_fallback_gate_bias_delta))
            post_load_bias_changes["base_raw_fallback_gate_bias_delta"] = float(args.base_raw_fallback_gate_bias_delta)
        if getattr(args, "base_raw_global_fallback_gate_bias", None) is not None and hasattr(native_target, "raw_global_fallback"):
            native_target.raw_global_fallback[-1].bias.fill_(float(args.base_raw_global_fallback_gate_bias))
            post_load_bias_changes["base_raw_global_fallback_gate_bias"] = float(args.base_raw_global_fallback_gate_bias)
        if getattr(args, "base_raw_global_fallback_gate_bias_delta", None) is not None and hasattr(native_target, "raw_global_fallback"):
            native_target.raw_global_fallback[-1].bias.add_(float(args.base_raw_global_fallback_gate_bias_delta))
            post_load_bias_changes["base_raw_global_fallback_gate_bias_delta"] = float(args.base_raw_global_fallback_gate_bias_delta)
        if post_load_bias_changes:
            print({"post_load_native_bias_overrides": post_load_bias_changes}, flush=True)
    model = model.to(device)
    return model, dict(saved_args), refiner_args


def count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def evaluate_and_export(
    model: DADFGeneralUNet,
    dataset: Test400Pairs,
    args: argparse.Namespace,
    tag: str,
) -> dict[str, float | int | str]:
    model.eval()
    out_dir = args.out_dir / tag
    output_dir = out_dir / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    export_images = not bool(getattr(args, "eval_no_export_images", False))
    if export_images:
        output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, float | str]] = []
    psnrs: list[float] = []
    ssims: list[float] = []
    y_ssims: list[float] = []
    eval_workers = max(0, int(getattr(args, "eval_num_workers", 0)))
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=eval_workers,
        pin_memory=bool(getattr(args, "pin_memory", False)),
        persistent_workers=eval_workers > 0,
    )
    for idx, batch in enumerate(loader, start=1):
        raw = batch["raw"].to(args.device, non_blocking=bool(getattr(args, "pin_memory", False)))
        ref = batch["ref"].to(args.device, non_blocking=bool(getattr(args, "pin_memory", False)))
        pred = model(raw, raw)["output"].clamp(0, 1)
        psnr = psnr_value(pred, ref)
        pgm_ssim = float(torch_ssim(pred, ref, data_range=1.0, size_average=True).detach().cpu())
        pgm_y_ssim = float(torch_ssim(rgb_to_y(pred), rgb_to_y(ref), data_range=1.0, size_average=True).detach().cpu())
        ssuie_rgb_ssim = float(ssuie_ssim(pred, ref, size_average=True).detach().cpu())
        ssuie_y_ssim = float(ssuie_ssim(rgb_to_y(pred), rgb_to_y(ref), size_average=True).detach().cpu())
        ssim = ssuie_rgb_ssim if args.ssim_impl == "ssuie" else pgm_ssim
        y_ssim = ssuie_y_ssim if args.ssim_impl == "ssuie" else pgm_y_ssim
        name = str(batch["name"][0])
        pred_cpu = pred[0].detach().cpu()
        if export_images:
            image_path = output_dir / name
            transforms.ToPILImage()(pred_cpu).save(image_path, quality=100, subsampling=0)
            torch.save(pred_cpu, Path(str(image_path) + ".pt"))
        rows.append(
            {
                "image": name,
                "PGM_PSNR": psnr,
                "RGB_SSIM": ssim,
                "SSIM_Y": y_ssim,
                "PGM_RGB_SSIM": pgm_ssim,
                "PGM_SSIM_Y": pgm_y_ssim,
                "SSUIE_RGB_SSIM": ssuie_rgb_ssim,
                "SSUIE_Y_SSIM": ssuie_y_ssim,
            }
        )
        psnrs.append(psnr)
        ssims.append(ssim)
        y_ssims.append(y_ssim)
        if idx % 50 == 0 or idx == len(dataset):
            action = "export" if export_images else "eval"
            print(f"{tag} {action} {idx}/{len(dataset)}", flush=True)
    summary: dict[str, float | int | str] = {
        "tag": tag,
        "N": len(dataset),
        "PGM_PSNR": float(np.mean(psnrs)),
        "RGB_SSIM": float(np.mean(ssims)),
        "SSIM_Y": float(np.mean(y_ssims)),
        "SSIM_impl": args.ssim_impl,
        "PGM_RGB_SSIM": float(np.mean([float(row["PGM_RGB_SSIM"]) for row in rows])),
        "PGM_SSIM_Y": float(np.mean([float(row["PGM_SSIM_Y"]) for row in rows])),
        "SSUIE_RGB_SSIM": float(np.mean([float(row["SSUIE_RGB_SSIM"]) for row in rows])),
        "SSUIE_Y_SSIM": float(np.mean([float(row["SSUIE_Y_SSIM"]) for row in rows])),
        "outputs": str(output_dir) if export_images else "",
    }
    with (out_dir / f"{tag}_per_image.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with (out_dir / f"{tag}_summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary.keys()))
        writer.writeheader()
        writer.writerow(summary)
    print(summary, flush=True)
    return summary


def train(args: argparse.Namespace) -> None:
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if args.seed is not None:
        set_global_seed(int(args.seed))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_names = read_names(args.train_names_list)
    eval_names = read_names(args.eval_names_list)
    sample_weights = load_sample_weights(args.sample_weight_csv, args.sample_weight_column, args.sample_weight_min, args.sample_weight_max)
    eval_dataset = Test400Pairs(eval_names, args.raw_dir, args.ref_dir, args.size, {}, args.resize_mode)
    if args.eval_only:
        model, saved_args, refiner_args = build_model(args.init_checkpoint, args.device, args)
        params = count_params(model)
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(
            {
                "eval_only": True,
                "single_net_params": params,
                "single_net_params_m": params / 1e6,
                "trainable_params": trainable_params,
                "trainable_params_m": trainable_params / 1e6,
                "eval_N": len(eval_dataset),
                "ssim_impl": args.ssim_impl,
                "resize_mode": args.resize_mode,
            },
            flush=True,
        )
        summary = evaluate_and_export(model, eval_dataset, args, "best")
        with (args.out_dir / "training_result.md").open("w", encoding="utf-8") as f:
            f.write("# LSUI A035 Eval-Only Export\n\n")
            f.write(f"{args.dataset_note}\n\n")
            f.write(f"- Params: {params} ({params / 1e6:.3f}M)\n")
            f.write(f"- Trainable params: {trainable_params} ({trainable_params / 1e6:.3f}M)\n")
            f.write(f"- Eval list: `{args.eval_names_list}`\n")
            f.write(f"- Init checkpoint: `{args.init_checkpoint}`\n")
            f.write(f"- Eval-only PGM PSNR: {summary['PGM_PSNR']}\n")
            f.write(f"- Eval-only RGB SSIM: {summary['RGB_SSIM']}\n")
            f.write(f"- Eval-only SSIM-Y: {summary['SSIM_Y']}\n")
        return
    train_dataset = Test400Pairs(train_names, args.raw_dir, args.ref_dir, args.size, sample_weights, args.resize_mode)
    sampler = None
    shuffle = True
    if sample_weights:
        weights = torch.tensor([float(sample_weights.get(name, 1.0)) for name in train_dataset.names], dtype=torch.double)
        sampler = WeightedRandomSampler(weights, num_samples=max(len(train_dataset), int(len(train_dataset) * args.weighted_epoch_mult)), replacement=True)
        shuffle = False
        print(
            {
                "sample_weight_csv": str(args.sample_weight_csv),
                "sample_weight_min": float(weights.min()),
                "sample_weight_max": float(weights.max()),
                "sample_weight_mean": float(weights.mean()),
                "weighted_samples_per_epoch": int(sampler.num_samples),
            },
            flush=True,
        )
    loader = DataLoader(
        train_dataset,
        batch_size=args.batch,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
        persistent_workers=args.num_workers > 0,
        drop_last=False,
    )
    model, saved_args, refiner_args = build_model(args.init_checkpoint, args.device, args)
    if args.freeze_backbone and isinstance(model, EndToEndSSIMRefinedDADF):
        for p in model.backbone.parameters():
            p.requires_grad_(False)
        model.freeze_backbone_forward = True
    if args.freeze_wrapper_refiners and isinstance(model, EndToEndSSIMRefinedDADF):
        for module in (model.refiner, model.color_affine, model.rb_local_refiner, model.ms_rgb_refiner):
            if module is not None:
                for p in module.parameters():
                    p.requires_grad_(False)
    if args.train_decoder_accept_only:
        for p in model.parameters():
            p.requires_grad_(False)
        train_prefixes = ["decoder_accept_structure.", "backbone.decoder_accept_structure."]
        if args.native_risk_include_residual_head:
            train_prefixes.extend(["out.", "gate.", "backbone.out.", "backbone.gate."])
        if args.native_risk_include_decoder:
            train_prefixes.extend(["dec1.", "dec2.", "backbone.dec1.", "backbone.dec2."])
        for name, p in model.named_parameters():
            if any(name.startswith(prefix) for prefix in train_prefixes):
                p.requires_grad_(True)
        selected = [name for name, p in model.named_parameters() if p.requires_grad]
        if not selected:
            raise RuntimeError("train_decoder_accept_only selected no parameters")
        print(
            {
                "train_decoder_accept_only": True,
                "trainable_tensors": selected[:64],
                "trainable_tensor_count": len(selected),
            },
            flush=True,
        )
    elif args.train_native_risk_only:
        for p in model.parameters():
            p.requires_grad_(False)
        train_prefixes = [
            "gate.",
            "tail_local_router.",
            "degradation_controller.",
            "degradation_color.",
            "local_chroma.",
            "raw_fallback.",
            "raw_global_fallback.",
            "rgb_structure.",
            "raw_structure_anchor.",
            "edge_gap_refine.",
            "laplacian_refine.",
            "edge_out.",
            "edge_gate.",
            "context_gate.",
            "decoder_structure.",
            "decoder_accept_structure.",
            "struct1.",
            "struct2.",
            "detail_conf_feat1.",
            "detail_conf_feat2.",
            "detail_conf_feat3.",
            "structure_dec.",
            "structure_out.",
            "structure_gate.",
            "depth_structure_gate.",
            "skip1_gate.",
            "skip2_gate.",
            "edge_skip1.",
            "edge_skip2.",
            "detail_skip_fusion.",
            "low_score_repair.",
            "low_score_repair_global_gate_head.",
            "low_score_repair_accept.",
            "low_score_repair_global_accept.",
            "low_score_repair_route_accept.",
            "low_score_repair_route_accept_head.",
            "backbone.gate.",
            "backbone.tail_local_router.",
            "backbone.degradation_controller.",
            "backbone.degradation_color.",
            "backbone.local_chroma.",
            "backbone.raw_fallback.",
            "backbone.raw_global_fallback.",
            "backbone.rgb_structure.",
            "backbone.raw_structure_anchor.",
            "backbone.edge_gap_refine.",
            "backbone.laplacian_refine.",
            "backbone.edge_out.",
            "backbone.edge_gate.",
            "backbone.context_gate.",
            "backbone.decoder_structure.",
            "backbone.decoder_accept_structure.",
            "backbone.struct1.",
            "backbone.struct2.",
            "backbone.detail_conf_feat1.",
            "backbone.detail_conf_feat2.",
            "backbone.detail_conf_feat3.",
            "backbone.structure_dec.",
            "backbone.structure_out.",
            "backbone.structure_gate.",
            "backbone.depth_structure_gate.",
            "backbone.skip1_gate.",
            "backbone.skip2_gate.",
            "backbone.edge_skip1.",
            "backbone.edge_skip2.",
            "backbone.detail_skip_fusion.",
            "backbone.low_score_repair.",
            "backbone.low_score_repair_global_gate_head.",
            "backbone.low_score_repair_accept.",
            "backbone.low_score_repair_global_accept.",
            "backbone.low_score_repair_route_accept.",
            "backbone.low_score_repair_route_accept_head.",
        ]
        if args.native_risk_include_residual_head:
            train_prefixes.extend(["out.", "backbone.out."])
        if args.native_risk_include_decoder:
            train_prefixes.extend(["dec1.", "dec2.", "backbone.dec1.", "backbone.dec2."])
        for name, p in model.named_parameters():
            if any(name.startswith(prefix) for prefix in train_prefixes):
                p.requires_grad_(True)
        selected = [name for name, p in model.named_parameters() if p.requires_grad]
        if not selected:
            raise RuntimeError("train_native_risk_only selected no parameters")
        print({"train_native_risk_only": True, "trainable_tensors": selected[:64], "trainable_tensor_count": len(selected)}, flush=True)
    params = count_params(model)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        {
            "single_net_params": params,
            "single_net_params_m": params / 1e6,
            "trainable_params": trainable_params,
            "trainable_params_m": trainable_params / 1e6,
            "ssim_refiner": bool(args.ssim_refiner or isinstance(model, EndToEndSSIMRefinedDADF)),
            "train_N": len(train_dataset),
            "eval_N": len(eval_dataset),
            "ssim_impl": args.ssim_impl,
            "resize_mode": args.resize_mode,
            "color_affine": bool(isinstance(model, EndToEndSSIMRefinedDADF) and model.color_affine is not None),
            "rb_local_refiner": bool(isinstance(model, EndToEndSSIMRefinedDADF) and model.rb_local_refiner is not None),
            "ms_rgb_refiner": bool(isinstance(model, EndToEndSSIMRefinedDADF) and model.ms_rgb_refiner is not None),
            "micro_structure_refiner": bool(
                isinstance(model, EndToEndSSIMRefinedDADF) and model.micro_structure_refiner is not None
            ),
            "aux_structure_refiner": bool(
                isinstance(model, EndToEndSSIMRefinedDADF) and model.aux_structure_refiner is not None
            ),
            "w_fdl": args.w_fdl,
        },
        flush=True,
    )
    lpips_fn = None
    if args.w_lpips > 0:
        import lpips

        lpips_fn = lpips.LPIPS(net="alex").to(args.device).eval()
        for p in lpips_fn.parameters():
            p.requires_grad_(False)
    fdl_fn = None
    if args.w_fdl > 0:
        fdl_fn = FDL(
            loss_weight=1.0,
            alpha=args.fdl_alpha,
            patch_factor=args.fdl_patch_factor,
            ave_spectrum=args.fdl_ave_spectrum,
            log_matrix=args.fdl_log_matrix,
            batch_matrix=args.fdl_batch_matrix,
        ).to(args.device)
        print(
            {
                "fdl": True,
                "w_fdl": args.w_fdl,
                "alpha": args.fdl_alpha,
                "patch_factor": args.fdl_patch_factor,
                "ave_spectrum": args.fdl_ave_spectrum,
                "log_matrix": args.fdl_log_matrix,
                "batch_matrix": args.fdl_batch_matrix,
            },
            flush=True,
        )
    if args.layerwise_lr_policy != "none":
        param_groups = build_layerwise_param_groups(model, args)
        opt = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)
        print(
            {
                "optimizer": "layerwise",
                "policy": args.layerwise_lr_policy,
                "base_lr": args.lr,
                "weight_decay": args.weight_decay,
                "stable_freeze_epochs": args.layerwise_stable_freeze_epochs,
            },
            flush=True,
        )
    elif (
        isinstance(model, EndToEndSSIMRefinedDADF)
        and not args.freeze_backbone
        and args.refiner_lr > 0
    ):
        refiner_params = [p for p in model.refiner.parameters() if p.requires_grad]
        if model.color_affine is not None:
            refiner_params.extend(p for p in model.color_affine.parameters() if p.requires_grad)
        if model.rb_local_refiner is not None:
            refiner_params.extend(p for p in model.rb_local_refiner.parameters() if p.requires_grad)
        if model.ms_rgb_refiner is not None:
            refiner_params.extend(p for p in model.ms_rgb_refiner.parameters() if p.requires_grad)
        if model.micro_structure_refiner is not None:
            refiner_params.extend(p for p in model.micro_structure_refiner.parameters() if p.requires_grad)
        if model.aux_structure_refiner is not None:
            refiner_params.extend(p for p in model.aux_structure_refiner.parameters() if p.requires_grad)
        opt = torch.optim.AdamW(
            [
                {"params": (p for p in model.backbone.parameters() if p.requires_grad), "lr": args.lr},
                {"params": refiner_params, "lr": args.refiner_lr},
            ],
            weight_decay=args.weight_decay,
        )
        print({"optimizer": "two_group", "backbone_lr": args.lr, "refiner_lr": args.refiner_lr}, flush=True)
    else:
        opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr, weight_decay=args.weight_decay)
        print({"optimizer": "single_group", "lr": args.lr}, flush=True)
    anchor_state = build_trust_region_anchor(model, args)
    c20b_delta_guide = build_c20b_delta_guide(model, args)
    epoch_schedule = load_epoch_schedule(args.epoch_schedule_csv)
    if epoch_schedule:
        print({"epoch_schedule_csv": str(args.epoch_schedule_csv), "schedule_rows": len(epoch_schedule)}, flush=True)
    best_score = -1.0
    best_summary: dict[str, float | int | str] | None = None
    best_state: dict[str, torch.Tensor] | None = None
    for epoch in range(int(args.start_epoch), args.epochs + 1):
        apply_epoch_schedule(args, opt, epoch_schedule, epoch)
        model.train()
        running = []
        for step, batch in enumerate(loader, start=1):
            raw = batch["raw"].to(args.device, non_blocking=args.pin_memory)
            ref = batch["ref"].to(args.device, non_blocking=args.pin_memory)
            sample_weight = batch["sample_weight"].to(args.device).view(-1)
            sample_weight = sample_weight / sample_weight.mean().clamp_min(1e-6)
            out = model(raw, raw)
            pred = out["output"].clamp(0, 1)
            mse = torch.mean((pred - ref) ** 2, dim=(1, 2, 3))
            l1 = torch.mean(torch.sqrt((pred - ref) ** 2 + 1e-6), dim=(1, 2, 3))
            ssim_values = selected_ssim(pred, ref, args.ssim_impl, size_average=False).view(-1)
            ssim_term = 1.0 - ssim_values
            rb_ssim_term = 0.0
            if args.w_rb_ssim > 0:
                pred_rb = torch.cat([pred[:, 0:1], pred[:, 2:3]], dim=1)
                ref_rb = torch.cat([ref[:, 0:1], ref[:, 2:3]], dim=1)
                rb_ssim_term = 1.0 - selected_ssim(pred_rb, ref_rb, args.ssim_impl, size_average=False).view(-1)
            ssim_floor_term = 0.0
            if args.w_ssim_floor > 0:
                ssim_deficit = torch.relu(float(args.ssim_floor_target) - ssim_values)
                ssim_floor_term = ssim_deficit.clamp_min(1e-8).pow(float(args.ssim_floor_power))
            ms_ssim_term = 0.0
            if args.w_ms_ssim > 0:
                ms_ssim_term = 1.0 - torch_ms_ssim(pred, ref, data_range=1.0, size_average=False).view(-1)
            y_mse = torch.mean((rgb_to_y(pred) - rgb_to_y(ref)) ** 2, dim=(1, 2, 3))
            rb_mse = torch.mean((pred[:, [0, 2], :, :] - ref[:, [0, 2], :, :]) ** 2, dim=(1, 2, 3))
            edge = torch.mean(torch.abs(edge_strength(pred) - edge_strength(ref)), dim=(1, 2, 3))
            per_sample = (
                args.w_mse * mse
                + args.w_l1 * l1
                + args.w_ssim * ssim_term
                + args.w_ssim_floor * ssim_floor_term
                + args.w_rb_ssim * rb_ssim_term
                + args.w_ms_ssim * ms_ssim_term
                + args.w_y_mse * y_mse
                + args.w_rb_mse * rb_mse
                + args.w_edge * edge
            )
            if args.w_gate_l1 > 0 and "gate" in out:
                gate_l1 = torch.mean(torch.abs(out["gate"]), dim=(1, 2, 3))
                per_sample = per_sample + args.w_gate_l1 * gate_l1
            if lpips_fn is not None:
                lp = lpips_fn(pred * 2.0 - 1.0, ref * 2.0 - 1.0).view(-1)
                per_sample = per_sample + args.w_lpips * lp
            loss = torch.mean(sample_weight * per_sample)
            if fdl_fn is not None:
                loss = loss + args.w_fdl * fdl_fn(pred, ref)
            anchor_loss = trust_region_anchor_loss(model, args, anchor_state, epoch)
            if anchor_loss is not None:
                loss = loss + anchor_loss
            delta_loss = c20b_delta_guidance_loss(model, args, c20b_delta_guide, epoch)
            if delta_loss is not None:
                loss = loss + delta_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            running.append(float(loss.detach().cpu()))
            if step % args.progress_every == 0 or step == len(loader):
                print({"epoch": epoch, "step": step, "loss": float(np.mean(running[-args.progress_every:]))}, flush=True)
        epoch_loss = float(np.mean(running)) if running else float("nan")
        if args.skip_eval_export:
            summary = {"tag": f"epoch_{epoch:03d}", "train_N": len(train_dataset), "eval_N": len(eval_dataset), "train_loss": epoch_loss}
            epoch_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save(
                {
                    "model": epoch_state,
                    "args": saved_args,
                    "base_args": saved_args,
                    "refiner_args": refiner_args,
                    "train_args": portable_metadata(vars(args)),
                    "params": params,
                    "trainable_params": trainable_params,
                    "model_kind": "ssim_structure_refiner" if isinstance(model, EndToEndSSIMRefinedDADF) else "dadf_direct",
                    "summary": summary,
                    "note": args.dataset_note,
                },
                args.out_dir / f"{summary['tag']}_checkpoint.pth",
            )
            score = -epoch_loss
            if score > best_score:
                best_score = score
                best_summary = summary
                best_state = epoch_state
                torch.save(
                    {
                        "model": best_state,
                        "args": saved_args,
                        "base_args": saved_args,
                        "refiner_args": refiner_args,
                        "train_args": portable_metadata(vars(args)),
                        "params": params,
                        "trainable_params": trainable_params,
                        "model_kind": "ssim_structure_refiner" if isinstance(model, EndToEndSSIMRefinedDADF) else "dadf_direct",
                        "best_summary": best_summary,
                        "note": args.dataset_note,
                    },
                    args.out_dir / "best_train_loss_checkpoint.pth",
                )
                print({"best_train_loss_updated": best_summary, "params": params}, flush=True)
            continue
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            summary = evaluate_and_export(model, eval_dataset, args, f"epoch_{epoch:03d}")
            summary["train_N"] = len(train_dataset)
            if args.save_eval_checkpoints:
                epoch_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                torch.save(
                    {
                        "model": epoch_state,
                        "args": saved_args,
                        "base_args": saved_args,
                        "refiner_args": refiner_args,
                        "train_args": portable_metadata(vars(args)),
                        "params": params,
                        "trainable_params": trainable_params,
                        "model_kind": "ssim_structure_refiner" if isinstance(model, EndToEndSSIMRefinedDADF) else "dadf_direct",
                        "summary": summary,
                        "note": args.dataset_note,
                    },
                    args.out_dir / f"{summary['tag']}_checkpoint.pth",
                )
            if args.score_mode == "ssim":
                score = float(summary["RGB_SSIM"])
            elif args.score_mode == "psnr":
                score = float(summary["PGM_PSNR"])
            else:
                score = float(summary["PGM_PSNR"]) + 25.0 * float(summary["RGB_SSIM"])
            if score > best_score:
                best_score = score
                best_summary = summary
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                torch.save(
                    {
                        "model": best_state,
                        "args": saved_args,
                        "base_args": saved_args,
                        "refiner_args": refiner_args,
                        "train_args": portable_metadata(vars(args)),
                        "params": params,
                        "trainable_params": trainable_params,
                        "model_kind": "ssim_structure_refiner" if isinstance(model, EndToEndSSIMRefinedDADF) else "dadf_direct",
                        "best_summary": best_summary,
                        "note": args.dataset_note,
                    },
                    args.out_dir / "best_internal_split_single_net.pth",
                )
                print({"best_updated": best_summary, "params": params}, flush=True)
    assert best_state is not None and best_summary is not None
    model.load_state_dict(best_state, strict=True)
    if args.skip_eval_export:
        with (args.out_dir / "training_result.md").open("w", encoding="utf-8") as f:
            f.write("# LSUI A035 SSIM Refiner Training\n\n")
            f.write(f"{args.dataset_note}\n\n")
            f.write(f"- Params: {params} ({params / 1e6:.3f}M)\n")
            f.write(f"- Trainable params: {trainable_params} ({trainable_params / 1e6:.3f}M)\n")
            f.write(f"- SSIM structure refiner: `{bool(args.ssim_refiner)}`\n")
            f.write(f"- SSIM implementation: `{args.ssim_impl}`\n")
            f.write(f"- FDL weight: `{args.w_fdl}`\n")
            f.write(f"- Init checkpoint: `{args.init_checkpoint}`\n")
            f.write(f"- Best train loss: {best_summary['train_loss']}\n")
        return
    evaluate_and_export(model, eval_dataset, args, "best")
    with (args.out_dir / "training_result.md").open("w", encoding="utf-8") as f:
        f.write("# LSUI A035 Internal-Split Single-Net Training\n\n")
        f.write("This trains on the internal train split and selects on internal Val600. Official Test400 is not used by this script.\n\n")
        f.write(f"- Params: {params} ({params / 1e6:.3f}M)\n")
        f.write(f"- Trainable params: {trainable_params} ({trainable_params / 1e6:.3f}M)\n")
        f.write(f"- Train list: `{args.train_names_list}`\n")
        f.write(f"- Eval list: `{args.eval_names_list}`\n")
        f.write(f"- SSIM structure refiner: `{bool(args.ssim_refiner)}`\n")
        f.write(f"- SSIM implementation: `{args.ssim_impl}`\n")
        f.write(f"- FDL weight: `{args.w_fdl}`\n")
        f.write(f"- Init checkpoint: `{args.init_checkpoint}`\n")
        f.write(f"- Best PGM PSNR: {best_summary['PGM_PSNR']}\n")
        f.write(f"- Best primary RGB SSIM: {best_summary['RGB_SSIM']}\n")
        f.write(f"- Best SSIM-Y: {best_summary['SSIM_Y']}\n")
        f.write(f"- Best PGM RGB SSIM: {best_summary['PGM_RGB_SSIM']}\n")
        f.write(f"- Best SS-UIE RGB SSIM: {best_summary['SSUIE_RGB_SSIM']}\n")
        f.write(f"- Best SS-UIE Y SSIM: {best_summary['SSUIE_Y_SSIM']}\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-names-list", type=Path, default=Path("data/splits/LSUI_internal_train_after_val600_3279.txt"))
    parser.add_argument("--eval-names-list", type=Path, default=Path("data/splits/LSUI_internal_val_testlike_600.txt"))
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("DATA_ROOT/LSUI/train/input"),
    )
    parser.add_argument(
        "--ref-dir",
        type=Path,
        default=Path("DATA_ROOT/LSUI/train/reference"),
    )
    parser.add_argument("--init-checkpoint", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("runs_from_scratch/internal_split_single_net"))
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--resize-mode", choices=["tensor", "pil"], default="tensor")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--start-epoch", type=int, default=1)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--eval-num-workers", type=int, default=0)
    parser.add_argument("--pin-memory", action="store_true")
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--weight-decay", type=float, default=2e-6)
    parser.add_argument("--layerwise-lr-policy", choices=["none", "deepcore_v1"], default="none")
    parser.add_argument("--layerwise-deepcore-scale", type=float, default=1.35)
    parser.add_argument("--layerwise-bridge-scale", type=float, default=0.75)
    parser.add_argument("--layerwise-aux-scale", type=float, default=0.85)
    parser.add_argument("--layerwise-stable-scale", type=float, default=0.25)
    parser.add_argument("--layerwise-default-scale", type=float, default=1.0)
    parser.add_argument("--layerwise-stable-freeze-epochs", type=int, default=0)
    parser.add_argument("--init-anchor-policy", choices=["none", "group_trust_v1"], default="none")
    parser.add_argument("--init-anchor-start-epoch", type=int, default=1)
    parser.add_argument("--anchor-deepcore-weight", type=float, default=0.0)
    parser.add_argument("--anchor-bridge-weight", type=float, default=0.0)
    parser.add_argument("--anchor-aux-weight", type=float, default=0.0)
    parser.add_argument("--anchor-stable-weight", type=float, default=0.0)
    parser.add_argument("--anchor-default-weight", type=float, default=0.0)
    parser.add_argument("--c20b-delta-guide-policy", choices=["none", "endpoint_v1"], default="none")
    parser.add_argument("--c20b-delta-origin-checkpoint", type=Path, default=None)
    parser.add_argument("--c20b-delta-target-checkpoint", type=Path, default=None)
    parser.add_argument("--c20b-delta-start-epoch", type=int, default=1)
    parser.add_argument("--c20b-delta-alpha", type=float, default=1.0)
    parser.add_argument("--c20b-delta-weight-deepcore", type=float, default=0.0)
    parser.add_argument("--c20b-delta-weight-bridge", type=float, default=0.0)
    parser.add_argument("--c20b-delta-weight-aux", type=float, default=0.0)
    parser.add_argument("--c20b-delta-weight-stable", type=float, default=0.0)
    parser.add_argument("--c20b-delta-weight-default", type=float, default=0.0)
    parser.add_argument("--w-mse", type=float, default=12.0)
    parser.add_argument("--w-l1", type=float, default=1.0)
    parser.add_argument("--w-ssim", type=float, default=0.85)
    parser.add_argument("--w-ssim-floor", type=float, default=0.0)
    parser.add_argument("--ssim-floor-target", type=float, default=0.952)
    parser.add_argument("--ssim-floor-power", type=float, default=1.0)
    parser.add_argument("--w-rb-ssim", type=float, default=0.0)
    parser.add_argument("--w-ms-ssim", type=float, default=0.0)
    parser.add_argument("--w-y-mse", type=float, default=2.0)
    parser.add_argument("--w-rb-mse", type=float, default=0.0)
    parser.add_argument("--w-edge", type=float, default=0.06)
    parser.add_argument("--w-gate-l1", type=float, default=0.0)
    parser.add_argument("--w-lpips", type=float, default=0.08)
    parser.add_argument("--ssim-impl", choices=["msssim", "ssuie"], default="msssim")
    parser.add_argument("--w-fdl", type=float, default=0.0)
    parser.add_argument("--fdl-alpha", type=float, default=2.0)
    parser.add_argument("--fdl-patch-factor", type=int, default=4)
    parser.add_argument("--fdl-ave-spectrum", action="store_true")
    parser.add_argument("--fdl-log-matrix", action="store_true")
    parser.add_argument("--fdl-batch-matrix", action="store_true")
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--eval-every", type=int, default=1)
    parser.add_argument("--progress-every", type=int, default=50)
    parser.add_argument("--save-eval-checkpoints", action="store_true")
    parser.add_argument("--skip-eval-export", action="store_true")
    parser.add_argument("--eval-no-export-images", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument(
        "--dataset-note",
        default="Internal train3279/Val600 single-network route; Official Test400 is held for final audit only.",
    )
    parser.add_argument("--score-mode", choices=["combo", "psnr", "ssim"], default="combo")
    parser.add_argument("--sample-weight-csv", type=Path, default=None)
    parser.add_argument("--sample-weight-column", default="weight")
    parser.add_argument("--sample-weight-min", type=float, default=1.0)
    parser.add_argument("--sample-weight-max", type=float, default=10.0)
    parser.add_argument("--weighted-epoch-mult", type=float, default=1.0)
    parser.add_argument("--ssim-refiner", action="store_true")
    parser.add_argument("--refiner-width", type=int, default=64)
    parser.add_argument("--refiner-scale", type=float, default=0.12)
    parser.add_argument("--refiner-gate-bias", type=float, default=-0.4)
    parser.add_argument("--refiner-feature-version", choices=["local_v1", "global_v2"], default="global_v2")
    parser.add_argument("--refiner-kind", choices=["standard", "separable"], default="standard")
    parser.add_argument("--refiner-lr", type=float, default=0.0)
    parser.add_argument("--expand-local-refiner-to-global", action="store_true")
    parser.add_argument("--force-refiner-width", type=int, default=None)
    parser.add_argument("--force-refiner-scale", type=float, default=None)
    parser.add_argument("--force-refiner-gate-bias", type=float, default=None)
    parser.add_argument("--refiner-protect-mode", choices=["none", "high_color_contrast"], default="none")
    parser.add_argument("--refiner-protect-strength", type=float, default=0.0)
    parser.add_argument("--refiner-protect-raw-span-thr", type=float, default=0.32)
    parser.add_argument("--refiner-protect-source-std-thr", type=float, default=0.19)
    parser.add_argument("--refiner-protect-lowtail-local-thr", type=float, default=0.029)
    parser.add_argument("--refiner-protect-slope", type=float, default=32.0)
    parser.add_argument("--refiner-protect-local-slope", type=float, default=320.0)
    parser.add_argument("--color-affine", action="store_true")
    parser.add_argument("--drop-color-affine", action="store_true")
    parser.add_argument("--color-affine-width", type=int, default=64)
    parser.add_argument("--color-affine-scale-limit", type=float, default=0.08)
    parser.add_argument("--color-affine-bias-limit", type=float, default=0.04)
    parser.add_argument("--rb-local-refiner", action="store_true")
    parser.add_argument("--drop-rb-local-refiner", action="store_true")
    parser.add_argument("--rb-local-width", type=int, default=32)
    parser.add_argument("--rb-local-scale", type=float, default=0.08)
    parser.add_argument("--rb-local-gate-bias", type=float, default=-2.0)
    parser.add_argument("--force-rb-local-scale", type=float, default=None)
    parser.add_argument("--force-rb-local-gate-bias", type=float, default=None)
    parser.add_argument("--ms-rgb-refiner", action="store_true")
    parser.add_argument("--drop-ms-rgb-refiner", action="store_true")
    parser.add_argument("--ms-rgb-width", type=int, default=40)
    parser.add_argument("--ms-rgb-scale", type=float, default=0.10)
    parser.add_argument("--ms-rgb-gate-bias", type=float, default=-2.0)
    parser.add_argument("--force-ms-rgb-scale", type=float, default=None)
    parser.add_argument("--force-ms-rgb-gate-bias", type=float, default=None)
    parser.add_argument("--micro-structure-refiner", action="store_true")
    parser.add_argument("--micro-structure-width", type=int, default=16)
    parser.add_argument("--micro-structure-scale", type=float, default=0.035)
    parser.add_argument("--micro-structure-gate-bias", type=float, default=-3.2)
    parser.add_argument("--aux-structure-refiner", action="store_true")
    parser.add_argument("--aux-structure-width", type=int, default=40)
    parser.add_argument("--aux-structure-scale", type=float, default=0.055)
    parser.add_argument("--aux-structure-gate-bias", type=float, default=-3.0)
    parser.add_argument("--freeze-wrapper-refiners", action="store_true")
    parser.add_argument("--train-decoder-accept-only", action="store_true")
    parser.add_argument("--train-native-risk-only", action="store_true")
    parser.add_argument("--native-risk-include-residual-head", action="store_true")
    parser.add_argument("--native-risk-include-decoder", action="store_true")
    parser.add_argument("--base-residual-scale", type=float, default=None)
    parser.add_argument("--base-main-gate-bias", type=float, default=None)
    parser.add_argument("--base-main-gate-bias-delta", type=float, default=None)
    parser.add_argument("--base-tail-local-router-scale", type=float, default=None)
    parser.add_argument("--base-tail-local-router-bias", type=float, default=None)
    parser.add_argument("--base-tail-local-router-bias-delta", type=float, default=None)
    parser.add_argument("--base-degradation-controller-scale", type=float, default=None)
    parser.add_argument("--base-degradation-gate-scale", type=float, default=None)
    parser.add_argument("--base-degradation-gain-scale", type=float, default=None)
    parser.add_argument("--base-degradation-bias-scale", type=float, default=None)
    parser.add_argument("--base-degradation-sat-scale", type=float, default=None)
    parser.add_argument("--base-local-chroma-scale", type=float, default=None)
    parser.add_argument("--base-local-chroma-edge-suppress", type=float, default=None)
    parser.add_argument("--base-local-chroma-edge-floor", type=float, default=None)
    parser.add_argument("--base-local-chroma-tail-boost", type=float, default=None)
    parser.add_argument("--base-raw-fallback-scale", type=float, default=None)
    parser.add_argument("--base-raw-fallback-gate-bias", type=float, default=None)
    parser.add_argument("--base-raw-fallback-gate-bias-delta", type=float, default=None)
    parser.add_argument("--base-raw-fallback-delta-scale", type=float, default=None)
    parser.add_argument("--base-raw-fallback-tail-scale", type=float, default=None)
    parser.add_argument("--base-raw-fallback-edge-scale", type=float, default=None)
    parser.add_argument("--base-raw-global-fallback-scale", type=float, default=None)
    parser.add_argument("--base-raw-global-fallback-gate-bias", type=float, default=None)
    parser.add_argument("--base-raw-global-fallback-gate-bias-delta", type=float, default=None)
    parser.add_argument("--base-low-score-repair-adapter", action="store_true")
    parser.add_argument("--base-low-score-repair-color-scale", type=float, default=0.045)
    parser.add_argument("--base-low-score-repair-detail-scale", type=float, default=0.035)
    parser.add_argument("--base-low-score-repair-gate-bias", type=float, default=-4.2)
    parser.add_argument("--base-low-score-repair-gate-floor", type=float, default=0.0)
    parser.add_argument("--base-low-score-repair-hidden", type=int, default=0)
    parser.add_argument("--base-low-score-repair-post-output", action="store_true")
    parser.add_argument("--base-low-score-repair-risk-scale", type=float, default=1.0)
    parser.add_argument("--base-low-tail-teacher-expert", action="store_true")
    parser.add_argument("--base-low-tail-teacher-hidden", type=int, default=96)
    parser.add_argument("--base-low-tail-teacher-low-scale", type=float, default=0.35)
    parser.add_argument("--base-low-tail-teacher-detail-scale", type=float, default=0.16)
    parser.add_argument("--base-low-tail-teacher-gate-bias", type=float, default=-2.0)
    parser.add_argument("--base-low-tail-teacher-gate-scale", type=float, default=1.0)
    parser.add_argument("--base-low-tail-teacher-risk-scale", type=float, default=1.0)
    parser.add_argument("--base-low-tail-teacher-source-quality-guard", action="store_true")
    parser.add_argument("--base-low-tail-teacher-source-quality-min-keep", type=float, default=0.20)
    parser.add_argument("--base-low-tail-teacher-source-quality-scale", type=float, default=1.0)
    parser.add_argument("--base-low-tail-teacher-source-quality-power", type=float, default=1.0)
    parser.add_argument("--base-low-tail-teacher-global-router", action="store_true")
    parser.add_argument("--base-low-tail-teacher-global-stat-pool", action="store_true")
    parser.add_argument("--base-low-tail-teacher-global-hidden", type=int, default=64)
    parser.add_argument("--base-low-tail-teacher-global-gate-bias", type=float, default=-1.0)
    parser.add_argument("--base-low-tail-teacher-global-gate-scale", type=float, default=1.0)
    parser.add_argument("--base-low-tail-teacher-global-min-gate", type=float, default=0.0)
    parser.add_argument("--base-low-tail-teacher-accept-router", action="store_true")
    parser.add_argument("--base-low-tail-teacher-accept-gate-bias", type=float, default=2.0)
    parser.add_argument("--base-low-tail-teacher-accept-min-keep", type=float, default=0.0)
    parser.add_argument("--base-image-category-raw-router", action="store_true")
    parser.add_argument("--base-image-category-raw-router-hidden", type=int, default=64)
    parser.add_argument("--base-image-category-raw-router-replace-logits", action="store_true")
    parser.add_argument("--base-image-category-router", action="store_true")
    parser.add_argument("--base-image-category-router-hidden", type=int, default=64)
    parser.add_argument("--base-image-category-low-bias", type=float, default=-3.0)
    parser.add_argument("--base-image-category-high-bias", type=float, default=-3.0)
    parser.add_argument("--base-image-category-normal-bias", type=float, default=3.0)
    parser.add_argument("--base-image-category-low-gate-boost", type=float, default=0.0)
    parser.add_argument("--base-image-category-low-gate-floor", type=float, default=0.0)
    parser.add_argument("--base-image-category-high-gate-suppress", type=float, default=0.0)
    parser.add_argument("--base-image-category-high-preserve-scale", type=float, default=0.0)
    parser.add_argument("--base-image-category-independent-sigmoid", action="store_true")
    parser.add_argument("--base-dual-structure-decoder", action="store_true")
    parser.add_argument("--base-structure-head", action="store_true")
    parser.add_argument("--base-contrast-aware-head", action="store_true")
    parser.add_argument("--base-depth-aware-structure-gate", action="store_true")
    parser.add_argument("--base-structure-scale", type=float, default=0.15)
    parser.add_argument("--base-depth-structure-scale", type=float, default=0.12)
    parser.add_argument("--base-decoder-structure-fusion", action="store_true")
    parser.add_argument("--base-structure-pyramid", action="store_true")
    parser.add_argument("--base-gated-skip-fusion", action="store_true")
    parser.add_argument("--base-edge-preserving-skip-fusion", action="store_true")
    parser.add_argument("--base-edge-skip-scale", type=float, default=0.08)
    parser.add_argument("--base-decoder-accept-structure-adapter", action="store_true")
    parser.add_argument("--base-decoder-accept-width", type=int, default=48)
    parser.add_argument("--base-decoder-accept-scale", type=float, default=0.14)
    parser.add_argument("--base-decoder-accept-gate-bias", type=float, default=-3.2)
    parser.add_argument("--base-decoder-accept-gate-scale", type=float, default=1.0)
    parser.add_argument("--base-decoder-accept-min-gate", type=float, default=0.0)
    parser.add_argument("--base-decoder-accept-pool", type=int, default=9)
    parser.add_argument("--base-decoder-accept-color-guard-scale", type=float, default=0.35)
    parser.add_argument("--base-decoder-accept-color-guard-min-keep", type=float, default=0.55)
    parser.add_argument("--base-rgb-structure-head", action="store_true")
    parser.add_argument("--base-rgb-structure-scale", type=float, default=0.035)
    parser.add_argument("--base-rgb-structure-gate-bias", type=float, default=-4.0)
    parser.add_argument("--base-rgb-structure-color-guard", action="store_true")
    parser.add_argument("--base-rgb-structure-color-guard-scale", type=float, default=0.55)
    parser.add_argument("--base-rgb-structure-color-guard-min-keep", type=float, default=0.45)
    parser.add_argument("--base-rgb-structure-color-guard-pool", type=int, default=31)
    parser.add_argument("--base-rgb-structure-water-risk", action="store_true")
    parser.add_argument("--base-rgb-structure-water-risk-scale", type=float, default=0.35)
    parser.add_argument("--base-rgb-structure-water-risk-pool", type=int, default=11)
    parser.add_argument("--base-rgb-structure-hard-risk-boost", action="store_true")
    parser.add_argument("--base-rgb-structure-hard-risk-scale", type=float, default=0.25)
    parser.add_argument("--base-rgb-structure-hard-risk-pool", type=int, default=11)
    parser.add_argument("--base-rgb-structure-hard-guard-relief", type=float, default=0.0)
    parser.add_argument("--base-rgb-structure-hard-gate-floor", type=float, default=0.0)
    parser.add_argument("--base-rgb-structure-luma-detail-mode", action="store_true")
    parser.add_argument("--base-rgb-structure-luma-detail-pool", type=int, default=9)
    parser.add_argument("--base-rgb-structure-raw-detail-mode", action="store_true")
    parser.add_argument("--base-rgb-structure-raw-detail-pool", type=int, default=9)
    parser.add_argument("--base-rgb-structure-raw-detail-clip", type=float, default=0.035)
    parser.add_argument("--base-raw-structure-anchor-head", action="store_true")
    parser.add_argument("--base-raw-structure-anchor-scale", type=float, default=0.16)
    parser.add_argument("--base-raw-structure-anchor-gate-bias", type=float, default=-3.4)
    parser.add_argument("--base-raw-structure-anchor-gate-scale", type=float, default=1.0)
    parser.add_argument("--base-raw-structure-anchor-min-gate", type=float, default=0.0)
    parser.add_argument("--base-raw-structure-anchor-pool", type=int, default=9)
    parser.add_argument("--base-raw-structure-anchor-detail-clip", type=float, default=0.035)
    parser.add_argument("--base-raw-structure-anchor-color-guard-scale", type=float, default=0.30)
    parser.add_argument("--base-raw-structure-anchor-color-guard-min-keep", type=float, default=0.60)
    parser.add_argument("--base-detail-confidence-feature-fusion", action="store_true")
    parser.add_argument("--base-detail-confidence-feature-scale", type=float, default=0.05)
    parser.add_argument("--base-detail-confidence-feature-gate-bias", type=float, default=-3.5)
    parser.add_argument("--base-feature-stable-native-branches", action="store_true")
    parser.add_argument("--base-feature-stable-native-branch-scale", type=float, default=1.0)
    parser.add_argument("--base-feature-stable-native-min-keep", type=float, default=0.25)
    parser.add_argument("--base-feature-stable-residual-pool", type=int, default=9)
    parser.add_argument("--base-detail-skip-fusion-head", action="store_true")
    parser.add_argument("--base-detail-skip-scale", type=float, default=0.20)
    parser.add_argument("--base-detail-skip-gate-bias", type=float, default=-3.5)
    parser.add_argument("--base-edge-gap-refine-head", action="store_true")
    parser.add_argument("--base-edge-gap-refine-scale", type=float, default=0.05)
    parser.add_argument("--base-edge-gap-refine-gate-bias", type=float, default=-3.0)
    parser.add_argument("--base-laplacian-refine-head", action="store_true")
    parser.add_argument("--base-laplacian-refine-scale", type=float, default=0.02)
    parser.add_argument("--base-laplacian-refine-gate-bias", type=float, default=-4.0)
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument("--epoch-schedule-csv", type=Path, default=None)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
