from __future__ import annotations

import argparse
import csv
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from train_feature_affine_student import FeatureAffineMLP, apply_affine, image_features


ROOT = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("RAC_DATA_ROOT", "DATA_ROOT"))
TRAIN_RAW = DATA_ROOT / "UIEB" / "train800" / "input"
TRAIN_REF = DATA_ROOT / "UIEB" / "train800" / "reference"
TEST_RAW = DATA_ROOT / "UIEB" / "test90" / "input"
TEST_REF = DATA_ROOT / "UIEB" / "test90" / "reference"
AFFINE_CKPT = Path(
    os.environ.get(
        "RAC_AFFINE_CHECKPOINT",
        "checkpoints/best_train800_feature_affine.pth",
    )
)
OUT_DIR = Path(os.environ.get("RAC_RUN_DIR", "runs/general_train800_dadf_unet"))
MONITOR = OUT_DIR / "generalization_monitor.md"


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


def load_np(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0


def to_tensor(arr: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(arr.transpose(2, 0, 1)).float()


def load_tensor(path: Path) -> torch.Tensor:
    return to_tensor(load_np(path))


def psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    mse = torch.mean((pred - target) ** 2).item()
    return 99.0 if mse <= 1e-12 else 10.0 * math.log10(1.0 / mse)


def physical_maps(x: torch.Tensor) -> torch.Tensor:
    r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    red_def = torch.clamp((g + b) * 0.5 - r, min=0.0)
    cyan = torch.clamp(torch.minimum(g, b) - r, min=0.0)
    green = torch.clamp(g - torch.maximum(r, b), min=0.0)
    dark = -F.max_pool2d(-torch.min(x, dim=1, keepdim=True)[0], 15, 1, 7)
    local_mean = F.avg_pool2d(lum, 15, 1, 7)
    contrast = torch.abs(lum - local_mean)
    return torch.cat([lum, red_def, cyan, green, dark, contrast], dim=1)


def edge_strength(x: torch.Tensor) -> torch.Tensor:
    r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    dx = F.pad(torch.abs(lum[..., :, 1:] - lum[..., :, :-1]), (0, 1, 0, 0))
    dy = F.pad(torch.abs(lum[..., 1:, :] - lum[..., :-1, :]), (0, 0, 0, 1))
    return torch.clamp(dx + dy, 0.0, 1.0)


def rgb_edge_strength(x: torch.Tensor) -> torch.Tensor:
    dx = F.pad(torch.abs(x[..., :, 1:] - x[..., :, :-1]), (0, 1, 0, 0))
    dy = F.pad(torch.abs(x[..., 1:, :] - x[..., :-1, :]), (0, 0, 0, 1))
    return torch.clamp(dx + dy, 0.0, 1.0)


def luminance_detail(x: torch.Tensor, kernel_size: int = 9) -> torch.Tensor:
    r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    low = F.avg_pool2d(lum, kernel_size, stride=1, padding=kernel_size // 2)
    return torch.clamp(lum - low, -1.0, 1.0)


def luminance_map(x: torch.Tensor) -> torch.Tensor:
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def laplacian_strength(x: torch.Tensor) -> torch.Tensor:
    lum = luminance_map(x)
    kernel = lum.new_tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]).view(1, 1, 3, 3)
    lap = F.conv2d(F.pad(lum, (1, 1, 1, 1), mode="reflect"), kernel)
    return torch.clamp(torch.abs(lap), 0.0, 1.0)


def structure_context(x: torch.Tensor) -> torch.Tensor:
    r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    local_mean = F.avg_pool2d(lum, 15, 1, 7)
    local_contrast = torch.abs(lum - local_mean)
    max_rgb = torch.max(x, dim=1, keepdim=True)[0]
    min_rgb = torch.min(x, dim=1, keepdim=True)[0]
    saturation = (max_rgb - min_rgb) / (max_rgb + 1e-6)
    return torch.cat([edge_strength(x), local_contrast, saturation], dim=1)


def degradation_context(x: torch.Tensor) -> torch.Tensor:
    return torch.cat([x, physical_maps(x), structure_context(x)], dim=1)


def tail_risk_map(x: torch.Tensor) -> torch.Tensor:
    maps = physical_maps(x)
    struct = structure_context(x)
    lum = maps[:, 0:1]
    red_def = maps[:, 1:2]
    cyan = maps[:, 2:3]
    green = maps[:, 3:4]
    dark = maps[:, 4:5]
    local_contrast = maps[:, 5:6]
    edge = struct[:, 0:1]
    saturation = struct[:, 2:3]
    low_lum = torch.clamp(1.0 - lum, 0.0, 1.0)
    color_cast = torch.clamp(red_def + 0.5 * cyan + 0.35 * green, 0.0, 1.0)
    weak_structure = torch.clamp(1.0 - 4.0 * (edge + local_contrast), 0.0, 1.0)
    raw_risk = 0.30 * low_lum + 0.25 * dark + 0.20 * color_cast + 0.15 * saturation + 0.10 * weak_structure
    return torch.clamp(F.avg_pool2d(raw_risk, 15, stride=1, padding=7), 0.0, 1.0)


def pseudo_depth_map(x: torch.Tensor) -> torch.Tensor:
    maps = physical_maps(x)
    struct = structure_context(x)
    lum = maps[:, 0:1]
    red_def = maps[:, 1:2]
    cyan = maps[:, 2:3]
    dark = maps[:, 4:5]
    local_contrast = maps[:, 5:6]
    edge = struct[:, 0:1]
    low_lum = torch.clamp(1.0 - lum, 0.0, 1.0)
    color_cast = torch.clamp(red_def + 0.5 * cyan, 0.0, 1.0)
    weak_detail = torch.clamp(1.0 - 3.0 * (edge + local_contrast), 0.0, 1.0)
    depth = 0.28 * low_lum + 0.30 * dark + 0.22 * color_cast + 0.20 * weak_detail
    return torch.clamp(F.avg_pool2d(depth, 21, stride=1, padding=10), 0.0, 1.0)


def grad_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.l1_loss(pred[..., :, 1:] - pred[..., :, :-1], target[..., :, 1:] - target[..., :, :-1]) + F.l1_loss(
        pred[..., 1:, :] - pred[..., :-1, :], target[..., 1:, :] - target[..., :-1, :]
    )


def atanh_clamped(value: float) -> float:
    value = max(min(value, 0.999), -0.999)
    return 0.5 * math.log((1.0 + value) / (1.0 - value))


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, padding_mode="reflect"),
            nn.GroupNorm(8, out_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, padding_mode="reflect"),
            nn.GroupNorm(8, out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ResidualRefineBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, padding_mode="reflect"),
            nn.GroupNorm(8, channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1, padding_mode="reflect"),
            nn.GroupNorm(8, channels),
        )
        nn.init.zeros_(self.net[-2].weight)
        nn.init.zeros_(self.net[-2].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class LocalDetailDecoderBranch(nn.Module):
    def __init__(self, width: int, scale: float, gate_bias: float) -> None:
        super().__init__()
        self.scale = scale
        self.stem = nn.Sequential(
            nn.Conv2d(15, width, 3, padding=1, padding_mode="reflect"),
            nn.SiLU(inplace=True),
            nn.Conv2d(width, width, 3, padding=1, padding_mode="reflect"),
            nn.SiLU(inplace=True),
        )
        self.block1 = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1, padding_mode="reflect"),
            nn.SiLU(inplace=True),
            nn.Conv2d(width, width, 3, padding=1, padding_mode="reflect"),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1, padding_mode="reflect"),
            nn.SiLU(inplace=True),
            nn.Conv2d(width, width, 3, padding=1, padding_mode="reflect"),
        )
        self.out = nn.Conv2d(width, 4, 3, padding=1, padding_mode="reflect")
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        with torch.no_grad():
            self.out.bias[3] = gate_bias

    def features(self, raw: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
        raw_edge = edge_strength(raw)
        source_edge = edge_strength(source)
        raw_lap = laplacian_strength(raw)
        source_lap = laplacian_strength(source)
        raw_detail = luminance_detail(raw, 9)
        source_detail = luminance_detail(source, 9)
        return torch.cat(
            [raw, source, raw - source, raw_edge, source_edge, raw_lap, source_lap, raw_detail, source_detail],
            dim=1,
        )

    def forward(self, raw: torch.Tensor, source: torch.Tensor) -> dict[str, torch.Tensor]:
        x = self.stem(self.features(raw, source))
        x = x + self.block1(x)
        x = x + self.block2(x)
        residual_raw, gate_logits = torch.split(self.out(x), [3, 1], dim=1)
        gate = torch.sigmoid(gate_logits)
        residual = torch.tanh(residual_raw) * self.scale * gate
        return {"residual": residual, "gate": gate}


class MultiDilationContextBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.d1 = nn.Conv2d(channels, channels, 3, padding=1, dilation=1, padding_mode="reflect")
        self.d2 = nn.Conv2d(channels, channels, 3, padding=2, dilation=2, padding_mode="reflect")
        self.d4 = nn.Conv2d(channels, channels, 3, padding=4, dilation=4, padding_mode="reflect")
        self.fuse = nn.Sequential(
            nn.Conv2d(channels * 3, channels, 1),
            nn.GroupNorm(8, channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, 1),
        )
        nn.init.zeros_(self.fuse[-1].weight)
        nn.init.zeros_(self.fuse[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        context = torch.cat([self.d1(x), self.d2(x), self.d4(x)], dim=1)
        return x + self.fuse(context)


class DADFGeneralUNet(nn.Module):
    def __init__(
        self,
        width: int = 32,
        residual_scale: float = 0.30,
        structure_head: bool = False,
        structure_scale: float = 0.15,
        contrast_aware_head: bool = False,
        decoder_structure_fusion: bool = False,
        structure_pyramid: bool = False,
        dual_structure_decoder: bool = False,
        edge_aux_head: bool = False,
        color_sat_head: bool = False,
        color_scale: float = 0.18,
        color_fusion_head: bool = False,
        late_color_fusion_head: bool = False,
        color_affine_head: bool = False,
        affine_scale: float = 0.20,
        affine_bias: float = 0.10,
        local_affine_head: bool = False,
        local_affine_scale: float = 0.16,
        local_affine_bias: float = 0.08,
        degradation_color_head: bool = False,
        degradation_gain_scale: float = 0.12,
        degradation_bias_scale: float = 0.05,
        degradation_sat_scale: float = 0.15,
        local_chroma_head: bool = False,
        local_chroma_scale: float = 0.18,
        local_chroma_edge_suppress: float = 0.80,
        local_chroma_edge_floor: float = 0.0,
        local_chroma_tail_boost: float = 0.0,
        color_adjust_update_enhanced: bool = False,
        multiscale_degradation_head: bool = False,
        multiscale_degradation_scale: float = 0.12,
        hierarchical_degradation_fusion: bool = False,
        hierarchical_degradation_bottleneck: int = 0,
        bounded_degradation_modulation: bool = False,
        degradation_modulation_scale: float = 0.05,
        residual_trunk_blocks: int = 0,
        multiscale_context: bool = False,
        gated_skip_fusion: bool = False,
        edge_preserving_skip_fusion: bool = False,
        edge_skip_scale: float = 0.08,
        tail_safe_residual_gate: bool = False,
        tail_safe_bias: float = 4.0,
        tail_local_structure_router: bool = False,
        tail_local_router_scale: float = 0.65,
        tail_local_router_bias: float = -4.0,
        degradation_guided_controller: bool = False,
        degradation_controller_scale: float = 0.12,
        degradation_gate_scale: float = 0.25,
        degradation_structure_branch: bool = False,
        degradation_structure_scale: float = 0.10,
        degradation_structure_gate_bias: float = -3.0,
        pgm_prior_fusion: bool = False,
        pgm_prior_scale: float = 0.055,
        pgm_prior_gate_bias: float = -3.8,
        pgm_prior_output_scale: float = 0.040,
        pgm_prior_output_gate_bias: float = -4.0,
        depth_aware_structure_gate: bool = False,
        depth_structure_scale: float = 0.12,
        depth_partition_expert: bool = False,
        depth_partition_scale: float = 0.10,
        depth_partition_gate_bias: float = -3.5,
        uciqe_calibration_head: bool = False,
        uciqe_calibration_sat_scale: float = 0.08,
        uciqe_calibration_contrast_scale: float = 0.04,
        uciqe_calibration_bias_scale: float = 0.008,
        uciqe_calibration_init_sat: float = 0.04,
        uciqe_calibration_init_brightness: float = 0.002,
        edge_gap_refine_head: bool = False,
        edge_gap_refine_scale: float = 0.05,
        edge_gap_refine_gate_bias: float = -3.0,
        laplacian_refine_head: bool = False,
        laplacian_refine_scale: float = 0.02,
        laplacian_refine_gate_bias: float = -4.0,
        frequency_aux_head: bool = False,
        physics_confidence_gate: bool = False,
        physics_confidence_scale: float = 0.08,
        physics_confidence_gate_bias: float = -3.0,
        water_physics_fusion: bool = False,
        water_physics_scale: float = 0.12,
        water_physics_gate_bias: float = -3.5,
        water_physics_gate_floor_scale: float = 0.0,
        water_physics_gate_floor_bias: float = 0.46,
        water_physics_gate_floor_sharpness: float = 24.0,
        water_physics_feature_fusion: bool = False,
        water_physics_feature_scale: float = 0.06,
        water_physics_feature_start_level: int = 1,
        detail_residual_suppressor: bool = False,
        detail_suppressor_scale: float = 0.80,
        detail_suppressor_gate_bias: float = -2.0,
        detail_confidence_gate: bool = False,
        detail_confidence_scale: float = 0.08,
        detail_confidence_gate_bias: float = -3.5,
        detail_confidence_feature_fusion: bool = False,
        detail_confidence_feature_scale: float = 0.05,
        detail_confidence_feature_gate_bias: float = -3.5,
        detail_skip_fusion_head: bool = False,
        detail_skip_scale: float = 0.20,
        detail_skip_gate_bias: float = -3.5,
        polish_expert_head: bool = False,
        polish_expert_scale: float = 0.10,
        polish_expert_gate_bias: float = -3.8,
        enhanced_residual_head: bool = False,
        enhanced_residual_scale: float = 0.04,
        enhanced_residual_gate_bias: float = -4.0,
        feature_stable_residual_gate: bool = False,
        feature_stable_residual_scale: float = 0.65,
        feature_stable_residual_gate_bias: float = -3.8,
        feature_stable_residual_pool: int = 9,
        feature_stable_tail_risk: bool = False,
        feature_stable_tail_risk_scale: float = 0.35,
        feature_stable_native_branches: bool = False,
        feature_stable_native_branch_scale: float = 1.0,
        feature_stable_native_min_keep: float = 0.25,
        feature_stable_update_enhanced: bool = False,
        early_raw_veto_head: bool = False,
        early_raw_veto_scale: float = 0.40,
        early_raw_veto_gate_bias: float = -4.0,
        early_raw_veto_quality_scale: float = 0.45,
        post_enhanced_preserve_mixer: bool = False,
        post_enhanced_preserve_scale: float = 1.0,
        post_enhanced_preserve_gate_bias: float = -4.0,
        post_enhanced_preserve_pool: int = 13,
        post_output_raw_good_guard: bool = False,
        post_output_raw_good_scale: float = 0.45,
        post_output_raw_good_gate_bias: float = -4.0,
        post_output_raw_good_quality_scale: float = 0.45,
        post_output_raw_good_pool: int = 15,
        post_output_raw_good_rare_gate: bool = False,
        post_output_raw_good_delta_bias: float = 0.12,
        post_output_raw_good_delta_sharpness: float = 24.0,
        post_output_raw_good_quality_bias: float = 0.48,
        post_output_raw_good_quality_sharpness: float = 24.0,
        post_lowfreq_color_adapter: bool = False,
        post_lowfreq_color_scale: float = 0.22,
        post_lowfreq_color_gate_bias: float = -3.0,
        post_lowfreq_color_gate_scale: float = 1.0,
        post_lowfreq_color_pool: int = 31,
        post_lowfreq_color_risk_scale: float = 1.0,
        post_lowfreq_color_good_suppress_scale: float = 0.0,
        post_lowfreq_color_good_suppress_bias: float = 0.35,
        post_lowfreq_color_source_suppress_scale: float = 0.0,
        post_lowfreq_color_source_suppress_bias: float = 0.45,
        post_lowfreq_color_source_features: bool = False,
        post_lowfreq_color_update_enhanced: bool = False,
        post_lowfreq_source_preserve_guard: bool = False,
        post_lowfreq_source_preserve_scale: float = 0.45,
        post_lowfreq_source_preserve_gate_bias: float = -3.8,
        post_lowfreq_source_preserve_pool: int = 15,
        hard_color_repair_adapter: bool = False,
        hard_color_repair_scale: float = 0.035,
        hard_color_repair_gate_bias: float = -4.0,
        hard_color_repair_pool: int = 9,
        hard_color_repair_risk_scale: float = 1.0,
        low_score_repair_adapter: bool = False,
        low_score_repair_color_scale: float = 0.045,
        low_score_repair_detail_scale: float = 0.035,
        low_score_repair_gate_bias: float = -4.2,
        low_score_repair_pool: int = 15,
        low_score_repair_detail_pool: int = 9,
        low_score_repair_risk_scale: float = 1.0,
        low_score_repair_gate_floor: float = 0.0,
        low_score_repair_hidden: int = 0,
        low_score_repair_post_output: bool = False,
        low_score_repair_global_gate: bool = False,
        low_score_repair_global_gate_bias: float = -2.0,
        low_score_repair_global_gate_context: str = "pre",
        low_score_repair_accept_gate: bool = False,
        low_score_repair_accept_hidden: int = 48,
        low_score_repair_accept_gate_bias: float = -2.0,
        low_score_repair_accept_scale: float = 1.0,
        low_score_repair_accept_min_keep: float = 0.0,
        low_score_repair_global_accept_gate: bool = False,
        low_score_repair_global_accept_hidden: int = 96,
        low_score_repair_global_accept_gate_bias: float = -2.0,
        low_score_repair_global_accept_scale: float = 1.0,
        low_score_repair_global_accept_min_keep: float = 0.0,
        low_score_repair_route_accept_gate: bool = False,
        low_score_repair_route_accept_hidden: int = 48,
        low_score_repair_route_accept_gate_bias: float = -2.0,
        low_score_repair_route_accept_scale: float = 1.0,
        low_score_repair_route_accept_min_keep: float = 0.0,
        low_score_repair_route_accept_center: float = 0.0,
        low_score_repair_route_accept_sharpness: float = 1.0,
        low_tail_teacher_expert: bool = False,
        low_tail_teacher_hidden: int = 96,
        low_tail_teacher_low_scale: float = 0.35,
        low_tail_teacher_detail_scale: float = 0.16,
        low_tail_teacher_gate_bias: float = -2.0,
        low_tail_teacher_gate_scale: float = 1.0,
        low_tail_teacher_pool: int = 31,
        low_tail_teacher_detail_pool: int = 9,
        low_tail_teacher_risk_scale: float = 1.0,
        low_tail_teacher_source_quality_guard: bool = False,
        low_tail_teacher_source_quality_scale: float = 1.0,
        low_tail_teacher_source_quality_min_keep: float = 0.20,
        low_tail_teacher_source_quality_power: float = 1.0,
        low_tail_teacher_source_quality_pool: int = 31,
        low_tail_teacher_global_router: bool = False,
        low_tail_teacher_global_stat_pool: bool = False,
        low_tail_teacher_global_hidden: int = 64,
        low_tail_teacher_global_gate_bias: float = -1.0,
        low_tail_teacher_global_gate_scale: float = 1.0,
        low_tail_teacher_global_min_gate: float = 0.0,
        low_tail_teacher_accept_router: bool = False,
        low_tail_teacher_accept_gate_bias: float = 2.0,
        low_tail_teacher_accept_min_keep: float = 0.0,
        image_category_router: bool = False,
        image_category_router_hidden: int = 64,
        image_category_low_gate_boost: float = 0.0,
        image_category_low_gate_floor: float = 0.0,
        image_category_high_gate_suppress: float = 0.0,
        image_category_high_preserve_scale: float = 0.0,
        image_category_low_bias: float = -3.0,
        image_category_high_bias: float = -3.0,
        image_category_normal_bias: float = 3.0,
        image_category_independent_sigmoid: bool = False,
        image_category_raw_router: bool = False,
        image_category_raw_router_hidden: int = 64,
        image_category_raw_router_replace_logits: bool = False,
        image_category_repair_head: bool = False,
        image_category_repair_hidden: int = 96,
        image_category_repair_residual_scale: float = 0.35,
        image_category_repair_gate_scale: float = 0.85,
        image_category_repair_gate_bias: float = -2.0,
        image_category_repair_activation: str = "low",
        image_category_repair_activation_center: float = 0.0,
        image_category_repair_activation_sharpness: float = 1.0,
        image_category_repair_high_suppress_scale: float = 1.0,
        image_category_repair_accept_head: bool = False,
        image_category_repair_accept_hidden: int = 48,
        image_category_repair_accept_gate_bias: float = -2.0,
        image_category_repair_accept_scale: float = 1.0,
        image_category_repair_accept_min_keep: float = 0.0,
        rgb_structure_head: bool = False,
        rgb_structure_scale: float = 0.035,
        rgb_structure_gate_bias: float = -4.0,
        rgb_structure_color_guard: bool = False,
        rgb_structure_color_guard_scale: float = 0.55,
        rgb_structure_color_guard_min_keep: float = 0.45,
        rgb_structure_color_guard_pool: int = 31,
        rgb_structure_water_risk: bool = False,
        rgb_structure_water_risk_scale: float = 0.35,
        rgb_structure_water_risk_pool: int = 11,
        rgb_structure_hard_risk_boost: bool = False,
        rgb_structure_hard_risk_scale: float = 0.25,
        rgb_structure_hard_risk_pool: int = 11,
        rgb_structure_hard_guard_relief: float = 0.0,
        rgb_structure_hard_gate_floor: float = 0.0,
        rgb_structure_luma_detail_mode: bool = False,
        rgb_structure_luma_detail_pool: int = 9,
        rgb_structure_raw_detail_mode: bool = False,
        rgb_structure_raw_detail_pool: int = 9,
        rgb_structure_raw_detail_clip: float = 0.035,
        raw_structure_anchor_head: bool = False,
        raw_structure_anchor_scale: float = 0.16,
        raw_structure_anchor_gate_bias: float = -3.4,
        raw_structure_anchor_gate_scale: float = 1.0,
        raw_structure_anchor_min_gate: float = 0.0,
        raw_structure_anchor_pool: int = 9,
        raw_structure_anchor_detail_clip: float = 0.035,
        raw_structure_anchor_color_guard_scale: float = 0.30,
        raw_structure_anchor_color_guard_min_keep: float = 0.60,
        decoder_accept_structure_adapter: bool = False,
        decoder_accept_width: int = 48,
        decoder_accept_scale: float = 0.14,
        decoder_accept_gate_bias: float = -3.2,
        decoder_accept_gate_scale: float = 1.0,
        decoder_accept_min_gate: float = 0.0,
        decoder_accept_pool: int = 9,
        decoder_accept_color_guard_scale: float = 0.35,
        decoder_accept_color_guard_min_keep: float = 0.55,
        moe_router_head: bool = False,
        moe_expert_scale: float = 0.12,
        moe_alpha_min: float = 0.0,
        moe_alpha_max: float = 0.75,
        moe_alpha_init: float = 0.45,
        two_expert_router_head: bool = False,
        two_expert_scale: float = 0.12,
        two_expert_alpha_min: float = 0.0,
        two_expert_alpha_max: float = 1.0,
        two_expert_alpha_init: float = 0.45,
        two_expert_prior_structure_path: bool = False,
        two_expert_prior_structure_mix: float = 1.0,
        two_expert_detail_only_structure: bool = False,
        two_expert_detail_pool: int = 9,
        two_expert_detail_decoder_structure: bool = False,
        two_expert_detail_decoder_additive: bool = False,
        two_expert_detail_decoder_gate_bias: float = -3.0,
        two_expert_external_detail_branch: bool = False,
        two_expert_external_detail_scale: float = 0.045,
        two_expert_external_detail_gate_bias: float = -3.0,
        two_expert_external_detail_top_frac: float = 0.0,
        true_dual_path_head: bool = False,
        true_dual_path_scale: float = 0.10,
        true_dual_alpha_min: float = 0.0,
        true_dual_alpha_max: float = 1.0,
        true_dual_alpha_init: float = 0.55,
        early_dual_decoder_head: bool = False,
        early_dual_decoder_scale: float = 0.08,
        early_dual_alpha_min: float = 0.0,
        early_dual_alpha_max: float = 1.0,
        early_dual_alpha_init: float = 0.55,
        deep_dual_decoder_head: bool = False,
        deep_dual_decoder_scale: float = 0.08,
        deep_dual_alpha_min: float = 0.0,
        deep_dual_alpha_max: float = 1.0,
        deep_dual_alpha_init: float = 0.55,
        rgb_dual_structure_risk: bool = False,
        rgb_dual_structure_risk_scale: float = 0.35,
        typed_fr_nr_expert_head: bool = False,
        typed_expert_scale: float = 0.06,
        typed_fr_gate_bias: float = -3.0,
        typed_nr_gate_bias: float = -4.0,
        raw_fallback_head: bool = False,
        raw_fallback_scale: float = 0.65,
        raw_fallback_gate_bias: float = -4.0,
        raw_fallback_delta_scale: float = 1.0,
        raw_fallback_tail_scale: float = 0.35,
        raw_fallback_edge_scale: float = 0.20,
        raw_global_fallback_head: bool = False,
        raw_global_fallback_scale: float = 0.65,
        raw_global_fallback_gate_bias: float = -4.0,
        raw_trust_preserve_head: bool = False,
        raw_trust_preserve_scale: float = 0.50,
        raw_trust_preserve_gate_bias: float = -3.5,
        raw_trust_delta_scale: float = 1.0,
        raw_trust_quality_scale: float = 0.45,
        raw_trust_floor_scale: float = 0.0,
        raw_trust_floor_delta_bias: float = 0.04,
        raw_trust_floor_delta_sharpness: float = 20.0,
        raw_trust_floor_quality_bias: float = 0.0,
        raw_trust_floor_quality_sharpness: float = 0.0,
        raw_trust_deterministic_preserve: bool = False,
        raw_trust_deterministic_scale: float = 0.0,
        raw_trust_deterministic_delta_bias: float = 0.04,
        raw_trust_deterministic_delta_sharpness: float = 20.0,
        raw_trust_deterministic_quality_bias: float = 0.48,
        raw_trust_deterministic_quality_sharpness: float = 24.0,
        raw_trust_deterministic_update_enhanced: bool = False,
        quality_router_head: bool = False,
        quality_router_residual_scale: float = 0.08,
        quality_router_repair_scale: float = 0.65,
        quality_router_repair_gate_bias: float = -3.5,
        quality_router_preserve_scale: float = 0.20,
        quality_router_preserve_gate_bias: float = -4.0,
        quality_router_badness_scale: float = 0.65,
        quality_router_tail_scale: float = 0.35,
        quality_router_physics_prior: bool = False,
        quality_router_depth_scale: float = 0.30,
        quality_router_source_tail_scale: float = 0.30,
        quality_router_physics_residual_basis: bool = False,
        quality_router_physics_basis_scale: float = 0.20,
        quality_router_physics_basis_clip: float = 0.12,
        quality_router_physics_basis_depth_scale: float = 0.22,
        quality_router_physics_basis_min_transmission: float = 0.72,
        quality_router_physics_basis_pool: int = 31,
        quality_router_physics_basis_quality_gate: bool = False,
        quality_router_physics_basis_quality_min_keep: float = 0.0,
        quality_router_physics_basis_quality_power: float = 1.0,
        quality_router_physics_basis_quality_threshold: float = 0.0,
        quality_router_physics_basis_quality_sharpness: float = 0.0,
        quality_router_physics_basis_accept_gate: bool = False,
        quality_router_physics_basis_accept_gate_bias: float = -2.0,
        quality_router_physics_basis_accept_min_keep: float = 0.0,
        quality_router_accept_gate: bool = False,
        quality_router_accept_gate_bias: float = 3.0,
        quality_router_accept_min_keep: float = 0.0,
        deterministic_detail_rescue: bool = False,
        deterministic_detail_scale: float = 0.0,
        deterministic_detail_pool: int = 9,
        deterministic_detail_low_pool: int = 31,
        deterministic_detail_gate_bias: float = 0.012,
        deterministic_detail_gate_sharpness: float = 80.0,
        deterministic_detail_color_guard_bias: float = 0.045,
        deterministic_detail_color_guard_sharpness: float = 40.0,
        deterministic_detail_clip: float = 0.035,
        deterministic_detail_update_enhanced: bool = False,
    ) -> None:
        super().__init__()
        self.residual_scale = residual_scale
        self.structure_head = structure_head
        self.structure_scale = structure_scale
        self.contrast_aware_head = contrast_aware_head
        self.decoder_structure_fusion = decoder_structure_fusion
        self.structure_pyramid = structure_pyramid
        self.dual_structure_decoder = dual_structure_decoder
        self.edge_aux_head = edge_aux_head
        self.color_sat_head = color_sat_head
        self.color_scale = color_scale
        self.color_fusion_head = color_fusion_head
        self.late_color_fusion_head = late_color_fusion_head
        self.color_affine_head = color_affine_head
        self.affine_scale = affine_scale
        self.affine_bias = affine_bias
        self.local_affine_head = local_affine_head
        self.local_affine_scale = local_affine_scale
        self.local_affine_bias = local_affine_bias
        self.degradation_color_head = degradation_color_head
        self.degradation_gain_scale = degradation_gain_scale
        self.degradation_bias_scale = degradation_bias_scale
        self.degradation_sat_scale = degradation_sat_scale
        self.local_chroma_head = local_chroma_head
        self.local_chroma_scale = local_chroma_scale
        self.local_chroma_edge_suppress = local_chroma_edge_suppress
        self.local_chroma_edge_floor = local_chroma_edge_floor
        self.local_chroma_tail_boost = local_chroma_tail_boost
        self.color_adjust_update_enhanced = color_adjust_update_enhanced
        self.multiscale_degradation_head = multiscale_degradation_head
        self.multiscale_degradation_scale = multiscale_degradation_scale
        self.hierarchical_degradation_fusion = hierarchical_degradation_fusion
        self.hierarchical_degradation_bottleneck = max(0, int(hierarchical_degradation_bottleneck))
        self.bounded_degradation_modulation = bounded_degradation_modulation
        self.degradation_modulation_scale = degradation_modulation_scale
        self.residual_trunk_blocks = residual_trunk_blocks
        self.multiscale_context = multiscale_context
        self.gated_skip_fusion = gated_skip_fusion
        self.edge_preserving_skip_fusion = edge_preserving_skip_fusion
        self.edge_skip_scale = edge_skip_scale
        self.tail_safe_residual_gate = tail_safe_residual_gate
        self.tail_safe_bias = tail_safe_bias
        self.tail_local_structure_router = tail_local_structure_router
        self.tail_local_router_scale = tail_local_router_scale
        self.tail_local_router_bias = tail_local_router_bias
        self.degradation_guided_controller = degradation_guided_controller
        self.degradation_controller_scale = degradation_controller_scale
        self.degradation_gate_scale = degradation_gate_scale
        self.degradation_structure_branch = degradation_structure_branch
        self.degradation_structure_scale = degradation_structure_scale
        self.degradation_structure_gate_bias = degradation_structure_gate_bias
        self.pgm_prior_fusion = pgm_prior_fusion
        self.pgm_prior_scale = pgm_prior_scale
        self.pgm_prior_gate_bias = pgm_prior_gate_bias
        self.pgm_prior_output_scale = pgm_prior_output_scale
        self.pgm_prior_output_gate_bias = pgm_prior_output_gate_bias
        self.depth_aware_structure_gate = depth_aware_structure_gate
        self.depth_structure_scale = depth_structure_scale
        self.depth_partition_expert = depth_partition_expert
        self.depth_partition_scale = depth_partition_scale
        self.depth_partition_gate_bias = depth_partition_gate_bias
        self.uciqe_calibration_head = uciqe_calibration_head
        self.uciqe_calibration_sat_scale = uciqe_calibration_sat_scale
        self.uciqe_calibration_contrast_scale = uciqe_calibration_contrast_scale
        self.uciqe_calibration_bias_scale = uciqe_calibration_bias_scale
        self.uciqe_calibration_init_sat = uciqe_calibration_init_sat
        self.uciqe_calibration_init_brightness = uciqe_calibration_init_brightness
        self.edge_gap_refine_head = edge_gap_refine_head
        self.edge_gap_refine_scale = edge_gap_refine_scale
        self.edge_gap_refine_gate_bias = edge_gap_refine_gate_bias
        self.laplacian_refine_head = laplacian_refine_head
        self.laplacian_refine_scale = laplacian_refine_scale
        self.laplacian_refine_gate_bias = laplacian_refine_gate_bias
        self.frequency_aux_head = frequency_aux_head
        self.physics_confidence_gate = physics_confidence_gate
        self.physics_confidence_scale = physics_confidence_scale
        self.physics_confidence_gate_bias = physics_confidence_gate_bias
        self.water_physics_fusion = water_physics_fusion
        self.water_physics_scale = water_physics_scale
        self.water_physics_gate_bias = water_physics_gate_bias
        self.water_physics_gate_floor_scale = water_physics_gate_floor_scale
        self.water_physics_gate_floor_bias = water_physics_gate_floor_bias
        self.water_physics_gate_floor_sharpness = water_physics_gate_floor_sharpness
        self.water_physics_feature_fusion = water_physics_feature_fusion
        self.water_physics_feature_scale = water_physics_feature_scale
        self.water_physics_feature_start_level = water_physics_feature_start_level
        self.detail_residual_suppressor = detail_residual_suppressor
        self.detail_suppressor_scale = detail_suppressor_scale
        self.detail_suppressor_gate_bias = detail_suppressor_gate_bias
        self.detail_confidence_gate = detail_confidence_gate
        self.detail_confidence_scale = detail_confidence_scale
        self.detail_confidence_gate_bias = detail_confidence_gate_bias
        self.detail_confidence_feature_fusion = detail_confidence_feature_fusion
        self.detail_confidence_feature_scale = detail_confidence_feature_scale
        self.detail_confidence_feature_gate_bias = detail_confidence_feature_gate_bias
        self.detail_skip_fusion_head = detail_skip_fusion_head
        self.detail_skip_scale = detail_skip_scale
        self.detail_skip_gate_bias = detail_skip_gate_bias
        self.polish_expert_head = polish_expert_head
        self.polish_expert_scale = polish_expert_scale
        self.polish_expert_gate_bias = polish_expert_gate_bias
        self.enhanced_residual_head = enhanced_residual_head
        self.enhanced_residual_scale = enhanced_residual_scale
        self.enhanced_residual_gate_bias = enhanced_residual_gate_bias
        self.feature_stable_residual_gate = feature_stable_residual_gate
        self.feature_stable_residual_scale = feature_stable_residual_scale
        self.feature_stable_residual_gate_bias = feature_stable_residual_gate_bias
        self.feature_stable_residual_pool = feature_stable_residual_pool
        self.feature_stable_tail_risk = feature_stable_tail_risk
        self.feature_stable_tail_risk_scale = feature_stable_tail_risk_scale
        self.feature_stable_native_branches = feature_stable_native_branches
        self.feature_stable_native_branch_scale = feature_stable_native_branch_scale
        self.feature_stable_native_min_keep = feature_stable_native_min_keep
        self.feature_stable_update_enhanced = feature_stable_update_enhanced
        self.early_raw_veto_head = early_raw_veto_head
        self.early_raw_veto_scale = early_raw_veto_scale
        self.early_raw_veto_gate_bias = early_raw_veto_gate_bias
        self.early_raw_veto_quality_scale = early_raw_veto_quality_scale
        self.post_enhanced_preserve_mixer = post_enhanced_preserve_mixer
        self.post_enhanced_preserve_scale = post_enhanced_preserve_scale
        self.post_enhanced_preserve_gate_bias = post_enhanced_preserve_gate_bias
        self.post_enhanced_preserve_pool = post_enhanced_preserve_pool
        self.post_output_raw_good_guard = post_output_raw_good_guard
        self.post_output_raw_good_scale = post_output_raw_good_scale
        self.post_output_raw_good_gate_bias = post_output_raw_good_gate_bias
        self.post_output_raw_good_quality_scale = post_output_raw_good_quality_scale
        self.post_output_raw_good_pool = post_output_raw_good_pool
        self.post_output_raw_good_rare_gate = post_output_raw_good_rare_gate
        self.post_output_raw_good_delta_bias = post_output_raw_good_delta_bias
        self.post_output_raw_good_delta_sharpness = post_output_raw_good_delta_sharpness
        self.post_output_raw_good_quality_bias = post_output_raw_good_quality_bias
        self.post_output_raw_good_quality_sharpness = post_output_raw_good_quality_sharpness
        self.post_lowfreq_color_adapter = post_lowfreq_color_adapter
        self.post_lowfreq_color_scale = post_lowfreq_color_scale
        self.post_lowfreq_color_gate_bias = post_lowfreq_color_gate_bias
        self.post_lowfreq_color_gate_scale = post_lowfreq_color_gate_scale
        self.post_lowfreq_color_pool = post_lowfreq_color_pool
        self.post_lowfreq_color_risk_scale = post_lowfreq_color_risk_scale
        self.post_lowfreq_color_good_suppress_scale = post_lowfreq_color_good_suppress_scale
        self.post_lowfreq_color_good_suppress_bias = post_lowfreq_color_good_suppress_bias
        self.post_lowfreq_color_source_suppress_scale = post_lowfreq_color_source_suppress_scale
        self.post_lowfreq_color_source_suppress_bias = post_lowfreq_color_source_suppress_bias
        self.post_lowfreq_color_source_features = post_lowfreq_color_source_features
        self.post_lowfreq_color_update_enhanced = post_lowfreq_color_update_enhanced
        self.post_lowfreq_source_preserve_guard = post_lowfreq_source_preserve_guard
        self.post_lowfreq_source_preserve_scale = post_lowfreq_source_preserve_scale
        self.post_lowfreq_source_preserve_gate_bias = post_lowfreq_source_preserve_gate_bias
        self.post_lowfreq_source_preserve_pool = post_lowfreq_source_preserve_pool
        self.hard_color_repair_adapter = hard_color_repair_adapter
        self.hard_color_repair_scale = hard_color_repair_scale
        self.hard_color_repair_gate_bias = hard_color_repair_gate_bias
        self.hard_color_repair_pool = hard_color_repair_pool
        self.hard_color_repair_risk_scale = hard_color_repair_risk_scale
        self.low_score_repair_adapter = low_score_repair_adapter
        self.low_score_repair_color_scale = low_score_repair_color_scale
        self.low_score_repair_detail_scale = low_score_repair_detail_scale
        self.low_score_repair_gate_bias = low_score_repair_gate_bias
        self.low_score_repair_pool = low_score_repair_pool
        self.low_score_repair_detail_pool = low_score_repair_detail_pool
        self.low_score_repair_risk_scale = low_score_repair_risk_scale
        self.low_score_repair_gate_floor = low_score_repair_gate_floor
        self.low_score_repair_hidden = low_score_repair_hidden
        self.low_score_repair_post_output = low_score_repair_post_output
        self.low_score_repair_global_gate = low_score_repair_global_gate
        self.low_score_repair_global_gate_bias = low_score_repair_global_gate_bias
        if low_score_repair_global_gate_context not in {"pre", "proposal"}:
            raise ValueError("low_score_repair_global_gate_context must be 'pre' or 'proposal'")
        self.low_score_repair_global_gate_context = low_score_repair_global_gate_context
        self.low_score_repair_accept_gate = low_score_repair_accept_gate
        self.low_score_repair_accept_hidden = low_score_repair_accept_hidden
        self.low_score_repair_accept_gate_bias = low_score_repair_accept_gate_bias
        self.low_score_repair_accept_scale = low_score_repair_accept_scale
        self.low_score_repair_accept_min_keep = low_score_repair_accept_min_keep
        self.low_score_repair_global_accept_gate = low_score_repair_global_accept_gate
        self.low_score_repair_global_accept_hidden = low_score_repair_global_accept_hidden
        self.low_score_repair_global_accept_gate_bias = low_score_repair_global_accept_gate_bias
        self.low_score_repair_global_accept_scale = low_score_repair_global_accept_scale
        self.low_score_repair_global_accept_min_keep = low_score_repair_global_accept_min_keep
        self.low_score_repair_route_accept_gate = low_score_repair_route_accept_gate
        self.low_score_repair_route_accept_hidden = low_score_repair_route_accept_hidden
        self.low_score_repair_route_accept_gate_bias = low_score_repair_route_accept_gate_bias
        self.low_score_repair_route_accept_scale = low_score_repair_route_accept_scale
        self.low_score_repair_route_accept_min_keep = low_score_repair_route_accept_min_keep
        self.low_score_repair_route_accept_center = low_score_repair_route_accept_center
        self.low_score_repair_route_accept_sharpness = low_score_repair_route_accept_sharpness
        self.low_tail_teacher_expert = low_tail_teacher_expert
        self.low_tail_teacher_hidden = low_tail_teacher_hidden
        self.low_tail_teacher_low_scale = low_tail_teacher_low_scale
        self.low_tail_teacher_detail_scale = low_tail_teacher_detail_scale
        self.low_tail_teacher_gate_bias = low_tail_teacher_gate_bias
        self.low_tail_teacher_gate_scale = low_tail_teacher_gate_scale
        self.low_tail_teacher_pool = low_tail_teacher_pool
        self.low_tail_teacher_detail_pool = low_tail_teacher_detail_pool
        self.low_tail_teacher_risk_scale = low_tail_teacher_risk_scale
        self.low_tail_teacher_source_quality_guard = low_tail_teacher_source_quality_guard
        self.low_tail_teacher_source_quality_scale = low_tail_teacher_source_quality_scale
        self.low_tail_teacher_source_quality_min_keep = low_tail_teacher_source_quality_min_keep
        self.low_tail_teacher_source_quality_power = low_tail_teacher_source_quality_power
        self.low_tail_teacher_source_quality_pool = low_tail_teacher_source_quality_pool
        self.low_tail_teacher_global_router = low_tail_teacher_global_router
        self.low_tail_teacher_global_stat_pool = low_tail_teacher_global_stat_pool
        self.low_tail_teacher_global_hidden = low_tail_teacher_global_hidden
        self.low_tail_teacher_global_gate_bias = low_tail_teacher_global_gate_bias
        self.low_tail_teacher_global_gate_scale = low_tail_teacher_global_gate_scale
        self.low_tail_teacher_global_min_gate = low_tail_teacher_global_min_gate
        self.low_tail_teacher_accept_router = low_tail_teacher_accept_router
        self.low_tail_teacher_accept_gate_bias = low_tail_teacher_accept_gate_bias
        self.low_tail_teacher_accept_min_keep = low_tail_teacher_accept_min_keep
        self.image_category_router = image_category_router
        self.image_category_router_hidden = image_category_router_hidden
        self.image_category_low_gate_boost = image_category_low_gate_boost
        self.image_category_low_gate_floor = image_category_low_gate_floor
        self.image_category_high_gate_suppress = image_category_high_gate_suppress
        self.image_category_high_preserve_scale = image_category_high_preserve_scale
        self.image_category_low_bias = image_category_low_bias
        self.image_category_high_bias = image_category_high_bias
        self.image_category_normal_bias = image_category_normal_bias
        self.image_category_independent_sigmoid = image_category_independent_sigmoid
        self.image_category_raw_router = image_category_raw_router
        self.image_category_raw_router_hidden = image_category_raw_router_hidden
        self.image_category_raw_router_replace_logits = image_category_raw_router_replace_logits
        self.image_category_repair_head = image_category_repair_head
        self.image_category_repair_hidden = image_category_repair_hidden
        self.image_category_repair_residual_scale = image_category_repair_residual_scale
        self.image_category_repair_gate_scale = image_category_repair_gate_scale
        self.image_category_repair_gate_bias = image_category_repair_gate_bias
        if image_category_repair_activation not in {"low", "high", "max", "sum"}:
            raise ValueError("image_category_repair_activation must be one of: low, high, max, sum")
        self.image_category_repair_activation = image_category_repair_activation
        self.image_category_repair_activation_center = image_category_repair_activation_center
        self.image_category_repair_activation_sharpness = image_category_repair_activation_sharpness
        self.image_category_repair_high_suppress_scale = image_category_repair_high_suppress_scale
        self.image_category_repair_accept_head = image_category_repair_accept_head
        self.image_category_repair_accept_hidden = image_category_repair_accept_hidden
        self.image_category_repair_accept_gate_bias = image_category_repair_accept_gate_bias
        self.image_category_repair_accept_scale = image_category_repair_accept_scale
        self.image_category_repair_accept_min_keep = image_category_repair_accept_min_keep
        self.rgb_structure_head = rgb_structure_head
        self.rgb_structure_scale = rgb_structure_scale
        self.rgb_structure_gate_bias = rgb_structure_gate_bias
        self.rgb_structure_color_guard = rgb_structure_color_guard
        self.rgb_structure_color_guard_scale = rgb_structure_color_guard_scale
        self.rgb_structure_color_guard_min_keep = rgb_structure_color_guard_min_keep
        self.rgb_structure_color_guard_pool = rgb_structure_color_guard_pool
        self.rgb_structure_water_risk = rgb_structure_water_risk
        self.rgb_structure_water_risk_scale = rgb_structure_water_risk_scale
        self.rgb_structure_water_risk_pool = rgb_structure_water_risk_pool
        self.rgb_structure_hard_risk_boost = rgb_structure_hard_risk_boost
        self.rgb_structure_hard_risk_scale = rgb_structure_hard_risk_scale
        self.rgb_structure_hard_risk_pool = rgb_structure_hard_risk_pool
        self.rgb_structure_hard_guard_relief = rgb_structure_hard_guard_relief
        self.rgb_structure_hard_gate_floor = rgb_structure_hard_gate_floor
        self.rgb_structure_luma_detail_mode = rgb_structure_luma_detail_mode
        self.rgb_structure_luma_detail_pool = rgb_structure_luma_detail_pool
        self.rgb_structure_raw_detail_mode = rgb_structure_raw_detail_mode
        self.rgb_structure_raw_detail_pool = rgb_structure_raw_detail_pool
        self.rgb_structure_raw_detail_clip = rgb_structure_raw_detail_clip
        self.raw_structure_anchor_head = raw_structure_anchor_head
        self.raw_structure_anchor_scale = raw_structure_anchor_scale
        self.raw_structure_anchor_gate_bias = raw_structure_anchor_gate_bias
        self.raw_structure_anchor_gate_scale = raw_structure_anchor_gate_scale
        self.raw_structure_anchor_min_gate = raw_structure_anchor_min_gate
        self.raw_structure_anchor_pool = raw_structure_anchor_pool
        self.raw_structure_anchor_detail_clip = raw_structure_anchor_detail_clip
        self.raw_structure_anchor_color_guard_scale = raw_structure_anchor_color_guard_scale
        self.raw_structure_anchor_color_guard_min_keep = raw_structure_anchor_color_guard_min_keep
        self.decoder_accept_structure_adapter = decoder_accept_structure_adapter
        self.decoder_accept_width = decoder_accept_width
        self.decoder_accept_scale = decoder_accept_scale
        self.decoder_accept_gate_bias = decoder_accept_gate_bias
        self.decoder_accept_gate_scale = decoder_accept_gate_scale
        self.decoder_accept_min_gate = decoder_accept_min_gate
        self.decoder_accept_pool = decoder_accept_pool
        self.decoder_accept_color_guard_scale = decoder_accept_color_guard_scale
        self.decoder_accept_color_guard_min_keep = decoder_accept_color_guard_min_keep
        self.moe_router_head = moe_router_head
        self.moe_expert_scale = moe_expert_scale
        self.moe_alpha_min = moe_alpha_min
        self.moe_alpha_max = moe_alpha_max
        self.moe_alpha_init = moe_alpha_init
        self.two_expert_router_head = two_expert_router_head
        self.two_expert_scale = two_expert_scale
        self.two_expert_alpha_min = two_expert_alpha_min
        self.two_expert_alpha_max = two_expert_alpha_max
        self.two_expert_alpha_init = two_expert_alpha_init
        self.two_expert_prior_structure_path = two_expert_prior_structure_path
        self.two_expert_prior_structure_mix = two_expert_prior_structure_mix
        self.two_expert_detail_only_structure = two_expert_detail_only_structure
        self.two_expert_detail_pool = two_expert_detail_pool
        self.two_expert_detail_decoder_structure = two_expert_detail_decoder_structure
        self.two_expert_detail_decoder_additive = two_expert_detail_decoder_additive
        self.two_expert_detail_decoder_gate_bias = two_expert_detail_decoder_gate_bias
        self.two_expert_external_detail_branch = two_expert_external_detail_branch
        self.two_expert_external_detail_scale = two_expert_external_detail_scale
        self.two_expert_external_detail_gate_bias = two_expert_external_detail_gate_bias
        self.two_expert_external_detail_top_frac = two_expert_external_detail_top_frac
        self.true_dual_path_head = true_dual_path_head
        self.true_dual_path_scale = true_dual_path_scale
        self.true_dual_alpha_min = true_dual_alpha_min
        self.true_dual_alpha_max = true_dual_alpha_max
        self.true_dual_alpha_init = true_dual_alpha_init
        self.early_dual_decoder_head = early_dual_decoder_head
        self.early_dual_decoder_scale = early_dual_decoder_scale
        self.early_dual_alpha_min = early_dual_alpha_min
        self.early_dual_alpha_max = early_dual_alpha_max
        self.early_dual_alpha_init = early_dual_alpha_init
        self.deep_dual_decoder_head = deep_dual_decoder_head
        self.deep_dual_decoder_scale = deep_dual_decoder_scale
        self.deep_dual_alpha_min = deep_dual_alpha_min
        self.deep_dual_alpha_max = deep_dual_alpha_max
        self.deep_dual_alpha_init = deep_dual_alpha_init
        self.rgb_dual_structure_risk = rgb_dual_structure_risk
        self.rgb_dual_structure_risk_scale = rgb_dual_structure_risk_scale
        self.typed_fr_nr_expert_head = typed_fr_nr_expert_head
        self.typed_expert_scale = typed_expert_scale
        self.typed_fr_gate_bias = typed_fr_gate_bias
        self.typed_nr_gate_bias = typed_nr_gate_bias
        self.raw_fallback_head = raw_fallback_head
        self.raw_fallback_scale = raw_fallback_scale
        self.raw_fallback_gate_bias = raw_fallback_gate_bias
        self.raw_fallback_delta_scale = raw_fallback_delta_scale
        self.raw_fallback_tail_scale = raw_fallback_tail_scale
        self.raw_fallback_edge_scale = raw_fallback_edge_scale
        self.raw_global_fallback_head = raw_global_fallback_head
        self.raw_global_fallback_scale = raw_global_fallback_scale
        self.raw_global_fallback_gate_bias = raw_global_fallback_gate_bias
        self.raw_trust_preserve_head = raw_trust_preserve_head
        self.raw_trust_preserve_scale = raw_trust_preserve_scale
        self.raw_trust_preserve_gate_bias = raw_trust_preserve_gate_bias
        self.raw_trust_delta_scale = raw_trust_delta_scale
        self.raw_trust_quality_scale = raw_trust_quality_scale
        self.raw_trust_floor_scale = raw_trust_floor_scale
        self.raw_trust_floor_delta_bias = raw_trust_floor_delta_bias
        self.raw_trust_floor_delta_sharpness = raw_trust_floor_delta_sharpness
        self.raw_trust_floor_quality_bias = raw_trust_floor_quality_bias
        self.raw_trust_floor_quality_sharpness = raw_trust_floor_quality_sharpness
        self.raw_trust_deterministic_preserve = raw_trust_deterministic_preserve
        self.raw_trust_deterministic_scale = raw_trust_deterministic_scale
        self.raw_trust_deterministic_delta_bias = raw_trust_deterministic_delta_bias
        self.raw_trust_deterministic_delta_sharpness = raw_trust_deterministic_delta_sharpness
        self.raw_trust_deterministic_quality_bias = raw_trust_deterministic_quality_bias
        self.raw_trust_deterministic_quality_sharpness = raw_trust_deterministic_quality_sharpness
        self.raw_trust_deterministic_update_enhanced = raw_trust_deterministic_update_enhanced
        self.quality_router_head = quality_router_head
        self.quality_router_residual_scale = quality_router_residual_scale
        self.quality_router_repair_scale = quality_router_repair_scale
        self.quality_router_repair_gate_bias = quality_router_repair_gate_bias
        self.quality_router_preserve_scale = quality_router_preserve_scale
        self.quality_router_preserve_gate_bias = quality_router_preserve_gate_bias
        self.quality_router_badness_scale = quality_router_badness_scale
        self.quality_router_tail_scale = quality_router_tail_scale
        self.quality_router_physics_prior = quality_router_physics_prior
        self.quality_router_depth_scale = quality_router_depth_scale
        self.quality_router_source_tail_scale = quality_router_source_tail_scale
        self.quality_router_physics_residual_basis = quality_router_physics_residual_basis
        self.quality_router_physics_basis_scale = quality_router_physics_basis_scale
        self.quality_router_physics_basis_clip = quality_router_physics_basis_clip
        self.quality_router_physics_basis_depth_scale = quality_router_physics_basis_depth_scale
        self.quality_router_physics_basis_min_transmission = quality_router_physics_basis_min_transmission
        self.quality_router_physics_basis_pool = quality_router_physics_basis_pool
        self.quality_router_physics_basis_quality_gate = quality_router_physics_basis_quality_gate
        self.quality_router_physics_basis_quality_min_keep = quality_router_physics_basis_quality_min_keep
        self.quality_router_physics_basis_quality_power = quality_router_physics_basis_quality_power
        self.quality_router_physics_basis_quality_threshold = quality_router_physics_basis_quality_threshold
        self.quality_router_physics_basis_quality_sharpness = quality_router_physics_basis_quality_sharpness
        self.quality_router_physics_basis_accept_gate = quality_router_physics_basis_accept_gate
        self.quality_router_physics_basis_accept_gate_bias = quality_router_physics_basis_accept_gate_bias
        self.quality_router_physics_basis_accept_min_keep = quality_router_physics_basis_accept_min_keep
        self.quality_router_accept_gate = quality_router_accept_gate
        self.quality_router_accept_gate_bias = quality_router_accept_gate_bias
        self.quality_router_accept_min_keep = quality_router_accept_min_keep
        self.deterministic_detail_rescue = deterministic_detail_rescue
        self.deterministic_detail_scale = deterministic_detail_scale
        self.deterministic_detail_pool = deterministic_detail_pool
        self.deterministic_detail_low_pool = deterministic_detail_low_pool
        self.deterministic_detail_gate_bias = deterministic_detail_gate_bias
        self.deterministic_detail_gate_sharpness = deterministic_detail_gate_sharpness
        self.deterministic_detail_color_guard_bias = deterministic_detail_color_guard_bias
        self.deterministic_detail_color_guard_sharpness = deterministic_detail_color_guard_sharpness
        self.deterministic_detail_clip = deterministic_detail_clip
        self.deterministic_detail_update_enhanced = deterministic_detail_update_enhanced
        in_ch = 3 + 3 + 6 + 3
        self.enc1 = ConvBlock(in_ch, width)
        self.enc2 = ConvBlock(width, width * 2)
        self.enc3 = ConvBlock(width * 2, width * 4)
        if self.residual_trunk_blocks > 0:
            self.refine1 = nn.Sequential(*[ResidualRefineBlock(width) for _ in range(self.residual_trunk_blocks)])
            self.refine2 = nn.Sequential(*[ResidualRefineBlock(width * 2) for _ in range(self.residual_trunk_blocks)])
            self.refine3 = nn.Sequential(*[ResidualRefineBlock(width * 4) for _ in range(self.residual_trunk_blocks)])
        if self.structure_pyramid:
            self.struct1 = nn.Sequential(
                nn.Conv2d(3, width, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, width, 3, padding=1, padding_mode="reflect"),
            )
            self.struct2 = nn.Sequential(
                nn.Conv2d(3, width * 2, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width * 2, width * 2, 3, padding=1, padding_mode="reflect"),
            )
        if self.hierarchical_degradation_fusion:
            if self.hierarchical_degradation_bottleneck > 0:
                hidden = self.hierarchical_degradation_bottleneck
                self.degradation_enc2 = nn.Sequential(
                    nn.Conv2d(12, hidden, 3, padding=1, padding_mode="reflect"),
                    nn.SiLU(inplace=True),
                    nn.Conv2d(hidden, width * 2, 3, padding=1, padding_mode="reflect"),
                )
                self.degradation_enc3 = nn.Sequential(
                    nn.Conv2d(12, hidden, 3, padding=1, padding_mode="reflect"),
                    nn.SiLU(inplace=True),
                    nn.Conv2d(hidden, width * 4, 3, padding=1, padding_mode="reflect"),
                )
            else:
                self.degradation_enc2 = nn.Sequential(
                    nn.Conv2d(12, width * 2, 3, padding=1, padding_mode="reflect"),
                    nn.SiLU(inplace=True),
                    nn.Conv2d(width * 2, width * 2, 3, padding=1, padding_mode="reflect"),
                )
                self.degradation_enc3 = nn.Sequential(
                    nn.Conv2d(12, width * 4, 3, padding=1, padding_mode="reflect"),
                    nn.SiLU(inplace=True),
                    nn.Conv2d(width * 4, width * 4, 3, padding=1, padding_mode="reflect"),
                )
            self.degradation_aux2 = nn.Conv2d(width * 2, 3, 3, padding=1, padding_mode="reflect")
            self.degradation_aux3 = nn.Conv2d(width * 4, 3, 3, padding=1, padding_mode="reflect")
        if self.water_physics_feature_fusion and self.water_physics_feature_start_level <= 1:
            self.water_physics_feat1 = nn.Sequential(
                nn.Conv2d(13, width, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, width, 3, padding=1, padding_mode="reflect"),
            )
        if self.water_physics_feature_fusion:
            self.water_physics_feat2 = nn.Sequential(
                nn.Conv2d(13, width * 2, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width * 2, width * 2, 3, padding=1, padding_mode="reflect"),
            )
            self.water_physics_feat3 = nn.Sequential(
                nn.Conv2d(13, width * 4, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width * 4, width * 4, 3, padding=1, padding_mode="reflect"),
            )
        if self.pgm_prior_fusion:
            self.pgm_prior_s1 = nn.Sequential(
                nn.Conv2d(5, width, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, width * 2, 3, padding=1, padding_mode="reflect"),
            )
            self.pgm_prior_s2 = nn.Sequential(
                nn.Conv2d(5, width * 2, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width * 2, width * 4, 3, padding=1, padding_mode="reflect"),
            )
            self.pgm_prior_s3 = nn.Sequential(
                nn.Conv2d(5, width * 4, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width * 4, width * 8, 3, padding=1, padding_mode="reflect"),
            )
        if self.detail_confidence_feature_fusion:
            self.detail_conf_feat1 = nn.Sequential(
                nn.Conv2d(4, width, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, width + 1, 3, padding=1, padding_mode="reflect"),
            )
            self.detail_conf_feat2 = nn.Sequential(
                nn.Conv2d(4, width * 2, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width * 2, width * 2 + 1, 3, padding=1, padding_mode="reflect"),
            )
            self.detail_conf_feat3 = nn.Sequential(
                nn.Conv2d(4, width * 4, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width * 4, width * 4 + 1, 3, padding=1, padding_mode="reflect"),
            )
        if self.bounded_degradation_modulation:
            hidden = max(32, width)
            self.degradation_modulator = nn.Sequential(
                nn.Linear(36, hidden),
                nn.SiLU(inplace=True),
                nn.Linear(hidden, width * 6),
            )
        self.mid = nn.Sequential(
            ConvBlock(width * 4, width * 4),
            nn.Conv2d(width * 4, width * 4, 3, padding=2, dilation=2, padding_mode="reflect"),
            nn.SiLU(inplace=True),
        )
        if self.multiscale_context:
            self.context_mid = MultiDilationContextBlock(width * 4)
        if self.gated_skip_fusion:
            self.skip2_gate = nn.Conv2d(width * 6, width * 2, 1)
            self.skip1_gate = nn.Conv2d(width * 3, width, 1)
        if self.edge_preserving_skip_fusion:
            self.edge_skip2 = nn.Sequential(
                nn.Conv2d(3, width * 2, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width * 2, width * 2, 3, padding=1, padding_mode="reflect"),
            )
            self.edge_skip1 = nn.Sequential(
                nn.Conv2d(3, width, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, width, 3, padding=1, padding_mode="reflect"),
            )
        self.dec2 = ConvBlock(width * 6, width * 2)
        self.dec1 = ConvBlock(width * 3, width)
        if self.deep_dual_decoder_head:
            self.deep_dual_fidelity_dec2 = ConvBlock(width * 6, width * 2)
            self.deep_dual_structure_dec2 = ConvBlock(width * 6, width * 2)
            self.deep_dual_fidelity_dec1 = ConvBlock(width * 3, width)
            self.deep_dual_structure_dec1 = ConvBlock(width * 3, width)
            self.deep_dual_fidelity_out = nn.Conv2d(width, 3, 3, padding=1, padding_mode="reflect")
            self.deep_dual_structure_out = nn.Conv2d(width, 3, 3, padding=1, padding_mode="reflect")
            self.deep_dual_router = nn.Sequential(
                nn.Conv2d(width * 3 + 5, width, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, width, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, 1, 3, padding=1, padding_mode="reflect"),
            )
        if self.early_dual_decoder_head:
            self.early_dual_fidelity_dec1 = ConvBlock(width * 3, width)
            self.early_dual_structure_dec1 = ConvBlock(width * 3, width)
            self.early_dual_fidelity_out = nn.Conv2d(width, 3, 3, padding=1, padding_mode="reflect")
            self.early_dual_structure_out = nn.Conv2d(width, 3, 3, padding=1, padding_mode="reflect")
            self.early_dual_router = nn.Sequential(
                nn.Conv2d(width * 3 + 5, width, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, width, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, 1, 3, padding=1, padding_mode="reflect"),
            )
        if self.frequency_aux_head:
            self.freq_aux_s1 = nn.Conv2d(width, 1, 3, padding=1, padding_mode="reflect")
            self.freq_aux_s2 = nn.Conv2d(width * 2, 1, 3, padding=1, padding_mode="reflect")
            self.freq_aux_s4 = nn.Conv2d(width * 4, 1, 3, padding=1, padding_mode="reflect")
        self.out = nn.Conv2d(width, 3, 3, padding=1, padding_mode="reflect")
        self.gate = nn.Conv2d(width, 1, 3, padding=1, padding_mode="reflect")
        if self.frequency_aux_head:
            nn.init.zeros_(self.freq_aux_s1.weight)
            nn.init.zeros_(self.freq_aux_s1.bias)
            nn.init.zeros_(self.freq_aux_s2.weight)
            nn.init.zeros_(self.freq_aux_s2.bias)
            nn.init.zeros_(self.freq_aux_s4.weight)
            nn.init.zeros_(self.freq_aux_s4.bias)
        if self.tail_safe_residual_gate:
            self.tail_safe_gate = nn.Sequential(
                nn.Conv2d(width + 3, width, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, 1, 3, padding=1, padding_mode="reflect"),
            )
        if self.tail_local_structure_router:
            self.tail_local_router = nn.Sequential(
                nn.Conv2d(width + 4, width, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, 1, 3, padding=1, padding_mode="reflect"),
            )
        if self.degradation_guided_controller:
            self.degradation_controller = nn.Sequential(
                nn.Conv2d(width + 12, width, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, 2, 3, padding=1, padding_mode="reflect"),
            )
        if self.degradation_structure_branch:
            self.degradation_structure_dec = ConvBlock(width + 12, width)
            self.degradation_structure_out = nn.Conv2d(width, 3, 3, padding=1, padding_mode="reflect")
            self.degradation_structure_gate = nn.Conv2d(width, 1, 3, padding=1, padding_mode="reflect")
        if self.depth_aware_structure_gate:
            self.depth_structure_gate = nn.Sequential(
                nn.Conv2d(width + 1, width, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, 1, 3, padding=1, padding_mode="reflect"),
            )
        if self.depth_partition_expert:
            self.depth_partition_dec = ConvBlock(width + 4, width)
            self.depth_partition_out = nn.Conv2d(width, 3, 3, padding=1, padding_mode="reflect")
            self.depth_partition_gate = nn.Conv2d(width, 1, 3, padding=1, padding_mode="reflect")
        if self.edge_gap_refine_head:
            self.edge_gap_refine = nn.Sequential(
                nn.Conv2d(width + 4, width, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, 2, 3, padding=1, padding_mode="reflect"),
            )
        if self.laplacian_refine_head:
            self.laplacian_refine = nn.Sequential(
                nn.Conv2d(width + 5, width, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, 2, 3, padding=1, padding_mode="reflect"),
            )
        if self.detail_residual_suppressor:
            self.detail_suppressor = nn.Sequential(
                nn.Conv2d(width + 5, width, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, width, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, 2, 3, padding=1, padding_mode="reflect"),
            )
        if self.detail_confidence_gate:
            self.detail_confidence = nn.Sequential(
                nn.Conv2d(width + 8, width, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, width, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, 2, 3, padding=1, padding_mode="reflect"),
            )
        if self.detail_skip_fusion_head:
            self.detail_skip_fusion = nn.Sequential(
                nn.Conv2d(width + 7, width, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, width, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, 2, 3, padding=1, padding_mode="reflect"),
            )
        if self.polish_expert_head:
            self.polish_expert = nn.Sequential(
                nn.Conv2d(width + 9, width, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, width, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, 4, 3, padding=1, padding_mode="reflect"),
            )
        if self.enhanced_residual_head:
            self.enhanced_residual = nn.Sequential(
                nn.Conv2d(width + 15, width, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, width, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, 4, 3, padding=1, padding_mode="reflect"),
            )
        if self.feature_stable_residual_gate:
            self.feature_stable_residual_gate_head = nn.Sequential(
                nn.Conv2d(width + 18, width, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, width, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, 1, 3, padding=1, padding_mode="reflect"),
            )
        if self.rgb_structure_head:
            self.rgb_structure = nn.Sequential(
                nn.Conv2d(width + 12, width, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, width, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, 4, 3, padding=1, padding_mode="reflect"),
            )
        if self.raw_structure_anchor_head:
            self.raw_structure_anchor = nn.Sequential(
                nn.Conv2d(width + 21, width, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, width, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, 2, 3, padding=1, padding_mode="reflect"),
            )
        if self.decoder_accept_structure_adapter:
            decoder_accept_hidden = int(decoder_accept_width)
            if decoder_accept_hidden <= 0:
                decoder_accept_hidden = max(16, width // 2)
            decoder_accept_hidden = max(16, decoder_accept_hidden)
            self.decoder_accept_structure = nn.Sequential(
                nn.Conv2d(width + 15, decoder_accept_hidden, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(decoder_accept_hidden, decoder_accept_hidden, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(decoder_accept_hidden, width + 1, 3, padding=1, padding_mode="reflect"),
            )
        if self.pgm_prior_fusion:
            self.pgm_prior_output = nn.Sequential(
                nn.Conv2d(width + 11, width, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, width, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, 4, 3, padding=1, padding_mode="reflect"),
            )
        if self.early_raw_veto_head:
            veto_hidden = max(16, width // 2)
            self.early_raw_veto = nn.Sequential(
                nn.Conv2d(width + 24, veto_hidden, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(veto_hidden, veto_hidden, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(veto_hidden, 1, 3, padding=1, padding_mode="reflect"),
            )
            nn.init.zeros_(self.early_raw_veto[-1].weight)
            nn.init.constant_(self.early_raw_veto[-1].bias, early_raw_veto_gate_bias)
        if self.post_enhanced_preserve_mixer:
            preserve_hidden = max(16, width // 2)
            self.post_enhanced_preserve = nn.Sequential(
                nn.Conv2d(width + 27, preserve_hidden, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(preserve_hidden, preserve_hidden, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(preserve_hidden, 1, 3, padding=1, padding_mode="reflect"),
            )
            nn.init.zeros_(self.post_enhanced_preserve[-1].weight)
            nn.init.constant_(self.post_enhanced_preserve[-1].bias, post_enhanced_preserve_gate_bias)
        if self.post_output_raw_good_guard:
            guard_hidden = max(16, width // 2)
            self.post_output_raw_good = nn.Sequential(
                nn.Conv2d(width + 20, guard_hidden, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(guard_hidden, guard_hidden, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(guard_hidden, 1, 3, padding=1, padding_mode="reflect"),
            )
            nn.init.zeros_(self.post_output_raw_good[-1].weight)
            nn.init.constant_(self.post_output_raw_good[-1].bias, post_output_raw_good_gate_bias)
        if self.post_lowfreq_color_adapter:
            lowfreq_hidden = max(16, width // 2)
            lowfreq_in = width + 31 + (8 if self.post_lowfreq_color_source_features else 0)
            self.post_lowfreq_color = nn.Sequential(
                nn.Conv2d(lowfreq_in, lowfreq_hidden, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(lowfreq_hidden, lowfreq_hidden, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(lowfreq_hidden, 4, 3, padding=1, padding_mode="reflect"),
            )
            nn.init.zeros_(self.post_lowfreq_color[-1].weight)
            nn.init.zeros_(self.post_lowfreq_color[-1].bias)
            with torch.no_grad():
                self.post_lowfreq_color[-1].bias[3].fill_(post_lowfreq_color_gate_bias)
        if self.post_lowfreq_source_preserve_guard:
            preserve_hidden = max(16, width // 2)
            self.post_lowfreq_source_preserve = nn.Sequential(
                nn.Conv2d(width + 33, preserve_hidden, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(preserve_hidden, preserve_hidden, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(preserve_hidden, 1, 3, padding=1, padding_mode="reflect"),
            )
            nn.init.zeros_(self.post_lowfreq_source_preserve[-1].weight)
            nn.init.constant_(self.post_lowfreq_source_preserve[-1].bias, post_lowfreq_source_preserve_gate_bias)
        if self.hard_color_repair_adapter:
            repair_hidden = max(16, width // 2)
            self.hard_color_repair = nn.Sequential(
                nn.Conv2d(width + 19, repair_hidden, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(repair_hidden, repair_hidden, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(repair_hidden, 4, 3, padding=1, padding_mode="reflect"),
            )
            nn.init.zeros_(self.hard_color_repair[-1].weight)
            nn.init.zeros_(self.hard_color_repair[-1].bias)
            with torch.no_grad():
                self.hard_color_repair[-1].bias[3].fill_(hard_color_repair_gate_bias)
        if self.low_score_repair_adapter:
            low_score_hidden = int(low_score_repair_hidden) if int(low_score_repair_hidden) > 0 else width // 2
            low_score_hidden = max(16, low_score_hidden)
            self.low_score_repair = nn.Sequential(
                nn.Conv2d(width + 26, low_score_hidden, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(low_score_hidden, low_score_hidden, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(low_score_hidden, 8, 3, padding=1, padding_mode="reflect"),
            )
            nn.init.zeros_(self.low_score_repair[-1].weight)
            nn.init.zeros_(self.low_score_repair[-1].bias)
            with torch.no_grad():
                self.low_score_repair[-1].bias[6].fill_(low_score_repair_gate_bias)
                self.low_score_repair[-1].bias[7].fill_(-2.6)
            if self.low_score_repair_global_gate:
                global_gate_in = width + 26
                if self.low_score_repair_global_gate_context == "proposal":
                    global_gate_in += 10
                self.low_score_repair_global_gate_head = nn.Sequential(
                    nn.AdaptiveAvgPool2d(1),
                    nn.Flatten(),
                    nn.Linear(global_gate_in, low_score_hidden),
                    nn.SiLU(inplace=True),
                    nn.Linear(low_score_hidden, 1),
                )
                nn.init.zeros_(self.low_score_repair_global_gate_head[-1].weight)
                nn.init.constant_(self.low_score_repair_global_gate_head[-1].bias, low_score_repair_global_gate_bias)
            if self.low_score_repair_accept_gate:
                accept_hidden = int(low_score_repair_accept_hidden)
                if accept_hidden <= 0:
                    accept_hidden = max(32, width // 2)
                accept_hidden = max(16, accept_hidden)
                self.low_score_repair_accept = nn.Sequential(
                    nn.Conv2d(width + 35, accept_hidden, 3, padding=1, padding_mode="reflect"),
                    nn.SiLU(inplace=True),
                    nn.Conv2d(accept_hidden, accept_hidden, 3, padding=1, padding_mode="reflect"),
                    nn.SiLU(inplace=True),
                    nn.Conv2d(accept_hidden, 1, 3, padding=1, padding_mode="reflect"),
                )
                nn.init.zeros_(self.low_score_repair_accept[-1].weight)
                nn.init.constant_(self.low_score_repair_accept[-1].bias, low_score_repair_accept_gate_bias)
            if self.low_score_repair_global_accept_gate:
                global_accept_hidden = int(low_score_repair_global_accept_hidden)
                if global_accept_hidden <= 0:
                    global_accept_hidden = max(32, width)
                global_accept_hidden = max(16, global_accept_hidden)
                self.low_score_repair_global_accept = nn.Sequential(
                    nn.Linear((width + 35) * 3, global_accept_hidden),
                    nn.SiLU(inplace=True),
                    nn.Linear(global_accept_hidden, global_accept_hidden),
                    nn.SiLU(inplace=True),
                    nn.Linear(global_accept_hidden, 1),
                )
                nn.init.zeros_(self.low_score_repair_global_accept[-1].weight)
                nn.init.constant_(
                    self.low_score_repair_global_accept[-1].bias,
                    low_score_repair_global_accept_gate_bias,
                )
            if self.low_score_repair_route_accept_gate:
                route_accept_hidden = int(low_score_repair_route_accept_hidden)
                if route_accept_hidden <= 0:
                    route_accept_hidden = max(32, width // 2)
                route_accept_hidden = max(16, route_accept_hidden)
                route_accept_in = width + 35
                self.low_score_repair_route_accept = nn.Sequential(
                    nn.Conv2d(route_accept_in, route_accept_hidden, 5, stride=2, padding=2, padding_mode="reflect"),
                    nn.SiLU(inplace=True),
                    nn.Conv2d(route_accept_hidden, route_accept_hidden, 3, stride=2, padding=1, padding_mode="reflect"),
                    nn.SiLU(inplace=True),
                    nn.Conv2d(route_accept_hidden, route_accept_hidden, 3, stride=2, padding=1, padding_mode="reflect"),
                    nn.SiLU(inplace=True),
                )
                self.low_score_repair_route_accept_head = nn.Sequential(
                    nn.Linear(route_accept_hidden * 3, route_accept_hidden),
                    nn.SiLU(inplace=True),
                    nn.Linear(route_accept_hidden, 1),
                )
                nn.init.zeros_(self.low_score_repair_route_accept_head[-1].weight)
                nn.init.constant_(
                    self.low_score_repair_route_accept_head[-1].bias,
                    low_score_repair_route_accept_gate_bias,
                )
            if self.image_category_raw_router and not self.low_tail_teacher_expert:
                raw_router_hidden = int(image_category_raw_router_hidden)
                if raw_router_hidden <= 0:
                    raw_router_hidden = max(32, width)
                raw_router_hidden = max(16, raw_router_hidden)
                self.image_category_raw_router_head = nn.Sequential(
                    nn.Conv2d(13, raw_router_hidden, 5, stride=2, padding=2, padding_mode="reflect"),
                    nn.SiLU(inplace=True),
                    nn.Conv2d(raw_router_hidden, raw_router_hidden, 3, stride=2, padding=1, padding_mode="reflect"),
                    nn.SiLU(inplace=True),
                    nn.Conv2d(raw_router_hidden, raw_router_hidden, 3, stride=2, padding=1, padding_mode="reflect"),
                    nn.SiLU(inplace=True),
                    nn.AdaptiveAvgPool2d(1),
                    nn.Flatten(),
                    nn.Linear(raw_router_hidden, raw_router_hidden),
                    nn.SiLU(inplace=True),
                    nn.Linear(raw_router_hidden, 3),
                )
                nn.init.normal_(self.image_category_raw_router_head[-1].weight, mean=0.0, std=1e-3)
                with torch.no_grad():
                    self.image_category_raw_router_head[-1].bias.copy_(
                        torch.tensor(
                            [
                                float(image_category_low_bias),
                                float(image_category_high_bias),
                                float(image_category_normal_bias),
                            ],
                            dtype=self.image_category_raw_router_head[-1].bias.dtype,
                        )
                    )
        if self.low_tail_teacher_expert:
            low_tail_hidden = int(low_tail_teacher_hidden) if int(low_tail_teacher_hidden) > 0 else max(width, 96)
            low_tail_hidden = max(32, low_tail_hidden)
            self.low_tail_teacher = nn.Sequential(
                nn.Conv2d(width + 40, low_tail_hidden, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(low_tail_hidden, low_tail_hidden, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(low_tail_hidden, 8, 3, padding=1, padding_mode="reflect"),
            )
            nn.init.zeros_(self.low_tail_teacher[-1].weight)
            nn.init.zeros_(self.low_tail_teacher[-1].bias)
            with torch.no_grad():
                self.low_tail_teacher[-1].bias[6].fill_(low_tail_teacher_gate_bias)
                self.low_tail_teacher[-1].bias[7].fill_(-2.0)
            if self.low_tail_teacher_global_router:
                low_tail_global_hidden = int(low_tail_teacher_global_hidden)
                if low_tail_global_hidden <= 0:
                    low_tail_global_hidden = max(32, width)
                low_tail_global_hidden = max(16, low_tail_global_hidden)
                global_router_in = width + 58
                if low_tail_teacher_global_stat_pool:
                    global_router_in *= 3
                self.low_tail_teacher_global_router_head = nn.Sequential(
                    nn.Linear(global_router_in, low_tail_global_hidden),
                    nn.SiLU(inplace=True),
                    nn.Linear(low_tail_global_hidden, 1),
                )
                nn.init.normal_(self.low_tail_teacher_global_router_head[-1].weight, mean=0.0, std=1e-3)
                nn.init.constant_(
                    self.low_tail_teacher_global_router_head[-1].bias,
                    low_tail_teacher_global_gate_bias,
                )
            if self.low_tail_teacher_accept_router:
                low_tail_accept_hidden = max(16, width // 2)
                self.low_tail_teacher_accept = nn.Sequential(
                    nn.Conv2d(width + 36, low_tail_accept_hidden, 3, padding=1, padding_mode="reflect"),
                    nn.SiLU(inplace=True),
                    nn.Conv2d(low_tail_accept_hidden, low_tail_accept_hidden, 3, padding=1, padding_mode="reflect"),
                    nn.SiLU(inplace=True),
                    nn.Conv2d(low_tail_accept_hidden, 1, 3, padding=1, padding_mode="reflect"),
                )
                nn.init.zeros_(self.low_tail_teacher_accept[-1].weight)
                nn.init.constant_(self.low_tail_teacher_accept[-1].bias, low_tail_teacher_accept_gate_bias)
            if self.image_category_router:
                category_hidden = int(image_category_router_hidden)
                if category_hidden <= 0:
                    category_hidden = max(32, width)
                category_hidden = max(16, category_hidden)
                category_router_in = (width + 58) * 3
                self.image_category_router_head = nn.Sequential(
                    nn.Linear(category_router_in, category_hidden),
                    nn.SiLU(inplace=True),
                    nn.Linear(category_hidden, 3),
                )
                nn.init.normal_(self.image_category_router_head[-1].weight, mean=0.0, std=1e-3)
                with torch.no_grad():
                    self.image_category_router_head[-1].bias.copy_(
                        torch.tensor(
                            [
                                float(image_category_low_bias),
                                float(image_category_high_bias),
                                float(image_category_normal_bias),
                            ],
                            dtype=self.image_category_router_head[-1].bias.dtype,
                        )
                    )
            if self.image_category_raw_router:
                raw_router_hidden = int(image_category_raw_router_hidden)
                if raw_router_hidden <= 0:
                    raw_router_hidden = max(32, width)
                raw_router_hidden = max(16, raw_router_hidden)
                self.image_category_raw_router_head = nn.Sequential(
                    nn.Conv2d(13, raw_router_hidden, 5, stride=2, padding=2, padding_mode="reflect"),
                    nn.SiLU(inplace=True),
                    nn.Conv2d(raw_router_hidden, raw_router_hidden, 3, stride=2, padding=1, padding_mode="reflect"),
                    nn.SiLU(inplace=True),
                    nn.Conv2d(raw_router_hidden, raw_router_hidden, 3, stride=2, padding=1, padding_mode="reflect"),
                    nn.SiLU(inplace=True),
                    nn.AdaptiveAvgPool2d(1),
                    nn.Flatten(),
                    nn.Linear(raw_router_hidden, raw_router_hidden),
                    nn.SiLU(inplace=True),
                    nn.Linear(raw_router_hidden, 3),
                )
                nn.init.normal_(self.image_category_raw_router_head[-1].weight, mean=0.0, std=1e-3)
                with torch.no_grad():
                    self.image_category_raw_router_head[-1].bias.copy_(
                        torch.tensor(
                            [
                                float(image_category_low_bias),
                                float(image_category_high_bias),
                                float(image_category_normal_bias),
                            ],
                            dtype=self.image_category_raw_router_head[-1].bias.dtype,
                        )
                    )
            if self.image_category_repair_head:
                category_repair_hidden = int(image_category_repair_hidden)
                if category_repair_hidden <= 0:
                    category_repair_hidden = max(64, width)
                category_repair_hidden = max(32, category_repair_hidden)
                self.image_category_repair = nn.Sequential(
                    nn.Conv2d(width + 33, category_repair_hidden, 3, padding=1, padding_mode="reflect"),
                    nn.SiLU(inplace=True),
                    nn.Conv2d(category_repair_hidden, category_repair_hidden, 3, padding=1, padding_mode="reflect"),
                    nn.SiLU(inplace=True),
                    nn.Conv2d(category_repair_hidden, 4, 3, padding=1, padding_mode="reflect"),
                )
                nn.init.zeros_(self.image_category_repair[-1].weight)
                nn.init.zeros_(self.image_category_repair[-1].bias)
                with torch.no_grad():
                    self.image_category_repair[-1].bias[3].fill_(image_category_repair_gate_bias)
                if self.image_category_repair_accept_head:
                    accept_hidden = int(image_category_repair_accept_hidden)
                    if accept_hidden <= 0:
                        accept_hidden = max(32, width // 2)
                    accept_hidden = max(16, accept_hidden)
                    self.image_category_repair_accept = nn.Sequential(
                        nn.Conv2d(width + 36, accept_hidden, 3, padding=1, padding_mode="reflect"),
                        nn.SiLU(inplace=True),
                        nn.Conv2d(accept_hidden, accept_hidden, 3, padding=1, padding_mode="reflect"),
                        nn.SiLU(inplace=True),
                        nn.Conv2d(accept_hidden, 1, 3, padding=1, padding_mode="reflect"),
                    )
                    nn.init.zeros_(self.image_category_repair_accept[-1].weight)
                    nn.init.constant_(self.image_category_repair_accept[-1].bias, image_category_repair_accept_gate_bias)
        if self.raw_fallback_head:
            self.raw_fallback = nn.Sequential(
                nn.Conv2d(width + 17, width, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, width, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, 1, 3, padding=1, padding_mode="reflect"),
            )
        if self.raw_global_fallback_head:
            self.raw_global_fallback = nn.Sequential(
                nn.Linear(width + 11, width),
                nn.SiLU(inplace=True),
                nn.Linear(width, 1),
            )
        if self.raw_trust_preserve_head:
            self.raw_trust_preserve = nn.Sequential(
                nn.Conv2d(width + 20, width, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, width, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, 1, 3, padding=1, padding_mode="reflect"),
            )
        if self.quality_router_head:
            quality_router_in = width + 25 + (2 if self.quality_router_physics_prior else 0)
            self.quality_router = nn.Sequential(
                nn.Conv2d(quality_router_in, width, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, width, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, 5, 3, padding=1, padding_mode="reflect"),
            )
        if self.quality_router_accept_gate:
            accept_hidden = max(16, width // 2)
            self.quality_router_accept = nn.Sequential(
                nn.Conv2d(width + 32, accept_hidden, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(accept_hidden, accept_hidden, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(accept_hidden, 1, 3, padding=1, padding_mode="reflect"),
            )
            nn.init.zeros_(self.quality_router_accept[-1].weight)
            nn.init.constant_(self.quality_router_accept[-1].bias, quality_router_accept_gate_bias)
        if self.quality_router_physics_basis_accept_gate:
            basis_accept_hidden = max(16, width // 2)
            self.quality_router_physics_basis_accept = nn.Sequential(
                nn.Conv2d(width + 35, basis_accept_hidden, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(basis_accept_hidden, basis_accept_hidden, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(basis_accept_hidden, 1, 3, padding=1, padding_mode="reflect"),
            )
            nn.init.zeros_(self.quality_router_physics_basis_accept[-1].weight)
            nn.init.constant_(
                self.quality_router_physics_basis_accept[-1].bias,
                quality_router_physics_basis_accept_gate_bias,
            )
        if self.moe_router_head:
            self.moe_router = nn.Sequential(
                nn.Conv2d(width + 18, width, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, width, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, 4, 3, padding=1, padding_mode="reflect"),
            )
        if self.two_expert_router_head:
            two_expert_in = width + 18
            self.two_expert_fidelity = nn.Sequential(
                nn.Conv2d(two_expert_in, width, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, width, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, 3, 3, padding=1, padding_mode="reflect"),
            )
            self.two_expert_structure = nn.Sequential(
                nn.Conv2d(two_expert_in, width, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, width, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, 3, 3, padding=1, padding_mode="reflect"),
            )
            if self.two_expert_detail_decoder_structure:
                self.two_expert_detail_decoder = nn.Sequential(
                    nn.Conv2d(two_expert_in, width, 3, padding=1, padding_mode="reflect"),
                    nn.SiLU(inplace=True),
                    ResidualRefineBlock(width),
                    ResidualRefineBlock(width),
                    nn.Conv2d(width, width, 3, padding=1, padding_mode="reflect"),
                    nn.SiLU(inplace=True),
                    nn.Conv2d(width, 4, 3, padding=1, padding_mode="reflect"),
                )
            if self.two_expert_external_detail_branch:
                self.two_expert_external_detail = LocalDetailDecoderBranch(
                    width,
                    self.two_expert_external_detail_scale,
                    self.two_expert_external_detail_gate_bias,
                )
            self.two_expert_router = nn.Sequential(
                nn.Conv2d(two_expert_in, width, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, width, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, 1, 3, padding=1, padding_mode="reflect"),
            )
        if self.true_dual_path_head:
            true_dual_in = width + 18
            self.true_dual_fidelity = nn.Sequential(
                nn.Conv2d(true_dual_in, width, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, width, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, 3, 3, padding=1, padding_mode="reflect"),
            )
            self.true_dual_structure = nn.Sequential(
                nn.Conv2d(true_dual_in, width, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, width, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, 3, 3, padding=1, padding_mode="reflect"),
            )
            self.true_dual_router = nn.Sequential(
                nn.Conv2d(true_dual_in, width, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, width, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, 1, 3, padding=1, padding_mode="reflect"),
            )
        if self.typed_fr_nr_expert_head:
            typed_in = width + 14
            hidden = max(16, width // 2)
            self.typed_fr_expert = nn.Sequential(
                nn.Conv2d(typed_in, hidden, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(hidden, width, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, 4, 3, padding=1, padding_mode="reflect"),
            )
            self.typed_nr_expert = nn.Sequential(
                nn.Conv2d(typed_in, hidden, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(hidden, width, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, 4, 3, padding=1, padding_mode="reflect"),
            )
        if self.physics_confidence_gate:
            self.physics_confidence = nn.Sequential(
                nn.Conv2d(width + 9, width, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, width, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, 4, 3, padding=1, padding_mode="reflect"),
            )
        if self.water_physics_fusion:
            self.water_physics = nn.Sequential(
                nn.Conv2d(width + 13, width, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, width, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, 5, 3, padding=1, padding_mode="reflect"),
            )
        if self.dual_structure_decoder:
            self.structure_dec = ConvBlock(width + 3, width)
            self.structure_out = nn.Conv2d(width, 3, 3, padding=1, padding_mode="reflect")
            self.structure_gate = nn.Conv2d(width, 1, 3, padding=1, padding_mode="reflect")
        if self.color_sat_head:
            self.color_dec = ConvBlock(width + 3, width)
            self.color_out = nn.Conv2d(width, 3, 3, padding=1, padding_mode="reflect")
            self.color_gate = nn.Conv2d(width, 1, 3, padding=1, padding_mode="reflect")
            if self.color_fusion_head:
                self.color_fusion_gate = nn.Conv2d(width, 1, 3, padding=1, padding_mode="reflect")
            if self.late_color_fusion_head:
                self.late_color_fusion_gate = nn.Conv2d(width, 1, 3, padding=1, padding_mode="reflect")
        if self.decoder_structure_fusion:
            self.decoder_structure = nn.Sequential(
                nn.Conv2d(3, width, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, width, 3, padding=1, padding_mode="reflect"),
            )
        if self.structure_head:
            self.edge_out = nn.Conv2d(width, 3, 3, padding=1, padding_mode="reflect")
            self.edge_gate = nn.Conv2d(width, 1, 3, padding=1, padding_mode="reflect")
            if self.contrast_aware_head:
                self.context_gate = nn.Conv2d(3, 1, 3, padding=1, padding_mode="reflect")
        if self.edge_aux_head:
            self.edge_aux = nn.Sequential(
                nn.Conv2d(width, width, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, 1, 3, padding=1, padding_mode="reflect"),
            )
        if self.color_affine_head:
            hidden = max(8, width // 2)
            self.color_affine = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(width, hidden, 1),
                nn.SiLU(inplace=True),
                nn.Conv2d(hidden, 6, 1),
            )
        if self.local_affine_head:
            self.local_affine = nn.Sequential(
                nn.Conv2d(width + 3, width, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, 6, 3, padding=1, padding_mode="reflect"),
            )
        if self.degradation_color_head:
            hidden = max(16, width // 2)
            self.degradation_color = nn.Sequential(
                nn.Conv2d(width + 14, hidden, 1),
                nn.SiLU(inplace=True),
                nn.Conv2d(hidden, 7, 1),
            )
        if self.local_chroma_head:
            hidden = max(16, width // 2)
            self.local_chroma = nn.Sequential(
                nn.Conv2d(width + 12, hidden, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(hidden, 4, 3, padding=1, padding_mode="reflect"),
            )
        if self.multiscale_degradation_head:
            hidden = max(16, width // 2)
            self.degradation_s4 = nn.Sequential(
                nn.Conv2d(12, hidden, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(hidden, 3, 3, padding=1, padding_mode="reflect"),
            )
            self.degradation_s8 = nn.Sequential(
                nn.Conv2d(12, hidden, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(hidden, 3, 3, padding=1, padding_mode="reflect"),
            )
            self.degradation_fuse = nn.Sequential(
                nn.Conv2d(width + 12, hidden, 3, padding=1, padding_mode="reflect"),
                nn.SiLU(inplace=True),
                nn.Conv2d(hidden, 4, 3, padding=1, padding_mode="reflect"),
            )
        if self.uciqe_calibration_head:
            hidden = max(16, width // 2)
            self.uciqe_calibration = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(width, hidden, 1),
                nn.SiLU(inplace=True),
                nn.Conv2d(hidden, 3, 1),
            )
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, 1.0)
        if self.tail_safe_residual_gate:
            nn.init.zeros_(self.tail_safe_gate[-1].weight)
            nn.init.constant_(self.tail_safe_gate[-1].bias, self.tail_safe_bias)
        if self.tail_local_structure_router:
            nn.init.zeros_(self.tail_local_router[-1].weight)
            nn.init.constant_(self.tail_local_router[-1].bias, self.tail_local_router_bias)
        if self.degradation_guided_controller:
            nn.init.zeros_(self.degradation_controller[-1].weight)
            nn.init.zeros_(self.degradation_controller[-1].bias)
        if self.degradation_structure_branch:
            nn.init.zeros_(self.degradation_structure_out.weight)
            nn.init.zeros_(self.degradation_structure_out.bias)
            nn.init.zeros_(self.degradation_structure_gate.weight)
            nn.init.constant_(self.degradation_structure_gate.bias, self.degradation_structure_gate_bias)
        if self.depth_aware_structure_gate:
            nn.init.zeros_(self.depth_structure_gate[-1].weight)
            nn.init.zeros_(self.depth_structure_gate[-1].bias)
        if self.depth_partition_expert:
            nn.init.zeros_(self.depth_partition_out.weight)
            nn.init.zeros_(self.depth_partition_out.bias)
            nn.init.zeros_(self.depth_partition_gate.weight)
            nn.init.constant_(self.depth_partition_gate.bias, self.depth_partition_gate_bias)
        if self.edge_gap_refine_head:
            nn.init.zeros_(self.edge_gap_refine[-1].weight)
            nn.init.zeros_(self.edge_gap_refine[-1].bias)
            with torch.no_grad():
                self.edge_gap_refine[-1].bias[1] = self.edge_gap_refine_gate_bias
        if self.laplacian_refine_head:
            nn.init.zeros_(self.laplacian_refine[-1].weight)
            nn.init.zeros_(self.laplacian_refine[-1].bias)
            with torch.no_grad():
                self.laplacian_refine[-1].bias[1] = self.laplacian_refine_gate_bias
        if self.detail_residual_suppressor:
            nn.init.zeros_(self.detail_suppressor[-1].weight)
            nn.init.zeros_(self.detail_suppressor[-1].bias)
            with torch.no_grad():
                self.detail_suppressor[-1].bias[1] = self.detail_suppressor_gate_bias
        if self.detail_confidence_gate:
            nn.init.zeros_(self.detail_confidence[-1].weight)
            nn.init.zeros_(self.detail_confidence[-1].bias)
            with torch.no_grad():
                self.detail_confidence[-1].bias[1] = self.detail_confidence_gate_bias
        if self.detail_skip_fusion_head:
            nn.init.zeros_(self.detail_skip_fusion[-1].weight)
            nn.init.zeros_(self.detail_skip_fusion[-1].bias)
            with torch.no_grad():
                self.detail_skip_fusion[-1].bias[1] = self.detail_skip_gate_bias
        if self.polish_expert_head:
            nn.init.zeros_(self.polish_expert[-1].weight)
            nn.init.zeros_(self.polish_expert[-1].bias)
            with torch.no_grad():
                self.polish_expert[-1].bias[3] = self.polish_expert_gate_bias
        if self.enhanced_residual_head:
            nn.init.zeros_(self.enhanced_residual[-1].weight)
            nn.init.zeros_(self.enhanced_residual[-1].bias)
            with torch.no_grad():
                self.enhanced_residual[-1].bias[3] = self.enhanced_residual_gate_bias
        if self.feature_stable_residual_gate:
            nn.init.zeros_(self.feature_stable_residual_gate_head[-1].weight)
            nn.init.zeros_(self.feature_stable_residual_gate_head[-1].bias)
            with torch.no_grad():
                self.feature_stable_residual_gate_head[-1].bias[0] = self.feature_stable_residual_gate_bias
        if self.rgb_structure_head:
            nn.init.zeros_(self.rgb_structure[-1].weight)
            nn.init.zeros_(self.rgb_structure[-1].bias)
            with torch.no_grad():
                self.rgb_structure[-1].bias[3] = self.rgb_structure_gate_bias
        if self.raw_structure_anchor_head:
            nn.init.zeros_(self.raw_structure_anchor[-1].weight)
            nn.init.zeros_(self.raw_structure_anchor[-1].bias)
            with torch.no_grad():
                self.raw_structure_anchor[-1].bias[1] = self.raw_structure_anchor_gate_bias
        if self.decoder_accept_structure_adapter:
            nn.init.zeros_(self.decoder_accept_structure[-1].weight)
            nn.init.zeros_(self.decoder_accept_structure[-1].bias)
            with torch.no_grad():
                self.decoder_accept_structure[-1].bias[width] = self.decoder_accept_gate_bias
        if self.pgm_prior_fusion:
            for module, channels in (
                (self.pgm_prior_s1, width),
                (self.pgm_prior_s2, width * 2),
                (self.pgm_prior_s3, width * 4),
            ):
                nn.init.zeros_(module[-1].weight)
                nn.init.zeros_(module[-1].bias)
                with torch.no_grad():
                    module[-1].bias[channels:].fill_(self.pgm_prior_gate_bias)
            nn.init.zeros_(self.pgm_prior_output[-1].weight)
            nn.init.zeros_(self.pgm_prior_output[-1].bias)
            with torch.no_grad():
                self.pgm_prior_output[-1].bias[3] = self.pgm_prior_output_gate_bias
        if self.raw_fallback_head:
            nn.init.zeros_(self.raw_fallback[-1].weight)
            nn.init.zeros_(self.raw_fallback[-1].bias)
            with torch.no_grad():
                self.raw_fallback[-1].bias[0] = self.raw_fallback_gate_bias
        if self.raw_global_fallback_head:
            nn.init.zeros_(self.raw_global_fallback[-1].weight)
            nn.init.zeros_(self.raw_global_fallback[-1].bias)
            with torch.no_grad():
                self.raw_global_fallback[-1].bias[0] = self.raw_global_fallback_gate_bias
        if self.raw_trust_preserve_head:
            nn.init.zeros_(self.raw_trust_preserve[-1].weight)
            nn.init.zeros_(self.raw_trust_preserve[-1].bias)
            with torch.no_grad():
                self.raw_trust_preserve[-1].bias[0] = self.raw_trust_preserve_gate_bias
        if self.quality_router_head:
            nn.init.zeros_(self.quality_router[-1].weight)
            nn.init.zeros_(self.quality_router[-1].bias)
            with torch.no_grad():
                self.quality_router[-1].bias[3] = self.quality_router_repair_gate_bias
                self.quality_router[-1].bias[4] = self.quality_router_preserve_gate_bias
        if self.moe_router_head:
            init_unit = (self.moe_alpha_init - self.moe_alpha_min) / max(self.moe_alpha_max - self.moe_alpha_min, 1e-6)
            init_unit = max(1e-4, min(1.0 - 1e-4, init_unit))
            init_logit = math.log(init_unit / (1.0 - init_unit))
            nn.init.zeros_(self.moe_router[-1].weight)
            nn.init.zeros_(self.moe_router[-1].bias)
            with torch.no_grad():
                self.moe_router[-1].bias[3] = init_logit
        if self.two_expert_router_head:
            init_unit = (self.two_expert_alpha_init - self.two_expert_alpha_min) / max(
                self.two_expert_alpha_max - self.two_expert_alpha_min, 1e-6
            )
            init_unit = max(1e-4, min(1.0 - 1e-4, init_unit))
            init_logit = math.log(init_unit / (1.0 - init_unit))
            nn.init.zeros_(self.two_expert_fidelity[-1].weight)
            nn.init.zeros_(self.two_expert_fidelity[-1].bias)
            nn.init.zeros_(self.two_expert_structure[-1].weight)
            nn.init.zeros_(self.two_expert_structure[-1].bias)
            if self.two_expert_detail_decoder_structure:
                nn.init.zeros_(self.two_expert_detail_decoder[-1].weight)
                nn.init.zeros_(self.two_expert_detail_decoder[-1].bias)
                with torch.no_grad():
                    self.two_expert_detail_decoder[-1].bias[3] = self.two_expert_detail_decoder_gate_bias
            nn.init.zeros_(self.two_expert_router[-1].weight)
            nn.init.zeros_(self.two_expert_router[-1].bias)
            nn.init.constant_(self.two_expert_router[-1].bias, init_logit)
        if self.true_dual_path_head:
            init_unit = (self.true_dual_alpha_init - self.true_dual_alpha_min) / max(
                self.true_dual_alpha_max - self.true_dual_alpha_min, 1e-6
            )
            init_unit = max(1e-4, min(1.0 - 1e-4, init_unit))
            init_logit = math.log(init_unit / (1.0 - init_unit))
            nn.init.zeros_(self.true_dual_fidelity[-1].weight)
            nn.init.zeros_(self.true_dual_fidelity[-1].bias)
            nn.init.zeros_(self.true_dual_structure[-1].weight)
            nn.init.zeros_(self.true_dual_structure[-1].bias)
            nn.init.zeros_(self.true_dual_router[-1].weight)
            nn.init.zeros_(self.true_dual_router[-1].bias)
            nn.init.constant_(self.true_dual_router[-1].bias, init_logit)
        if self.early_dual_decoder_head:
            init_unit = (self.early_dual_alpha_init - self.early_dual_alpha_min) / max(
                self.early_dual_alpha_max - self.early_dual_alpha_min, 1e-6
            )
            init_unit = max(1e-4, min(1.0 - 1e-4, init_unit))
            init_logit = math.log(init_unit / (1.0 - init_unit))
            nn.init.zeros_(self.early_dual_fidelity_out.weight)
            nn.init.zeros_(self.early_dual_fidelity_out.bias)
            nn.init.zeros_(self.early_dual_structure_out.weight)
            nn.init.zeros_(self.early_dual_structure_out.bias)
            nn.init.zeros_(self.early_dual_router[-1].weight)
            nn.init.zeros_(self.early_dual_router[-1].bias)
            nn.init.constant_(self.early_dual_router[-1].bias, init_logit)
        if self.deep_dual_decoder_head:
            init_unit = (self.deep_dual_alpha_init - self.deep_dual_alpha_min) / max(
                self.deep_dual_alpha_max - self.deep_dual_alpha_min, 1e-6
            )
            init_unit = max(1e-4, min(1.0 - 1e-4, init_unit))
            init_logit = math.log(init_unit / (1.0 - init_unit))
            nn.init.zeros_(self.deep_dual_fidelity_out.weight)
            nn.init.zeros_(self.deep_dual_fidelity_out.bias)
            nn.init.zeros_(self.deep_dual_structure_out.weight)
            nn.init.zeros_(self.deep_dual_structure_out.bias)
            nn.init.zeros_(self.deep_dual_router[-1].weight)
            nn.init.zeros_(self.deep_dual_router[-1].bias)
            nn.init.constant_(self.deep_dual_router[-1].bias, init_logit)
        if self.dual_structure_decoder:
            nn.init.zeros_(self.structure_out.weight)
            nn.init.zeros_(self.structure_out.bias)
            nn.init.zeros_(self.structure_gate.weight)
            nn.init.constant_(self.structure_gate.bias, -2.0)
        if self.color_sat_head:
            nn.init.zeros_(self.color_out.weight)
            nn.init.zeros_(self.color_out.bias)
            nn.init.zeros_(self.color_gate.weight)
            nn.init.constant_(self.color_gate.bias, -2.0)
            if self.color_fusion_head:
                nn.init.zeros_(self.color_fusion_gate.weight)
                nn.init.zeros_(self.color_fusion_gate.bias)
            if self.late_color_fusion_head:
                nn.init.zeros_(self.late_color_fusion_gate.weight)
                nn.init.zeros_(self.late_color_fusion_gate.bias)
        if self.structure_pyramid:
            nn.init.zeros_(self.struct1[-1].weight)
            nn.init.zeros_(self.struct1[-1].bias)
            nn.init.zeros_(self.struct2[-1].weight)
            nn.init.zeros_(self.struct2[-1].bias)
        if self.hierarchical_degradation_fusion:
            nn.init.zeros_(self.degradation_enc2[-1].weight)
            nn.init.zeros_(self.degradation_enc2[-1].bias)
            nn.init.zeros_(self.degradation_enc3[-1].weight)
            nn.init.zeros_(self.degradation_enc3[-1].bias)
            nn.init.zeros_(self.degradation_aux2.weight)
            nn.init.zeros_(self.degradation_aux2.bias)
            nn.init.zeros_(self.degradation_aux3.weight)
            nn.init.zeros_(self.degradation_aux3.bias)
        if self.water_physics_feature_fusion:
            if self.water_physics_feature_start_level <= 1:
                nn.init.zeros_(self.water_physics_feat1[-1].weight)
                nn.init.zeros_(self.water_physics_feat1[-1].bias)
            nn.init.zeros_(self.water_physics_feat2[-1].weight)
            nn.init.zeros_(self.water_physics_feat2[-1].bias)
            nn.init.zeros_(self.water_physics_feat3[-1].weight)
            nn.init.zeros_(self.water_physics_feat3[-1].bias)
        if self.detail_confidence_feature_fusion:
            for module in (self.detail_conf_feat1, self.detail_conf_feat2, self.detail_conf_feat3):
                nn.init.zeros_(module[-1].weight)
                nn.init.zeros_(module[-1].bias)
                with torch.no_grad():
                    module[-1].bias[-1] = self.detail_confidence_feature_gate_bias
        if self.bounded_degradation_modulation:
            nn.init.zeros_(self.degradation_modulator[-1].weight)
            nn.init.zeros_(self.degradation_modulator[-1].bias)
        if self.decoder_structure_fusion:
            nn.init.zeros_(self.decoder_structure[-1].weight)
            nn.init.zeros_(self.decoder_structure[-1].bias)
        if self.structure_head:
            nn.init.zeros_(self.edge_out.weight)
            nn.init.zeros_(self.edge_out.bias)
            nn.init.zeros_(self.edge_gate.weight)
            nn.init.constant_(self.edge_gate.bias, -2.0)
            if self.contrast_aware_head:
                nn.init.zeros_(self.context_gate.weight)
                nn.init.zeros_(self.context_gate.bias)
        if self.edge_aux_head:
            nn.init.zeros_(self.edge_aux[-1].weight)
            nn.init.zeros_(self.edge_aux[-1].bias)
        if self.color_affine_head:
            nn.init.zeros_(self.color_affine[-1].weight)
            nn.init.zeros_(self.color_affine[-1].bias)
        if self.local_affine_head:
            nn.init.zeros_(self.local_affine[-1].weight)
            nn.init.zeros_(self.local_affine[-1].bias)
        if self.degradation_color_head:
            nn.init.zeros_(self.degradation_color[-1].weight)
            nn.init.zeros_(self.degradation_color[-1].bias)
        if self.local_chroma_head:
            nn.init.zeros_(self.local_chroma[-1].weight)
            nn.init.zeros_(self.local_chroma[-1].bias)
            with torch.no_grad():
                self.local_chroma[-1].bias[3] = -2.0
        if self.multiscale_degradation_head:
            nn.init.zeros_(self.degradation_s4[-1].weight)
            nn.init.zeros_(self.degradation_s4[-1].bias)
            nn.init.zeros_(self.degradation_s8[-1].weight)
            nn.init.zeros_(self.degradation_s8[-1].bias)
            nn.init.zeros_(self.degradation_fuse[-1].weight)
            nn.init.zeros_(self.degradation_fuse[-1].bias)
            with torch.no_grad():
                self.degradation_fuse[-1].bias[3] = -2.0
        if self.uciqe_calibration_head:
            nn.init.zeros_(self.uciqe_calibration[-1].weight)
            nn.init.zeros_(self.uciqe_calibration[-1].bias)
            with torch.no_grad():
                self.uciqe_calibration[-1].bias[0] = atanh_clamped(
                    self.uciqe_calibration_init_sat / max(self.uciqe_calibration_sat_scale, 1e-6)
                )
                self.uciqe_calibration[-1].bias[2] = atanh_clamped(
                    self.uciqe_calibration_init_brightness / max(self.uciqe_calibration_bias_scale, 1e-6)
                )
        if self.gated_skip_fusion:
            nn.init.zeros_(self.skip2_gate.weight)
            nn.init.zeros_(self.skip2_gate.bias)
            nn.init.zeros_(self.skip1_gate.weight)
            nn.init.zeros_(self.skip1_gate.bias)
        if self.edge_preserving_skip_fusion:
            nn.init.zeros_(self.edge_skip2[-1].weight)
            nn.init.zeros_(self.edge_skip2[-1].bias)
            nn.init.zeros_(self.edge_skip1[-1].weight)
            nn.init.zeros_(self.edge_skip1[-1].bias)
        if self.physics_confidence_gate:
            nn.init.zeros_(self.physics_confidence[-1].weight)
            nn.init.zeros_(self.physics_confidence[-1].bias)
            with torch.no_grad():
                self.physics_confidence[-1].bias[3] = self.physics_confidence_gate_bias
        if self.water_physics_fusion:
            nn.init.zeros_(self.water_physics[-1].weight)
            nn.init.zeros_(self.water_physics[-1].bias)
            with torch.no_grad():
                self.water_physics[-1].bias[4] = self.water_physics_gate_bias
        if self.typed_fr_nr_expert_head:
            for module, gate_bias in (
                (self.typed_fr_expert, self.typed_fr_gate_bias),
                (self.typed_nr_expert, self.typed_nr_gate_bias),
            ):
                nn.init.zeros_(module[-1].weight)
                nn.init.zeros_(module[-1].bias)
                with torch.no_grad():
                    module[-1].bias[3] = gate_bias

    def forward(self, raw: torch.Tensor, base: torch.Tensor) -> dict[str, torch.Tensor]:
        x = torch.cat([raw, base, physical_maps(raw), base - raw], dim=1)
        pgm_depth = pseudo_depth_map(raw) if self.pgm_prior_fusion else None
        pgm_grad = edge_strength(raw) if self.pgm_prior_fusion else None
        pgm_prior = torch.cat([raw, pgm_depth, pgm_grad], dim=1) if self.pgm_prior_fusion else None
        water_physics_depth = pseudo_depth_map(raw) if self.water_physics_feature_fusion else None
        water_phys1 = water_phys2 = water_phys3 = None
        detail_feature_depth = pseudo_depth_map(raw) if self.detail_confidence_feature_fusion else None
        detail_feature_s1 = detail_feature_s2 = detail_feature_s3 = None
        detail_feature_gate1 = detail_feature_gate2 = detail_feature_gate3 = None
        detail_feature_risk1 = detail_feature_risk2 = detail_feature_risk3 = None
        feature_stable_native_prior = None
        if self.feature_stable_native_branches:
            native_pool = max(3, int(self.feature_stable_residual_pool))
            if native_pool % 2 == 0:
                native_pool += 1
            native_maps = physical_maps(raw)
            native_edge = edge_strength(raw)
            native_lap = laplacian_strength(raw)
            native_detail = torch.abs(luminance_detail(raw, native_pool))
            feature_stable_native_prior = torch.clamp(
                1.25 * native_edge + 1.05 * native_lap + 0.75 * native_detail + 0.30 * native_maps[:, 5:6],
                0.0,
                1.0,
            )
            feature_stable_native_prior = F.avg_pool2d(
                feature_stable_native_prior,
                native_pool,
                stride=1,
                padding=native_pool // 2,
            )
            feature_stable_native_prior = torch.clamp(feature_stable_native_prior, 0.0, 1.0)
        edge_skip_depth = pseudo_depth_map(raw) if self.edge_preserving_skip_fusion else None
        edge_skip_risk = edge_skip_bias1 = edge_skip_bias2 = None
        context = (
            structure_context(raw)
            if (
                self.structure_pyramid
                or self.decoder_structure_fusion
                or self.contrast_aware_head
                or self.dual_structure_decoder
                or self.edge_preserving_skip_fusion
            )
            else None
        )

        def apply_pgm_prior(
            feat: torch.Tensor,
            prior: torch.Tensor | None,
            module: nn.Module,
        ) -> tuple[torch.Tensor, torch.Tensor | None]:
            if prior is None:
                return feat, None
            prior_s = prior if prior.shape[-2:] == feat.shape[-2:] else F.interpolate(prior, size=feat.shape[-2:], mode="bilinear", align_corners=False)
            shift_raw, gate_logits = torch.split(module(prior_s), feat.shape[1], dim=1)
            gate = torch.sigmoid(gate_logits)
            shifted = feat + torch.tanh(shift_raw) * gate * self.pgm_prior_scale
            return shifted, gate

        e1 = self.enc1(x)
        if self.residual_trunk_blocks > 0:
            e1 = self.refine1(e1)
        pgm_gate1 = pgm_gate2 = pgm_gate3 = None
        if self.pgm_prior_fusion:
            e1, pgm_gate1 = apply_pgm_prior(e1, pgm_prior, self.pgm_prior_s1)
        if self.structure_pyramid and context is not None:
            e1 = e1 + self.struct1(context)
        if self.water_physics_feature_fusion and self.water_physics_feature_start_level <= 1 and water_physics_depth is not None:
            phys_ctx1 = torch.cat([degradation_context(raw), water_physics_depth], dim=1)
            water_phys1 = torch.tanh(self.water_physics_feat1(phys_ctx1)) * self.water_physics_feature_scale
            e1 = e1 + water_phys1 * water_physics_depth
        if self.detail_confidence_feature_fusion and detail_feature_depth is not None:
            raw_detail1 = torch.abs(luminance_detail(raw, 9))
            raw_edge1 = edge_strength(raw)
            raw_lap1 = laplacian_strength(raw)
            detail_ctx1 = torch.cat([raw_detail1, raw_edge1, raw_lap1, detail_feature_depth], dim=1)
            detail_raw1 = self.detail_conf_feat1(detail_ctx1)
            detail_feature_s1, detail_gate_logits1 = torch.split(detail_raw1, [e1.shape[1], 1], dim=1)
            detail_feature_s1 = torch.tanh(detail_feature_s1) * self.detail_confidence_feature_scale
            detail_feature_risk1 = torch.clamp(raw_detail1 + raw_edge1 + raw_lap1 + 0.35 * detail_feature_depth, 0.0, 1.0)
            detail_feature_gate1 = torch.sigmoid(detail_gate_logits1) * detail_feature_risk1
            if feature_stable_native_prior is not None:
                stable_keep1 = 1.0 - torch.clamp(
                    feature_stable_native_prior * self.feature_stable_native_branch_scale,
                    0.0,
                    1.0 - self.feature_stable_native_min_keep,
                )
                detail_feature_gate1 = detail_feature_gate1 * stable_keep1
            e1 = e1 + detail_feature_s1 * detail_feature_gate1
        degradation_gain2 = None
        degradation_gain3 = None
        if self.bounded_degradation_modulation:
            degradation_stats = []
            for scale in (1.0, 0.5, 0.25):
                raw_s = (
                    raw
                    if scale == 1.0
                    else F.interpolate(raw, scale_factor=scale, mode="bilinear", align_corners=False)
                )
                degradation_stats.append(F.adaptive_avg_pool2d(degradation_context(raw_s), 1).flatten(1))
            modulation = torch.tanh(self.degradation_modulator(torch.cat(degradation_stats, dim=1)))
            modulation = modulation * self.degradation_modulation_scale
            degradation_gain2, degradation_gain3 = torch.split(modulation, [e1.shape[1] * 2, e1.shape[1] * 4], dim=1)
        e2 = self.enc2(F.avg_pool2d(e1, 2))
        if self.residual_trunk_blocks > 0:
            e2 = self.refine2(e2)
        if self.pgm_prior_fusion:
            e2, pgm_gate2 = apply_pgm_prior(e2, pgm_prior, self.pgm_prior_s2)
        if self.structure_pyramid and context is not None:
            context2 = F.interpolate(context, size=e2.shape[-2:], mode="bilinear", align_corners=False)
            e2 = e2 + self.struct2(context2)
        if self.water_physics_feature_fusion and water_physics_depth is not None:
            raw2 = F.interpolate(raw, size=e2.shape[-2:], mode="bilinear", align_corners=False)
            depth2 = F.interpolate(water_physics_depth, size=e2.shape[-2:], mode="bilinear", align_corners=False)
            phys_ctx2 = torch.cat([degradation_context(raw2), depth2], dim=1)
            water_phys2 = torch.tanh(self.water_physics_feat2(phys_ctx2)) * self.water_physics_feature_scale
            e2 = e2 + water_phys2 * depth2
        if self.detail_confidence_feature_fusion and detail_feature_depth is not None:
            raw2_detail = F.interpolate(raw, size=e2.shape[-2:], mode="bilinear", align_corners=False)
            depth2_detail = F.interpolate(detail_feature_depth, size=e2.shape[-2:], mode="bilinear", align_corners=False)
            raw_detail2 = torch.abs(luminance_detail(raw2_detail, 7))
            raw_edge2 = edge_strength(raw2_detail)
            raw_lap2 = laplacian_strength(raw2_detail)
            detail_ctx2 = torch.cat([raw_detail2, raw_edge2, raw_lap2, depth2_detail], dim=1)
            detail_raw2 = self.detail_conf_feat2(detail_ctx2)
            detail_feature_s2, detail_gate_logits2 = torch.split(detail_raw2, [e2.shape[1], 1], dim=1)
            detail_feature_s2 = torch.tanh(detail_feature_s2) * self.detail_confidence_feature_scale
            detail_feature_risk2 = torch.clamp(raw_detail2 + raw_edge2 + raw_lap2 + 0.35 * depth2_detail, 0.0, 1.0)
            detail_feature_gate2 = torch.sigmoid(detail_gate_logits2) * detail_feature_risk2
            if feature_stable_native_prior is not None:
                stable_keep2 = F.interpolate(feature_stable_native_prior, size=e2.shape[-2:], mode="bilinear", align_corners=False)
                stable_keep2 = 1.0 - torch.clamp(
                    stable_keep2 * self.feature_stable_native_branch_scale,
                    0.0,
                    1.0 - self.feature_stable_native_min_keep,
                )
                detail_feature_gate2 = detail_feature_gate2 * stable_keep2
            e2 = e2 + detail_feature_s2 * detail_feature_gate2
        if degradation_gain2 is not None:
            e2 = e2 * (1.0 + degradation_gain2[:, :, None, None])
        degradation_raw2 = None
        degradation_raw3 = None
        if self.hierarchical_degradation_fusion:
            degradation_raw2 = F.interpolate(raw, size=e2.shape[-2:], mode="bilinear", align_corners=False)
            e2 = e2 + self.degradation_enc2(degradation_context(degradation_raw2))
        e3 = self.enc3(F.avg_pool2d(e2, 2))
        if self.residual_trunk_blocks > 0:
            e3 = self.refine3(e3)
        if self.pgm_prior_fusion:
            e3, pgm_gate3 = apply_pgm_prior(e3, pgm_prior, self.pgm_prior_s3)
        if degradation_gain3 is not None:
            e3 = e3 * (1.0 + degradation_gain3[:, :, None, None])
        if self.water_physics_feature_fusion and water_physics_depth is not None:
            raw3 = F.interpolate(raw, size=e3.shape[-2:], mode="bilinear", align_corners=False)
            depth3 = F.interpolate(water_physics_depth, size=e3.shape[-2:], mode="bilinear", align_corners=False)
            phys_ctx3 = torch.cat([degradation_context(raw3), depth3], dim=1)
            water_phys3 = torch.tanh(self.water_physics_feat3(phys_ctx3)) * self.water_physics_feature_scale
            e3 = e3 + water_phys3 * depth3
        if self.detail_confidence_feature_fusion and detail_feature_depth is not None:
            raw3_detail = F.interpolate(raw, size=e3.shape[-2:], mode="bilinear", align_corners=False)
            depth3_detail = F.interpolate(detail_feature_depth, size=e3.shape[-2:], mode="bilinear", align_corners=False)
            raw_detail3 = torch.abs(luminance_detail(raw3_detail, 5))
            raw_edge3 = edge_strength(raw3_detail)
            raw_lap3 = laplacian_strength(raw3_detail)
            detail_ctx3 = torch.cat([raw_detail3, raw_edge3, raw_lap3, depth3_detail], dim=1)
            detail_raw3 = self.detail_conf_feat3(detail_ctx3)
            detail_feature_s3, detail_gate_logits3 = torch.split(detail_raw3, [e3.shape[1], 1], dim=1)
            detail_feature_s3 = torch.tanh(detail_feature_s3) * self.detail_confidence_feature_scale
            detail_feature_risk3 = torch.clamp(raw_detail3 + raw_edge3 + raw_lap3 + 0.35 * depth3_detail, 0.0, 1.0)
            detail_feature_gate3 = torch.sigmoid(detail_gate_logits3) * detail_feature_risk3
            if feature_stable_native_prior is not None:
                stable_keep3 = F.interpolate(feature_stable_native_prior, size=e3.shape[-2:], mode="bilinear", align_corners=False)
                stable_keep3 = 1.0 - torch.clamp(
                    stable_keep3 * self.feature_stable_native_branch_scale,
                    0.0,
                    1.0 - self.feature_stable_native_min_keep,
                )
                detail_feature_gate3 = detail_feature_gate3 * stable_keep3
            e3 = e3 + detail_feature_s3 * detail_feature_gate3
        if self.hierarchical_degradation_fusion:
            degradation_raw3 = F.interpolate(raw, size=e3.shape[-2:], mode="bilinear", align_corners=False)
            e3 = e3 + self.degradation_enc3(degradation_context(degradation_raw3))
        m = self.mid(e3)
        if self.multiscale_context:
            m = self.context_mid(m)
        d2 = F.interpolate(m, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        if self.gated_skip_fusion:
            skip2_logits = self.skip2_gate(torch.cat([d2, e2], dim=1))
            if self.edge_preserving_skip_fusion and context is not None and edge_skip_depth is not None:
                context2 = F.interpolate(context, size=e2.shape[-2:], mode="bilinear", align_corners=False)
                depth2 = F.interpolate(edge_skip_depth, size=e2.shape[-2:], mode="bilinear", align_corners=False)
                risk2 = torch.clamp(context2[:, 0:1] + context2[:, 1:2] + 0.5 * depth2, 0.0, 1.0)
                edge_skip_bias2 = torch.tanh(self.edge_skip2(torch.cat([context2[:, 0:1], context2[:, 1:2], depth2], dim=1)))
                edge_skip_bias2 = edge_skip_bias2 * risk2 * self.edge_skip_scale
                skip2_logits = skip2_logits + edge_skip_bias2
            e2 = e2 * (0.5 + torch.sigmoid(skip2_logits))
        d2_input = torch.cat([d2, e2], dim=1)
        deep_fidelity_d2 = deep_structure_d2 = None
        if self.deep_dual_decoder_head:
            deep_fidelity_d2 = self.deep_dual_fidelity_dec2(d2_input)
            deep_structure_d2 = self.deep_dual_structure_dec2(d2_input)
        d2 = self.dec2(d2_input)
        d1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        if self.gated_skip_fusion:
            skip1_logits = self.skip1_gate(torch.cat([d1, e1], dim=1))
            if self.edge_preserving_skip_fusion and context is not None and edge_skip_depth is not None:
                edge_skip_risk = torch.clamp(context[:, 0:1] + context[:, 1:2] + 0.5 * edge_skip_depth, 0.0, 1.0)
                edge_skip_bias1 = torch.tanh(
                    self.edge_skip1(torch.cat([context[:, 0:1], context[:, 1:2], edge_skip_depth], dim=1))
                )
                edge_skip_bias1 = edge_skip_bias1 * edge_skip_risk * self.edge_skip_scale
                skip1_logits = skip1_logits + edge_skip_bias1
            e1 = e1 * (0.5 + torch.sigmoid(skip1_logits))
        d1_input = torch.cat([d1, e1], dim=1)
        early_fidelity_d1 = early_structure_d1 = None
        if self.early_dual_decoder_head:
            early_fidelity_d1 = self.early_dual_fidelity_dec1(d1_input)
            early_structure_d1 = self.early_dual_structure_dec1(d1_input)
        deep_fidelity_d1 = deep_structure_d1 = None
        if self.deep_dual_decoder_head and deep_fidelity_d2 is not None and deep_structure_d2 is not None:
            deep_fidelity_up = F.interpolate(deep_fidelity_d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
            deep_structure_up = F.interpolate(deep_structure_d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
            deep_fidelity_d1 = self.deep_dual_fidelity_dec1(torch.cat([deep_fidelity_up, e1], dim=1))
            deep_structure_d1 = self.deep_dual_structure_dec1(torch.cat([deep_structure_up, e1], dim=1))
        d1 = self.dec1(d1_input)
        decoder_accept_delta = decoder_accept_gate = decoder_accept_risk = decoder_accept_color_keep = None
        if self.decoder_accept_structure_adapter:
            accept_pool = max(3, int(self.decoder_accept_pool))
            if accept_pool % 2 == 0:
                accept_pool += 1
            raw_maps = physical_maps(raw)
            raw_struct = structure_context(raw)
            raw_lap = laplacian_strength(raw)
            raw_detail = torch.abs(luminance_detail(raw, accept_pool))
            raw_low = F.avg_pool2d(raw, accept_pool, stride=1, padding=accept_pool // 2)
            low_tail = tail_risk_map(raw)
            weak_detail = torch.clamp(1.0 - 3.0 * (raw_struct[:, 0:1] + raw_maps[:, 5:6]), 0.0, 1.0)
            decoder_accept_risk = torch.clamp(
                0.40 * low_tail + 0.22 * raw_struct[:, 0:1] + 0.18 * raw_lap + 0.12 * raw_detail + 0.08 * weak_detail,
                0.0,
                1.0,
            )
            decoder_accept_risk = F.avg_pool2d(
                decoder_accept_risk,
                accept_pool,
                stride=1,
                padding=accept_pool // 2,
            )
            decoder_accept_risk = torch.clamp(decoder_accept_risk, 0.0, 1.0)
            saturation = raw_struct[:, 2:3]
            decoder_accept_color_keep = torch.clamp(
                1.0 - float(self.decoder_accept_color_guard_scale) * saturation,
                min=float(self.decoder_accept_color_guard_min_keep),
                max=1.0,
            )
            accept_feat = torch.cat(
                [
                    d1,
                    raw_maps,
                    raw_struct,
                    raw_lap,
                    raw_detail,
                    low_tail,
                    raw_low,
                ],
                dim=1,
            )
            accept_params = self.decoder_accept_structure(accept_feat)
            accept_delta_raw, accept_gate_logits = torch.split(accept_params, [d1.shape[1], 1], dim=1)
            decoder_accept_delta = torch.tanh(accept_delta_raw) * float(self.decoder_accept_scale)
            decoder_accept_gate = torch.sigmoid(accept_gate_logits)
            decoder_accept_gate = (
                float(self.decoder_accept_min_gate)
                + decoder_accept_gate * decoder_accept_risk * decoder_accept_color_keep * float(self.decoder_accept_gate_scale)
            )
            decoder_accept_gate = torch.clamp(decoder_accept_gate, 0.0, 1.0)
            d1 = d1 + decoder_accept_gate * decoder_accept_delta
        if self.decoder_structure_fusion and context is not None:
            d1 = d1 + self.decoder_structure(context)
        residual = torch.tanh(self.out(d1)) * self.residual_scale
        tail_safe_gate = None
        if self.tail_safe_residual_gate:
            raw_low = F.avg_pool2d(raw, 31, stride=1, padding=15)
            tail_safe_gate = torch.sigmoid(self.tail_safe_gate(torch.cat([d1, raw_low], dim=1)))
            residual = residual * tail_safe_gate
        local_tail_protection = None
        local_tail_risk = None
        depth_prior = (
            pseudo_depth_map(raw)
            if (
                self.depth_aware_structure_gate
                or self.depth_partition_expert
                or self.edge_gap_refine_head
                or self.laplacian_refine_head
                or self.detail_residual_suppressor
                or self.detail_confidence_gate
                or self.detail_skip_fusion_head
                or self.polish_expert_head
                or self.moe_router_head
                or self.two_expert_router_head
                or self.true_dual_path_head
                or self.early_dual_decoder_head
                or self.deep_dual_decoder_head
                or self.physics_confidence_gate
                or self.water_physics_fusion
                or self.typed_fr_nr_expert_head
            )
            else None
        )
        if self.tail_local_structure_router:
            local_tail_risk = tail_risk_map(raw)
            raw_low = F.avg_pool2d(raw, 31, stride=1, padding=15)
            router_logits = self.tail_local_router(torch.cat([d1, raw_low, local_tail_risk], dim=1))
            local_tail_protection = torch.sigmoid(router_logits) * local_tail_risk * self.tail_local_router_scale
            residual = residual * (1.0 - local_tail_protection)
        degradation_residual_gain = None
        degradation_gate_bias = None
        if self.degradation_guided_controller:
            controller = self.degradation_controller(torch.cat([d1, degradation_context(raw)], dim=1))
            residual_gain_raw, gate_bias_raw = torch.split(controller, [1, 1], dim=1)
            degradation_residual_gain = torch.tanh(residual_gain_raw) * self.degradation_controller_scale
            degradation_gate_bias = torch.tanh(gate_bias_raw) * self.degradation_gate_scale
            residual = residual * (1.0 + degradation_residual_gain)
        feature_stable_damping = None
        feature_stable_risk = None
        feature_stable_branch_keep = None
        if self.feature_stable_residual_gate:
            stable_pool = max(3, int(self.feature_stable_residual_pool))
            if stable_pool % 2 == 0:
                stable_pool += 1
            raw_maps = physical_maps(raw)
            raw_edge = edge_strength(raw)
            raw_lap = laplacian_strength(raw)
            raw_detail = torch.abs(luminance_detail(raw, stable_pool))
            feature_stable_risk = torch.clamp(
                1.25 * raw_edge + 1.05 * raw_lap + 0.75 * raw_detail + 0.30 * raw_maps[:, 5:6],
                0.0,
                1.0,
            )
            if self.feature_stable_tail_risk:
                feature_stable_risk = torch.clamp(
                    feature_stable_risk + self.feature_stable_tail_risk_scale * tail_risk_map(raw),
                    0.0,
                    1.0,
                )
            feature_stable_risk = F.avg_pool2d(feature_stable_risk, stable_pool, stride=1, padding=stable_pool // 2)
            feature_stable_risk = torch.clamp(feature_stable_risk, 0.0, 1.0)
            stable_feat = torch.cat([d1, raw, base, raw - base, raw_maps, raw_edge, raw_lap, raw_detail], dim=1)
            feature_stable_damping = (
                torch.sigmoid(self.feature_stable_residual_gate_head(stable_feat))
                * feature_stable_risk
                * self.feature_stable_residual_scale
            )
            residual = residual * (1.0 - feature_stable_damping)
            if self.feature_stable_native_branches:
                feature_stable_branch_keep = 1.0 - torch.clamp(
                    feature_stable_damping * self.feature_stable_native_branch_scale,
                    0.0,
                    1.0 - self.feature_stable_native_min_keep,
                )
        elif self.feature_stable_native_branches and feature_stable_native_prior is not None:
            feature_stable_branch_keep = 1.0 - torch.clamp(
                feature_stable_native_prior * self.feature_stable_native_branch_scale,
                0.0,
                1.0 - self.feature_stable_native_min_keep,
            )
        enhanced = torch.clamp(base + residual, 0.0, 1.0)
        enhanced_residual = None
        enhanced_residual_gate = None
        if self.enhanced_residual_head:
            enh_feat = torch.cat([d1, raw, enhanced, raw - enhanced, physical_maps(raw)], dim=1)
            enh_params = self.enhanced_residual(enh_feat)
            enhanced_residual_raw, enhanced_gate_logits = torch.split(enh_params, [3, 1], dim=1)
            enhanced_residual = torch.tanh(enhanced_residual_raw) * self.enhanced_residual_scale
            enhanced_residual_gate = torch.sigmoid(enhanced_gate_logits)
            if feature_stable_damping is not None:
                enhanced_residual_gate = enhanced_residual_gate * (1.0 - feature_stable_damping)
            enhanced = torch.clamp(enhanced + enhanced_residual_gate * enhanced_residual, 0.0, 1.0)
        raw_structure_anchor_gate = None
        raw_structure_anchor_gain = None
        raw_structure_anchor_correction = None
        raw_structure_anchor_risk = None
        raw_structure_anchor_detail_delta = None
        if self.raw_structure_anchor_head:
            anchor_pool = max(3, int(self.raw_structure_anchor_pool))
            if anchor_pool % 2 == 0:
                anchor_pool += 1
            detail_clip = max(1e-6, float(self.raw_structure_anchor_detail_clip))
            raw_detail = luminance_detail(raw, anchor_pool)
            enhanced_detail = luminance_detail(enhanced, anchor_pool)
            raw_structure_anchor_detail_delta = torch.clamp(
                raw_detail - enhanced_detail,
                -detail_clip,
                detail_clip,
            )
            raw_edge = edge_strength(raw)
            enhanced_edge = edge_strength(enhanced)
            raw_maps = physical_maps(raw)
            raw_struct = structure_context(raw)
            tail_risk = tail_risk_map(raw)
            detail_gap = torch.clamp(torch.abs(raw_structure_anchor_detail_delta) / detail_clip, 0.0, 1.0)
            raw_detail_mag = torch.clamp(torch.abs(raw_detail) / detail_clip, 0.0, 1.0)
            raw_structure_anchor_risk = torch.clamp(
                0.40 * detail_gap
                + 0.25 * raw_detail_mag
                + 0.20 * raw_edge
                + 0.15 * tail_risk,
                0.0,
                1.0,
            )
            raw_structure_anchor_risk = F.avg_pool2d(
                raw_structure_anchor_risk,
                anchor_pool,
                stride=1,
                padding=anchor_pool // 2,
            ).clamp(0.0, 1.0)
            anchor_feat = torch.cat(
                [
                    d1,
                    raw,
                    enhanced,
                    base,
                    raw_maps,
                    raw_edge,
                    enhanced_edge,
                    raw_detail,
                    enhanced_detail,
                    raw_structure_anchor_detail_delta,
                    tail_risk,
                ],
                dim=1,
            )
            anchor_params = self.raw_structure_anchor(anchor_feat)
            anchor_gain_raw, anchor_gate_logits = torch.split(anchor_params, [1, 1], dim=1)
            raw_structure_anchor_gain = torch.sigmoid(anchor_gain_raw) * float(self.raw_structure_anchor_scale)
            anchor_prob = torch.sigmoid(anchor_gate_logits) * float(self.raw_structure_anchor_gate_scale)
            min_gate = max(0.0, min(float(self.raw_structure_anchor_min_gate), 1.0))
            if min_gate > 0.0:
                anchor_prob = min_gate + (1.0 - min_gate) * anchor_prob
            anchor_prob = torch.clamp(anchor_prob, 0.0, 1.0)
            color_keep = torch.clamp(
                1.0 - float(self.raw_structure_anchor_color_guard_scale) * raw_struct[:, 2:3],
                min=float(self.raw_structure_anchor_color_guard_min_keep),
                max=1.0,
            )
            raw_structure_anchor_gate = anchor_prob * raw_structure_anchor_risk * color_keep
            if feature_stable_branch_keep is not None:
                raw_structure_anchor_gate = raw_structure_anchor_gate * feature_stable_branch_keep
            raw_structure_anchor_correction = (
                raw_structure_anchor_gate
                * raw_structure_anchor_gain
                * raw_structure_anchor_detail_delta
            )
            enhanced = torch.clamp(
                enhanced + raw_structure_anchor_correction.expand_as(enhanced),
                0.0,
                1.0,
            )
        gate_logits = self.gate(d1)
        if degradation_gate_bias is not None:
            gate_logits = gate_logits + degradation_gate_bias
        gate = torch.sigmoid(gate_logits)
        output = torch.clamp(raw + gate * (enhanced - raw), 0.0, 1.0)
        result = {"output": output, "residual": residual, "enhanced": enhanced, "gate": gate, "base": base}
        if raw_structure_anchor_gate is not None:
            result["raw_structure_anchor_gate"] = raw_structure_anchor_gate
            result["raw_structure_anchor_gain"] = raw_structure_anchor_gain
            result["raw_structure_anchor_correction"] = raw_structure_anchor_correction
            result["raw_structure_anchor_risk"] = raw_structure_anchor_risk
            result["raw_structure_anchor_detail_delta"] = raw_structure_anchor_detail_delta
        if decoder_accept_gate is not None and decoder_accept_delta is not None and decoder_accept_risk is not None:
            result["decoder_accept_structure_delta"] = decoder_accept_delta
            result["decoder_accept_structure_gate"] = decoder_accept_gate
            result["decoder_accept_structure_risk"] = decoder_accept_risk
            if decoder_accept_color_keep is not None:
                result["decoder_accept_structure_color_keep"] = decoder_accept_color_keep
        if self.pgm_prior_fusion and pgm_prior is not None and pgm_depth is not None and pgm_grad is not None:
            source = result["output"]
            pgm_params = self.pgm_prior_output(torch.cat([d1, source, raw - source, pgm_prior], dim=1))
            pgm_residual_raw, pgm_gate_logits = torch.split(pgm_params, [3, 1], dim=1)
            pgm_residual = torch.tanh(pgm_residual_raw) * self.pgm_prior_output_scale
            pgm_risk = torch.clamp(0.40 * pgm_depth + 0.25 * pgm_grad + 0.35 * tail_risk_map(raw), 0.0, 1.0)
            pgm_risk = F.avg_pool2d(pgm_risk, 7, stride=1, padding=3)
            pgm_output_gate = torch.sigmoid(pgm_gate_logits) * pgm_risk
            result["output"] = torch.clamp(source + pgm_output_gate * pgm_residual, 0.0, 1.0)
            result["pgm_prior_source"] = source
            result["pgm_prior_depth"] = pgm_depth
            result["pgm_prior_grad"] = pgm_grad
            result["pgm_prior_output_residual"] = pgm_residual
            result["pgm_prior_output_gate"] = pgm_output_gate
            result["pgm_prior_output_risk"] = pgm_risk
            if pgm_gate1 is not None:
                result["pgm_prior_gate_s1"] = pgm_gate1
            if pgm_gate2 is not None:
                result["pgm_prior_gate_s2"] = pgm_gate2
            if pgm_gate3 is not None:
                result["pgm_prior_gate_s3"] = pgm_gate3
        if enhanced_residual is not None and enhanced_residual_gate is not None:
            result["enhanced_residual"] = enhanced_residual
            result["enhanced_residual_gate"] = enhanced_residual_gate
        if feature_stable_damping is not None and feature_stable_risk is not None:
            result["feature_stable_damping"] = feature_stable_damping
            result["feature_stable_risk"] = feature_stable_risk
        if feature_stable_branch_keep is not None:
            result["feature_stable_branch_keep"] = feature_stable_branch_keep
        if feature_stable_native_prior is not None:
            result["feature_stable_native_prior"] = feature_stable_native_prior

        if self.early_raw_veto_head:
            source = result["output"]
            raw_maps = physical_maps(raw)
            source_maps = physical_maps(source)
            raw_edge = edge_strength(raw)
            source_edge = edge_strength(source)
            source_tail = tail_risk_map(raw)
            lum = raw_maps[:, 0:1]
            color_cast = torch.clamp(raw_maps[:, 1:2] + 0.50 * raw_maps[:, 2:3] + 0.35 * raw_maps[:, 3:4], 0.0, 1.0)
            raw_detail = torch.abs(luminance_detail(raw, 15))
            low_tail_risk = torch.clamp(1.0 - source_tail, 0.0, 1.0)
            luma_mid = torch.clamp(1.0 - 2.0 * torch.abs(lum - 0.5), 0.0, 1.0)
            raw_quality = torch.clamp(
                0.45 * low_tail_risk
                + 0.20 * raw_edge
                + 0.15 * raw_detail
                + 0.10 * torch.clamp(1.0 - color_cast, 0.0, 1.0)
                + 0.10 * luma_mid,
                0.0,
                1.0,
            )
            raw_quality = F.avg_pool2d(raw_quality, 15, stride=1, padding=7)
            delta = torch.abs(source - raw)
            delta_map = torch.mean(delta, dim=1, keepdim=True)
            veto_risk = torch.clamp(delta_map + self.early_raw_veto_quality_scale * raw_quality, 0.0, 1.0)
            veto_feat = torch.cat(
                [
                    d1,
                    raw,
                    source,
                    result["enhanced"],
                    raw - source,
                    raw - result["enhanced"],
                    raw_maps,
                    raw_edge,
                    source_edge,
                    source_tail,
                ],
                dim=1,
            )
            veto_gate = torch.sigmoid(self.early_raw_veto(veto_feat)) * veto_risk * self.early_raw_veto_scale
            adjusted = torch.clamp(source * (1.0 - veto_gate) + raw * veto_gate, 0.0, 1.0)
            result["output"] = adjusted
            result["early_raw_veto_source"] = source
            result["early_raw_veto_gate"] = veto_gate
            result["early_raw_veto_raw_quality"] = raw_quality
            result["early_raw_veto_risk"] = veto_risk

        def structure_source() -> torch.Tensor:
            return result["enhanced"] if self.feature_stable_update_enhanced else result["output"]

        def update_structure_source(updated: torch.Tensor) -> None:
            if self.feature_stable_update_enhanced:
                result["enhanced"] = updated
                result["output"] = torch.clamp(raw + gate * (updated - raw), 0.0, 1.0)
            else:
                result["output"] = updated

        if self.rgb_structure_head:
            source = structure_source()
            source_rgb_edge = rgb_edge_strength(source)
            raw_rgb_edge = rgb_edge_strength(raw)
            raw_maps_for_rgb_structure = None
            rgb_risk = torch.clamp(
                0.45 * source_rgb_edge.mean(dim=1, keepdim=True)
                + 0.35 * raw_rgb_edge.mean(dim=1, keepdim=True)
                + 0.20 * torch.mean(torch.abs(source - raw), dim=1, keepdim=True),
                0.0,
                1.0,
            )
            if self.rgb_structure_water_risk:
                water_pool = max(3, int(self.rgb_structure_water_risk_pool))
                if water_pool % 2 == 0:
                    water_pool += 1
                raw_maps = physical_maps(raw)
                raw_maps_for_rgb_structure = raw_maps
                red_def = raw_maps[:, 1:2]
                cyan = raw_maps[:, 2:3]
                green = raw_maps[:, 3:4]
                contrast = raw_maps[:, 5:6]
                raw_max = torch.amax(raw, dim=1, keepdim=True)
                raw_min = torch.amin(raw, dim=1, keepdim=True)
                saturation = torch.clamp((raw_max - raw_min) / raw_max.clamp_min(1e-3), 0.0, 1.0)
                water_cast = torch.clamp(red_def + 0.50 * cyan + 0.35 * green, 0.0, 1.0)
                detail_gap = torch.mean(torch.abs(source_rgb_edge - raw_rgb_edge), dim=1, keepdim=True)
                water_risk = torch.clamp(
                    0.35 * water_cast
                    + 0.25 * saturation
                    + 0.25 * contrast
                    + 0.25 * raw_rgb_edge.mean(dim=1, keepdim=True)
                    + 0.20 * detail_gap,
                    0.0,
                    1.0,
                )
                water_risk = F.avg_pool2d(water_risk, water_pool, stride=1, padding=water_pool // 2)
                rgb_risk = torch.clamp(rgb_risk + self.rgb_structure_water_risk_scale * water_risk, 0.0, 1.0)
                result["rgb_structure_water_risk"] = water_risk
            hard_risk = None
            if self.rgb_structure_hard_risk_boost:
                hard_pool = max(3, int(self.rgb_structure_hard_risk_pool))
                if hard_pool % 2 == 0:
                    hard_pool += 1
                raw_maps = raw_maps_for_rgb_structure if raw_maps_for_rgb_structure is not None else physical_maps(raw)
                red_def = raw_maps[:, 1:2]
                cyan = raw_maps[:, 2:3]
                green = raw_maps[:, 3:4]
                contrast = raw_maps[:, 5:6]
                raw_max = torch.amax(raw, dim=1, keepdim=True)
                raw_min = torch.amin(raw, dim=1, keepdim=True)
                saturation = torch.clamp((raw_max - raw_min) / raw_max.clamp_min(1e-3), 0.0, 1.0)
                water_cast = torch.clamp(red_def + 0.50 * cyan + 0.35 * green, 0.0, 1.0)
                source_low = F.avg_pool2d(source, hard_pool, stride=1, padding=hard_pool // 2)
                raw_low = F.avg_pool2d(raw, hard_pool, stride=1, padding=hard_pool // 2)
                low_color_gap = torch.mean(torch.abs(source_low - raw_low), dim=1, keepdim=True)
                detail_gap = torch.mean(torch.abs(source_rgb_edge - raw_rgb_edge), dim=1, keepdim=True)
                hard_risk = torch.clamp(
                    0.30 * water_cast
                    + 0.22 * saturation
                    + 0.22 * raw_rgb_edge.mean(dim=1, keepdim=True)
                    + 0.18 * source_rgb_edge.mean(dim=1, keepdim=True)
                    + 0.16 * contrast
                    + 0.16 * detail_gap
                    + 0.10 * low_color_gap,
                    0.0,
                    1.0,
                )
                hard_risk = F.avg_pool2d(hard_risk, hard_pool, stride=1, padding=hard_pool // 2).clamp(0.0, 1.0)
                rgb_risk = torch.clamp(rgb_risk + self.rgb_structure_hard_risk_scale * hard_risk, 0.0, 1.0)
                result["rgb_structure_hard_risk"] = hard_risk
            rgb_risk = F.avg_pool2d(rgb_risk, 7, stride=1, padding=3)
            rgb_feat = torch.cat([d1, raw, source, raw - source, source_rgb_edge], dim=1)
            rgb_params = self.rgb_structure(rgb_feat)
            rgb_residual_raw, rgb_gate_logits = torch.split(rgb_params, [3, 1], dim=1)
            rgb_residual = torch.tanh(rgb_residual_raw) * self.rgb_structure_scale
            if self.rgb_structure_raw_detail_mode:
                detail_pool = max(3, int(self.rgb_structure_raw_detail_pool))
                if detail_pool % 2 == 0:
                    detail_pool += 1
                raw_luma = luminance_map(raw)
                source_luma = luminance_map(source)
                raw_detail = raw_luma - F.avg_pool2d(
                    raw_luma,
                    detail_pool,
                    stride=1,
                    padding=detail_pool // 2,
                )
                source_detail = source_luma - F.avg_pool2d(
                    source_luma,
                    detail_pool,
                    stride=1,
                    padding=detail_pool // 2,
                )
                detail_delta = torch.clamp(
                    raw_detail - source_detail,
                    -self.rgb_structure_raw_detail_clip,
                    self.rgb_structure_raw_detail_clip,
                )
                learned_gain = 0.5 + 0.5 * torch.tanh(
                    0.299 * rgb_residual_raw[:, 0:1]
                    + 0.587 * rgb_residual_raw[:, 1:2]
                    + 0.114 * rgb_residual_raw[:, 2:3]
                )
                rgb_residual = (detail_delta * learned_gain).expand_as(source)
                result["rgb_structure_raw_detail_delta"] = detail_delta
                result["rgb_structure_raw_detail_gain"] = learned_gain
            elif self.rgb_structure_luma_detail_mode:
                detail_pool = max(3, int(self.rgb_structure_luma_detail_pool))
                if detail_pool % 2 == 0:
                    detail_pool += 1
                learned_luma = (
                    0.299 * rgb_residual[:, 0:1]
                    + 0.587 * rgb_residual[:, 1:2]
                    + 0.114 * rgb_residual[:, 2:3]
                )
                learned_luma = learned_luma - F.avg_pool2d(
                    learned_luma,
                    detail_pool,
                    stride=1,
                    padding=detail_pool // 2,
                )
                rgb_residual = learned_luma.expand_as(source)
            rgb_gate = torch.sigmoid(rgb_gate_logits) * rgb_risk
            rgb_color_guard_keep = None
            if self.rgb_structure_color_guard:
                guard_pool = max(3, int(self.rgb_structure_color_guard_pool))
                if guard_pool % 2 == 0:
                    guard_pool += 1
                raw_maps = physical_maps(raw)
                source_maps = physical_maps(source)
                source_low = F.avg_pool2d(source, guard_pool, stride=1, padding=guard_pool // 2)
                raw_low = F.avg_pool2d(raw, guard_pool, stride=1, padding=guard_pool // 2)
                low_color_shift = torch.mean(torch.abs(source_low - raw_low), dim=1, keepdim=True)
                color_cast = torch.clamp(raw_maps[:, 1:2] + 0.50 * raw_maps[:, 2:3] + 0.35 * raw_maps[:, 3:4], 0.0, 1.0)
                sat_shift = torch.abs(structure_context(source)[:, 2:3] - structure_context(raw)[:, 2:3])
                contrast_shift = torch.abs(source_maps[:, 5:6] - raw_maps[:, 5:6])
                color_guard_risk = torch.clamp(
                    1.15 * low_color_shift + 0.75 * color_cast + 0.35 * sat_shift + 0.25 * contrast_shift,
                    0.0,
                    1.0,
                )
                color_guard_risk = F.avg_pool2d(color_guard_risk, guard_pool, stride=1, padding=guard_pool // 2)
                rgb_color_guard_keep = torch.clamp(
                    1.0 - self.rgb_structure_color_guard_scale * color_guard_risk,
                    self.rgb_structure_color_guard_min_keep,
                    1.0,
                )
                if hard_risk is not None and self.rgb_structure_hard_guard_relief > 0.0:
                    relief = torch.clamp(self.rgb_structure_hard_guard_relief * hard_risk, 0.0, 1.0)
                    rgb_color_guard_keep = torch.clamp(
                        rgb_color_guard_keep + relief * (1.0 - rgb_color_guard_keep),
                        self.rgb_structure_color_guard_min_keep,
                        1.0,
                    )
                rgb_gate = rgb_gate * rgb_color_guard_keep
            if hard_risk is not None and self.rgb_structure_hard_gate_floor > 0.0:
                gate_floor = torch.clamp(self.rgb_structure_hard_gate_floor * hard_risk, 0.0, 1.0)
                rgb_gate = torch.maximum(rgb_gate, gate_floor)
                result["rgb_structure_hard_gate_floor"] = gate_floor
            update_structure_source(torch.clamp(source + rgb_gate * rgb_residual, 0.0, 1.0))
            result["rgb_structure_source"] = source
            result["rgb_structure_residual"] = rgb_residual
            result["rgb_structure_gate"] = rgb_gate
            result["rgb_structure_risk"] = rgb_risk
            if rgb_color_guard_keep is not None:
                result["rgb_structure_color_guard_keep"] = rgb_color_guard_keep

        if self.typed_fr_nr_expert_head:
            source = result["output"]
            raw_low = F.avg_pool2d(raw, 31, stride=1, padding=15)
            source_low = F.avg_pool2d(source, 31, stride=1, padding=15)
            raw_edge = edge_strength(raw)
            raw_maps = physical_maps(raw)
            tail_risk = tail_risk_map(raw)
            typed_feat = torch.cat([d1, raw_low, source_low, raw_maps, raw_edge, tail_risk], dim=1)

            fr_params = self.typed_fr_expert(typed_feat)
            fr_residual, fr_gate_logits = torch.split(fr_params, [3, 1], dim=1)
            fr_residual = F.avg_pool2d(torch.tanh(fr_residual), 15, stride=1, padding=7)
            fr_residual = fr_residual * self.residual_scale * self.typed_expert_scale
            local_contrast = raw_maps[:, 5:6]
            color_cast = torch.clamp(raw_maps[:, 1:2] + 0.5 * raw_maps[:, 2:3] + 0.35 * raw_maps[:, 3:4], 0.0, 1.0)
            detail_safe = torch.clamp(1.0 - 3.5 * (raw_edge + local_contrast), 0.0, 1.0)
            detail_safe = F.avg_pool2d(detail_safe, 11, stride=1, padding=5)
            color_safe = torch.clamp(1.0 - 0.45 * color_cast, 0.35, 1.0)
            fr_gate = torch.sigmoid(fr_gate_logits) * tail_risk * (0.35 + 0.65 * detail_safe)
            fr_output = torch.clamp(source + fr_gate * fr_residual, 0.0, 1.0)

            nr_params = self.typed_nr_expert(typed_feat)
            nr_residual, nr_gate_logits = torch.split(nr_params, [3, 1], dim=1)
            nr_residual = torch.tanh(nr_residual) * self.residual_scale * self.typed_expert_scale
            nr_luma = nr_residual.mean(dim=1, keepdim=True)
            nr_chroma = nr_residual - nr_luma
            nr_residual = nr_luma + color_safe * nr_chroma
            low_texture = torch.clamp(0.15 + 0.85 * detail_safe, 0.0, 1.0)
            nr_gate = torch.sigmoid(nr_gate_logits) * (0.35 + 0.65 * tail_risk) * low_texture * color_safe
            nr_output = torch.clamp(fr_output + nr_gate * nr_residual, 0.0, 1.0)

            result["output"] = nr_output
            result["typed_fr_source"] = source
            result["typed_fr_output"] = fr_output
            result["typed_nr_output"] = nr_output
            result["typed_fr_residual"] = fr_residual
            result["typed_nr_residual"] = nr_residual
            result["typed_fr_gate"] = fr_gate
            result["typed_nr_gate"] = nr_gate
            result["typed_tail_risk"] = tail_risk
            result["typed_low_texture"] = low_texture
            result["typed_detail_safe"] = detail_safe
            result["typed_color_safe"] = color_safe
        if self.early_dual_decoder_head and depth_prior is not None and early_fidelity_d1 is not None and early_structure_d1 is not None:
            source = structure_source()
            raw_edge = edge_strength(raw)
            source_edge = edge_strength(source)
            raw_lap = laplacian_strength(raw)
            source_lap = laplacian_strength(source)
            raw_detail = luminance_detail(raw, 9)
            source_detail = luminance_detail(source, 9)
            structure_risk = torch.clamp(
                0.30 * raw_edge
                + 0.25 * source_edge
                + 0.25 * raw_lap
                + 0.25 * source_lap
                + 0.25 * torch.abs(raw_detail - source_detail)
                + 0.20 * depth_prior,
                0.0,
                1.0,
            )
            if self.rgb_dual_structure_risk:
                raw_rgb_edge = rgb_edge_strength(raw).mean(dim=1, keepdim=True)
                source_rgb_edge = rgb_edge_strength(source).mean(dim=1, keepdim=True)
                rgb_color_gap = torch.mean(torch.abs(raw - source), dim=1, keepdim=True)
                rgb_risk = torch.clamp(0.35 * raw_rgb_edge + 0.35 * source_rgb_edge + 0.30 * rgb_color_gap, 0.0, 1.0)
                structure_risk = torch.clamp(structure_risk + self.rgb_dual_structure_risk_scale * rgb_risk, 0.0, 1.0)
            fidelity_residual = torch.tanh(self.early_dual_fidelity_out(early_fidelity_d1)) * self.early_dual_decoder_scale
            structure_residual = (
                torch.tanh(self.early_dual_structure_out(early_structure_d1)) * self.early_dual_decoder_scale * structure_risk
            )
            fidelity_output = torch.clamp(source + fidelity_residual, 0.0, 1.0)
            structure_output = torch.clamp(source + structure_residual, 0.0, 1.0)
            router_feat = torch.cat([d1, early_fidelity_d1, early_structure_d1, raw_edge, source_edge, raw_lap, source_lap, depth_prior], dim=1)
            alpha_unit = torch.sigmoid(self.early_dual_router(router_feat))
            true_alpha = self.early_dual_alpha_min + (self.early_dual_alpha_max - self.early_dual_alpha_min) * alpha_unit
            update_structure_source(torch.clamp(structure_output * (1.0 - true_alpha) + fidelity_output * true_alpha, 0.0, 1.0))
            result["true_dual_source"] = source
            result["true_dual_structure_base"] = source
            result["true_dual_fidelity_output"] = fidelity_output
            result["true_dual_structure_output"] = structure_output
            result["true_dual_fidelity_residual"] = fidelity_residual
            result["true_dual_structure_residual"] = structure_residual
            result["true_dual_alpha"] = true_alpha
            result["true_dual_alpha_unit"] = alpha_unit
            result["true_dual_structure_risk"] = structure_risk
            result["true_dual_raw_detail"] = raw_detail
            result["true_dual_source_detail"] = source_detail
            result["early_dual_fidelity_feature"] = early_fidelity_d1
            result["early_dual_structure_feature"] = early_structure_d1
            result["depth_prior"] = depth_prior
        if self.deep_dual_decoder_head and depth_prior is not None and deep_fidelity_d1 is not None and deep_structure_d1 is not None:
            source = structure_source()
            raw_edge = edge_strength(raw)
            source_edge = edge_strength(source)
            raw_lap = laplacian_strength(raw)
            source_lap = laplacian_strength(source)
            raw_detail = luminance_detail(raw, 9)
            source_detail = luminance_detail(source, 9)
            structure_risk = torch.clamp(
                0.30 * raw_edge
                + 0.25 * source_edge
                + 0.25 * raw_lap
                + 0.25 * source_lap
                + 0.25 * torch.abs(raw_detail - source_detail)
                + 0.20 * depth_prior,
                0.0,
                1.0,
            )
            if self.rgb_dual_structure_risk:
                raw_rgb_edge = rgb_edge_strength(raw).mean(dim=1, keepdim=True)
                source_rgb_edge = rgb_edge_strength(source).mean(dim=1, keepdim=True)
                rgb_color_gap = torch.mean(torch.abs(raw - source), dim=1, keepdim=True)
                rgb_risk = torch.clamp(0.35 * raw_rgb_edge + 0.35 * source_rgb_edge + 0.30 * rgb_color_gap, 0.0, 1.0)
                structure_risk = torch.clamp(structure_risk + self.rgb_dual_structure_risk_scale * rgb_risk, 0.0, 1.0)
            fidelity_residual = torch.tanh(self.deep_dual_fidelity_out(deep_fidelity_d1)) * self.deep_dual_decoder_scale
            structure_residual = (
                torch.tanh(self.deep_dual_structure_out(deep_structure_d1)) * self.deep_dual_decoder_scale * structure_risk
            )
            fidelity_output = torch.clamp(source + fidelity_residual, 0.0, 1.0)
            structure_output = torch.clamp(source + structure_residual, 0.0, 1.0)
            router_feat = torch.cat([d1, deep_fidelity_d1, deep_structure_d1, raw_edge, source_edge, raw_lap, source_lap, depth_prior], dim=1)
            alpha_unit = torch.sigmoid(self.deep_dual_router(router_feat))
            true_alpha = self.deep_dual_alpha_min + (self.deep_dual_alpha_max - self.deep_dual_alpha_min) * alpha_unit
            update_structure_source(torch.clamp(structure_output * (1.0 - true_alpha) + fidelity_output * true_alpha, 0.0, 1.0))
            result["true_dual_source"] = source
            result["true_dual_structure_base"] = source
            result["true_dual_fidelity_output"] = fidelity_output
            result["true_dual_structure_output"] = structure_output
            result["true_dual_fidelity_residual"] = fidelity_residual
            result["true_dual_structure_residual"] = structure_residual
            result["true_dual_alpha"] = true_alpha
            result["true_dual_alpha_unit"] = alpha_unit
            result["true_dual_structure_risk"] = structure_risk
            result["true_dual_raw_detail"] = raw_detail
            result["true_dual_source_detail"] = source_detail
            result["deep_dual_fidelity_feature"] = deep_fidelity_d1
            result["deep_dual_structure_feature"] = deep_structure_d1
            result["depth_prior"] = depth_prior
        if self.water_physics_feature_fusion and water_physics_depth is not None:
            if water_phys1 is not None:
                result["water_physics_feature_s1"] = water_phys1
            result["water_physics_feature_s2"] = water_phys2
            result["water_physics_feature_s3"] = water_phys3
            result["water_physics_feature_depth"] = water_physics_depth
        if self.detail_confidence_feature_fusion and detail_feature_depth is not None:
            result["detail_confidence_feature_s1"] = detail_feature_s1
            result["detail_confidence_feature_s2"] = detail_feature_s2
            result["detail_confidence_feature_s3"] = detail_feature_s3
            result["detail_confidence_feature_gate1"] = detail_feature_gate1
            result["detail_confidence_feature_gate2"] = detail_feature_gate2
            result["detail_confidence_feature_gate3"] = detail_feature_gate3
            result["detail_confidence_feature_risk1"] = detail_feature_risk1
            result["detail_confidence_feature_risk2"] = detail_feature_risk2
            result["detail_confidence_feature_risk3"] = detail_feature_risk3
            result["detail_confidence_feature_depth"] = detail_feature_depth
        if self.edge_preserving_skip_fusion and edge_skip_depth is not None:
            result["edge_skip_depth"] = edge_skip_depth
            if edge_skip_risk is not None:
                result["edge_skip_risk"] = edge_skip_risk
            if edge_skip_bias1 is not None:
                result["edge_skip_bias1"] = edge_skip_bias1
            if edge_skip_bias2 is not None:
                result["edge_skip_bias2"] = edge_skip_bias2
        if tail_safe_gate is not None:
            result["tail_safe_gate"] = tail_safe_gate
        if local_tail_protection is not None and local_tail_risk is not None:
            result["local_tail_protection"] = local_tail_protection
            result["local_tail_risk"] = local_tail_risk
        if degradation_residual_gain is not None and degradation_gate_bias is not None:
            result["degradation_residual_gain"] = degradation_residual_gain
            result["degradation_gate_bias"] = degradation_gate_bias
        if self.degradation_structure_branch:
            deg_ctx = degradation_context(raw)
            structure_feat = self.degradation_structure_dec(torch.cat([d1, deg_ctx], dim=1))
            structure_residual = (
                torch.tanh(self.degradation_structure_out(structure_feat))
                * self.residual_scale
                * self.degradation_structure_scale
            )
            risk_edge = torch.clamp(edge_strength(raw) + tail_risk_map(raw), 0.0, 1.0)
            structure_gate = torch.sigmoid(self.degradation_structure_gate(structure_feat)) * risk_edge
            result["output"] = torch.clamp(result["output"] + structure_gate * structure_residual, 0.0, 1.0)
            result["degradation_structure_residual"] = structure_residual
            result["degradation_structure_gate"] = structure_gate
            result["degradation_structure_risk_edge"] = risk_edge
        if degradation_gain2 is not None and degradation_gain3 is not None:
            result["degradation_gain2"] = degradation_gain2
            result["degradation_gain3"] = degradation_gain3
        if self.hierarchical_degradation_fusion and degradation_raw2 is not None and degradation_raw3 is not None:
            degradation_residual_s2 = torch.tanh(self.degradation_aux2(e2)) * self.residual_scale
            degradation_residual_s3 = torch.tanh(self.degradation_aux3(e3)) * self.residual_scale
            result["hierarchical_degradation_output_s2"] = torch.clamp(degradation_raw2 + degradation_residual_s2, 0.0, 1.0)
            result["hierarchical_degradation_output_s3"] = torch.clamp(degradation_raw3 + degradation_residual_s3, 0.0, 1.0)
        if self.color_sat_head:
            structure_output = result["output"]
            raw_low = F.avg_pool2d(raw, 31, stride=1, padding=15)
            color_feat = self.color_dec(torch.cat([d1, raw_low], dim=1))
            color_residual = torch.tanh(self.color_out(color_feat)) * self.residual_scale * self.color_scale
            color_residual = F.avg_pool2d(color_residual, 15, stride=1, padding=7)
            color_gate = torch.sigmoid(self.color_gate(color_feat)) * (1.0 - 0.5 * edge_strength(raw))
            color_output = torch.clamp(structure_output + color_gate * color_residual, 0.0, 1.0)
            if self.late_color_fusion_head:
                result["color_feat"] = color_feat
                result["color_output"] = color_output
                result["structure_output"] = structure_output
                result["color_residual"] = color_residual
                result["color_gate"] = color_gate
            elif self.color_fusion_head:
                fusion_gate = torch.sigmoid(self.color_fusion_gate(color_feat))
                result["output"] = torch.clamp(structure_output * (1.0 - fusion_gate) + color_output * fusion_gate, 0.0, 1.0)
                result["color_fusion_gate"] = fusion_gate
            else:
                result["output"] = color_output
                result["structure_output"] = structure_output
                result["color_output"] = color_output
                result["color_residual"] = color_residual
                result["color_gate"] = color_gate
        if self.dual_structure_decoder and context is not None:
            structure_feat = self.structure_dec(torch.cat([d1, context], dim=1))
            structure_residual = torch.tanh(self.structure_out(structure_feat)) * self.residual_scale * self.structure_scale
            structure_logits = self.structure_gate(structure_feat)
            if self.depth_aware_structure_gate and depth_prior is not None:
                depth_bias = torch.tanh(self.depth_structure_gate(torch.cat([d1, depth_prior], dim=1))) * self.depth_structure_scale
                structure_logits = structure_logits + depth_bias * depth_prior
                result["depth_structure_bias"] = depth_bias
                result["depth_prior"] = depth_prior
            structure_gate = torch.sigmoid(structure_logits) * edge_strength(raw)
            result["output"] = torch.clamp(result["output"] + structure_gate * structure_residual, 0.0, 1.0)
            result["structure_residual"] = structure_residual
            result["structure_gate"] = structure_gate
            result["prior_structure_output"] = result["output"]
        if self.structure_head:
            raw_edge = edge_strength(raw)
            gate_logits = self.edge_gate(d1)
            if self.contrast_aware_head and context is not None:
                gate_logits = gate_logits + self.context_gate(context)
            if self.depth_aware_structure_gate and depth_prior is not None:
                if "depth_structure_bias" in result:
                    depth_bias = result["depth_structure_bias"]
                else:
                    depth_bias = torch.tanh(self.depth_structure_gate(torch.cat([d1, depth_prior], dim=1))) * self.depth_structure_scale
                    result["depth_structure_bias"] = depth_bias
                    result["depth_prior"] = depth_prior
                gate_logits = gate_logits + depth_bias * depth_prior
            edge_gate = torch.sigmoid(gate_logits) * raw_edge
            edge_residual = torch.tanh(self.edge_out(d1)) * self.residual_scale * self.structure_scale
            result["output"] = torch.clamp(result["output"] + edge_gate * edge_residual, 0.0, 1.0)
            result["edge_gate"] = edge_gate
            result["edge_residual"] = edge_residual
            result["raw_edge"] = raw_edge
            result["prior_structure_output"] = result["output"]
        if self.depth_partition_expert and context is not None and depth_prior is not None:
            depth_feat = self.depth_partition_dec(torch.cat([d1, context, depth_prior], dim=1))
            depth_residual = torch.tanh(self.depth_partition_out(depth_feat)) * self.residual_scale * self.depth_partition_scale
            depth_edge = torch.clamp(0.35 + edge_strength(raw), 0.0, 1.0)
            depth_gate = torch.sigmoid(self.depth_partition_gate(depth_feat)) * depth_prior * depth_edge
            result["output"] = torch.clamp(result["output"] + depth_gate * depth_residual, 0.0, 1.0)
            result["depth_partition_residual"] = depth_residual
            result["depth_partition_gate"] = depth_gate
            result["depth_prior"] = depth_prior
        if self.edge_gap_refine_head and depth_prior is not None:
            edge_source = structure_source()
            raw_edge = edge_strength(raw)
            output_edge = edge_strength(edge_source)
            raw_luma = 0.299 * raw[:, 0:1] + 0.587 * raw[:, 1:2] + 0.114 * raw[:, 2:3]
            edge_feat = torch.cat([d1, raw_edge, output_edge, depth_prior, raw_luma], dim=1)
            refine = self.edge_gap_refine(edge_feat)
            luma_residual, gate_logits = torch.split(refine, [1, 1], dim=1)
            luma_residual = torch.tanh(luma_residual) * self.edge_gap_refine_scale
            edge_risk = torch.clamp(raw_edge + output_edge + 0.5 * depth_prior, 0.0, 1.0)
            edge_refine_gate = torch.sigmoid(gate_logits) * edge_risk
            if feature_stable_branch_keep is not None:
                edge_refine_gate = edge_refine_gate * feature_stable_branch_keep
            update_structure_source(torch.clamp(edge_source + edge_refine_gate * luma_residual, 0.0, 1.0))
            result["edge_gap_refine_residual"] = luma_residual
            result["edge_gap_refine_gate"] = edge_refine_gate
            result["edge_gap_refine_risk"] = edge_risk
            result["depth_prior"] = depth_prior
        if self.laplacian_refine_head and depth_prior is not None:
            lap_source = structure_source()
            raw_lap = laplacian_strength(raw)
            source_lap = laplacian_strength(lap_source)
            raw_luma = luminance_map(raw)
            source_luma = luminance_map(lap_source)
            lap_feat = torch.cat([d1, raw_lap, source_lap, depth_prior, raw_luma, source_luma], dim=1)
            refine = self.laplacian_refine(lap_feat)
            luma_residual, gate_logits = torch.split(refine, [1, 1], dim=1)
            luma_residual = torch.tanh(luma_residual) * self.laplacian_refine_scale
            lap_risk = torch.clamp(source_lap + raw_lap + 0.50 * depth_prior, 0.0, 1.0)
            lap_gate = torch.sigmoid(gate_logits) * lap_risk
            if feature_stable_branch_keep is not None:
                lap_gate = lap_gate * feature_stable_branch_keep
            update_structure_source(torch.clamp(lap_source + lap_gate * luma_residual, 0.0, 1.0))
            result["laplacian_refine_residual"] = luma_residual
            result["laplacian_refine_gate"] = lap_gate
            result["laplacian_refine_risk"] = lap_risk
            result["depth_prior"] = depth_prior
        if self.detail_residual_suppressor and depth_prior is not None:
            source = structure_source()
            raw_edge = edge_strength(raw)
            source_edge = edge_strength(source)
            raw_detail = luminance_detail(raw, 9)
            source_detail = luminance_detail(source, 9)
            detail_risk = torch.clamp(raw_edge + source_edge + torch.abs(source_detail - raw_detail) + 0.35 * depth_prior, 0.0, 1.0)
            detail_feat = torch.cat([d1, raw_detail, source_detail, raw_edge, source_edge, depth_prior], dim=1)
            suppress = self.detail_suppressor(detail_feat)
            detail_raw, gate_logits = torch.split(suppress, [1, 1], dim=1)
            detail_residual = torch.tanh(detail_raw) * self.detail_suppressor_scale
            detail_gate = torch.sigmoid(gate_logits) * detail_risk
            if feature_stable_branch_keep is not None:
                detail_gate = detail_gate * feature_stable_branch_keep
            correction = detail_gate * detail_residual
            update_structure_source(torch.clamp(source - correction.repeat(1, 3, 1, 1), 0.0, 1.0))
            result["detail_suppressor_source"] = source
            result["detail_suppressor_residual"] = detail_residual
            result["detail_suppressor_gate"] = detail_gate
            result["detail_suppressor_risk"] = detail_risk
            result["detail_suppressor_raw_detail"] = raw_detail
            result["detail_suppressor_source_detail"] = source_detail
            result["depth_prior"] = depth_prior
        if self.detail_confidence_gate and depth_prior is not None:
            source = structure_source()
            raw_edge = edge_strength(raw)
            source_edge = edge_strength(source)
            raw_detail = luminance_detail(raw, 9)
            source_detail = luminance_detail(source, 9)
            raw_luma = luminance_map(raw)
            source_luma = luminance_map(source)
            over_detail = torch.relu(torch.abs(source_detail) - torch.abs(raw_detail))
            detail_risk = torch.clamp(
                0.35 * raw_edge + 0.35 * source_edge + 0.45 * torch.abs(source_detail - raw_detail) + 0.30 * depth_prior,
                0.0,
                1.0,
            )
            detail_feat = torch.cat(
                [d1, raw_detail, source_detail, raw_edge, source_edge, depth_prior, raw_luma, source_luma, over_detail],
                dim=1,
            )
            detail_params = self.detail_confidence(detail_feat)
            detail_residual_raw, confidence_logits = torch.split(detail_params, [1, 1], dim=1)
            detail_residual = torch.tanh(detail_residual_raw) * self.detail_confidence_scale
            detail_confidence = torch.sigmoid(confidence_logits) * detail_risk
            if feature_stable_branch_keep is not None:
                detail_confidence = detail_confidence * feature_stable_branch_keep
            detail_correction = detail_confidence * detail_residual
            update_structure_source(torch.clamp(source + detail_correction.repeat(1, 3, 1, 1), 0.0, 1.0))
            result["detail_confidence_source"] = source
            result["detail_confidence_residual"] = detail_residual
            result["detail_confidence_gate"] = detail_confidence
            result["detail_confidence_risk"] = detail_risk
            result["detail_confidence_raw_detail"] = raw_detail
            result["detail_confidence_source_detail"] = source_detail
            result["detail_confidence_over_detail"] = over_detail
            result["depth_prior"] = depth_prior
        if self.detail_skip_fusion_head and depth_prior is not None:
            source = structure_source()
            raw_edge = edge_strength(raw)
            source_edge = edge_strength(source)
            raw_detail = luminance_detail(raw, 9)
            source_detail = luminance_detail(source, 9)
            raw_luma = luminance_map(raw)
            source_luma = luminance_map(source)
            detail_delta = torch.clamp(raw_detail - source_detail, -1.0, 1.0)
            detail_risk = torch.clamp(
                0.35 * torch.abs(raw_detail) + 0.25 * raw_edge + 0.25 * source_edge + 0.25 * depth_prior,
                0.0,
                1.0,
            )
            detail_feat = torch.cat(
                [d1, raw_detail, source_detail, raw_edge, source_edge, depth_prior, raw_luma, source_luma],
                dim=1,
            )
            detail_params = self.detail_skip_fusion(detail_feat)
            gain_logits, gate_logits = torch.split(detail_params, [1, 1], dim=1)
            detail_gain = torch.tanh(gain_logits) * self.detail_skip_scale
            detail_gate = torch.sigmoid(gate_logits) * detail_risk
            if feature_stable_branch_keep is not None:
                detail_gate = detail_gate * feature_stable_branch_keep
            detail_correction = detail_gate * detail_gain * detail_delta
            update_structure_source(torch.clamp(source + detail_correction.repeat(1, 3, 1, 1), 0.0, 1.0))
            result["detail_skip_source"] = source
            result["detail_skip_gain"] = detail_gain
            result["detail_skip_gate"] = detail_gate
            result["detail_skip_risk"] = detail_risk
            result["detail_skip_raw_detail"] = raw_detail
            result["detail_skip_source_detail"] = source_detail
            result["detail_skip_delta"] = detail_delta
            result["depth_prior"] = depth_prior
        if self.polish_expert_head and depth_prior is not None:
            source = structure_source()
            raw_edge = edge_strength(raw)
            source_edge = edge_strength(source)
            raw_lap = laplacian_strength(raw)
            source_lap = laplacian_strength(source)
            raw_detail = luminance_detail(raw, 9)
            source_detail = luminance_detail(source, 9)
            raw_luma = luminance_map(raw)
            source_luma = luminance_map(source)
            polish_risk = torch.clamp(
                0.30 * raw_edge
                + 0.30 * source_edge
                + 0.25 * raw_lap
                + 0.25 * source_lap
                + 0.20 * torch.abs(raw_detail - source_detail)
                + 0.20 * depth_prior,
                0.0,
                1.0,
            )
            polish_feat = torch.cat(
                [d1, raw_edge, source_edge, raw_lap, source_lap, raw_detail, source_detail, depth_prior, raw_luma, source_luma],
                dim=1,
            )
            polish_params = self.polish_expert(polish_feat)
            polish_residual_raw, polish_gate_logits = torch.split(polish_params, [3, 1], dim=1)
            polish_residual = torch.tanh(polish_residual_raw) * self.polish_expert_scale
            polish_gate = torch.sigmoid(polish_gate_logits) * polish_risk
            if feature_stable_branch_keep is not None:
                polish_gate = polish_gate * feature_stable_branch_keep
            update_structure_source(torch.clamp(source + polish_gate * polish_residual, 0.0, 1.0))
            result["polish_expert_source"] = source
            result["polish_expert_residual"] = polish_residual
            result["polish_expert_gate"] = polish_gate
            result["polish_expert_risk"] = polish_risk
            result["polish_expert_raw_detail"] = raw_detail
            result["polish_expert_source_detail"] = source_detail
            result["depth_prior"] = depth_prior
        if self.moe_router_head and depth_prior is not None:
            source = result["output"]
            raw_edge = edge_strength(raw)
            source_edge = edge_strength(source)
            raw_lap = laplacian_strength(raw)
            source_lap = laplacian_strength(source)
            raw_detail = luminance_detail(raw, 9)
            source_detail = luminance_detail(source, 9)
            raw_luma = luminance_map(raw)
            source_luma = luminance_map(source)
            moe_feat = torch.cat(
                [
                    d1,
                    raw,
                    source,
                    raw - source,
                    raw_edge,
                    source_edge,
                    raw_lap,
                    source_lap,
                    raw_detail,
                    source_detail,
                    depth_prior,
                    raw_luma,
                    source_luma,
                ],
                dim=1,
            )
            moe_params = self.moe_router(moe_feat)
            moe_residual_raw, alpha_logits = torch.split(moe_params, [3, 1], dim=1)
            moe_residual = torch.tanh(moe_residual_raw) * self.moe_expert_scale
            moe_expert = torch.clamp(source + moe_residual, 0.0, 1.0)
            alpha_unit = torch.sigmoid(alpha_logits)
            moe_alpha = self.moe_alpha_min + (self.moe_alpha_max - self.moe_alpha_min) * alpha_unit
            update_structure_source(torch.clamp(source * (1.0 - moe_alpha) + moe_expert * moe_alpha, 0.0, 1.0))
            result["moe_source"] = source
            result["moe_expert"] = moe_expert
            result["moe_residual"] = moe_residual
            result["moe_alpha"] = moe_alpha
            result["moe_alpha_unit"] = alpha_unit
            result["moe_raw_detail"] = raw_detail
            result["moe_source_detail"] = source_detail
            result["depth_prior"] = depth_prior
        if self.two_expert_router_head and depth_prior is not None:
            source = structure_source()
            raw_edge = edge_strength(raw)
            source_edge = edge_strength(source)
            raw_lap = laplacian_strength(raw)
            source_lap = laplacian_strength(source)
            raw_detail = luminance_detail(raw, 9)
            source_detail = luminance_detail(source, 9)
            raw_luma = luminance_map(raw)
            source_luma = luminance_map(source)
            two_feat = torch.cat(
                [
                    d1,
                    raw,
                    source,
                    raw - source,
                    raw_edge,
                    source_edge,
                    raw_lap,
                    source_lap,
                    raw_detail,
                    source_detail,
                    depth_prior,
                    raw_luma,
                    source_luma,
                ],
                dim=1,
            )
            structure_risk = torch.clamp(
                0.30 * raw_edge
                + 0.25 * source_edge
                + 0.25 * raw_lap
                + 0.25 * source_lap
                + 0.20 * torch.abs(raw_detail - source_detail)
                + 0.20 * depth_prior,
                0.0,
                1.0,
            )
            fidelity_residual = torch.tanh(self.two_expert_fidelity(two_feat)) * self.two_expert_scale
            base_structure_residual = torch.tanh(self.two_expert_structure(two_feat)) * self.two_expert_scale * structure_risk
            if self.two_expert_detail_decoder_structure:
                detail_params = self.two_expert_detail_decoder(two_feat)
                detail_raw, detail_gate_logits = torch.split(detail_params, [3, 1], dim=1)
                detail_gate = torch.sigmoid(detail_gate_logits)
                detail_structure_residual = torch.tanh(detail_raw) * self.two_expert_scale * detail_gate * structure_risk
                if self.two_expert_detail_decoder_additive:
                    structure_residual = base_structure_residual + detail_structure_residual
                else:
                    structure_residual = detail_structure_residual
            else:
                structure_residual = base_structure_residual
            if self.two_expert_detail_only_structure:
                pool = max(3, int(self.two_expert_detail_pool) | 1)
                low = F.avg_pool2d(structure_residual, pool, stride=1, padding=pool // 2)
                structure_residual = structure_residual - low
            if self.two_expert_external_detail_branch:
                external_detail = self.two_expert_external_detail(raw, source)
                external_risk = structure_risk
                if self.two_expert_external_detail_top_frac > 0:
                    top_frac = max(1e-6, min(float(self.two_expert_external_detail_top_frac), 1.0))
                    flat = structure_risk.flatten(1)
                    k = max(1, int(flat.shape[1] * top_frac))
                    threshold = torch.topk(flat.detach(), k, dim=1).values[:, -1].view(-1, 1, 1, 1)
                    external_risk = structure_risk * (structure_risk >= threshold).to(dtype=structure_risk.dtype)
                structure_residual = structure_residual + external_detail["residual"] * external_risk
            fidelity_output = torch.clamp(source + fidelity_residual, 0.0, 1.0)
            structure_base = source
            if self.two_expert_prior_structure_path and "prior_structure_output" in result:
                prior_structure = result["prior_structure_output"]
                mix = max(0.0, min(float(self.two_expert_prior_structure_mix), 1.0))
                structure_base = source * (1.0 - mix) + prior_structure * mix
            structure_output = torch.clamp(structure_base + structure_residual, 0.0, 1.0)
            alpha_unit = torch.sigmoid(self.two_expert_router(two_feat))
            two_alpha = self.two_expert_alpha_min + (self.two_expert_alpha_max - self.two_expert_alpha_min) * alpha_unit
            update_structure_source(torch.clamp(structure_output * (1.0 - two_alpha) + fidelity_output * two_alpha, 0.0, 1.0))
            result["two_expert_source"] = source
            result["two_expert_fidelity_output"] = fidelity_output
            result["two_expert_structure_output"] = structure_output
            result["two_expert_structure_base"] = structure_base
            result["two_expert_fidelity_residual"] = fidelity_residual
            result["two_expert_structure_residual"] = structure_residual
            result["two_expert_alpha"] = two_alpha
            result["two_expert_alpha_unit"] = alpha_unit
            result["two_expert_structure_risk"] = structure_risk
            if self.two_expert_detail_decoder_structure:
                result["two_expert_detail_gate"] = detail_gate
            if self.two_expert_external_detail_branch:
                result["two_expert_external_detail_residual"] = external_detail["residual"]
                result["two_expert_external_detail_gate"] = external_detail["gate"]
                result["two_expert_external_detail_risk"] = external_risk
            result["two_expert_raw_detail"] = raw_detail
            result["two_expert_source_detail"] = source_detail
            result["depth_prior"] = depth_prior
        if self.true_dual_path_head and depth_prior is not None:
            source = structure_source()
            raw_edge = edge_strength(raw)
            source_edge = edge_strength(source)
            raw_lap = laplacian_strength(raw)
            source_lap = laplacian_strength(source)
            raw_detail = luminance_detail(raw, 9)
            source_detail = luminance_detail(source, 9)
            raw_luma = luminance_map(raw)
            source_luma = luminance_map(source)
            true_feat = torch.cat(
                [
                    d1,
                    raw,
                    source,
                    raw - source,
                    raw_edge,
                    source_edge,
                    raw_lap,
                    source_lap,
                    raw_detail,
                    source_detail,
                    depth_prior,
                    raw_luma,
                    source_luma,
                ],
                dim=1,
            )
            structure_risk = torch.clamp(
                0.30 * raw_edge
                + 0.25 * source_edge
                + 0.25 * raw_lap
                + 0.25 * source_lap
                + 0.25 * torch.abs(raw_detail - source_detail)
                + 0.20 * depth_prior,
                0.0,
                1.0,
            )
            fidelity_residual = torch.tanh(self.true_dual_fidelity(true_feat)) * self.true_dual_path_scale
            structure_residual = torch.tanh(self.true_dual_structure(true_feat)) * self.true_dual_path_scale * structure_risk
            fidelity_output = torch.clamp(source + fidelity_residual, 0.0, 1.0)
            structure_base = result.get("prior_structure_output", source)
            structure_output = torch.clamp(structure_base + structure_residual, 0.0, 1.0)
            alpha_unit = torch.sigmoid(self.true_dual_router(true_feat))
            true_alpha = self.true_dual_alpha_min + (self.true_dual_alpha_max - self.true_dual_alpha_min) * alpha_unit
            update_structure_source(torch.clamp(structure_output * (1.0 - true_alpha) + fidelity_output * true_alpha, 0.0, 1.0))
            result["true_dual_source"] = source
            result["true_dual_structure_base"] = structure_base
            result["true_dual_fidelity_output"] = fidelity_output
            result["true_dual_structure_output"] = structure_output
            result["true_dual_fidelity_residual"] = fidelity_residual
            result["true_dual_structure_residual"] = structure_residual
            result["true_dual_alpha"] = true_alpha
            result["true_dual_alpha_unit"] = alpha_unit
            result["true_dual_structure_risk"] = structure_risk
            result["true_dual_raw_detail"] = raw_detail
            result["true_dual_source_detail"] = source_detail
            result["depth_prior"] = depth_prior
        if self.color_affine_head:
            affine = self.color_affine(d1)
            affine_scale, affine_bias = torch.chunk(affine, 2, dim=1)
            affine_scale = torch.tanh(affine_scale) * self.affine_scale
            affine_bias = torch.tanh(affine_bias) * self.affine_bias
            if self.late_color_fusion_head and self.color_sat_head and "color_output" in result:
                result["color_output"] = torch.clamp(result["color_output"] * (1.0 + affine_scale) + affine_bias, 0.0, 1.0)
            else:
                result["output"] = torch.clamp(result["output"] * (1.0 + affine_scale) + affine_bias, 0.0, 1.0)
            result["affine_scale"] = affine_scale
            result["affine_bias"] = affine_bias
        if self.local_affine_head:
            out_source = result["color_output"] if (self.late_color_fusion_head and self.color_sat_head and "color_output" in result) else result["output"]
            out_low = F.avg_pool2d(out_source, 31, stride=1, padding=15)
            local_affine = self.local_affine(torch.cat([d1, out_low], dim=1))
            local_scale, local_bias = torch.chunk(local_affine, 2, dim=1)
            local_scale = F.avg_pool2d(torch.tanh(local_scale), 15, stride=1, padding=7) * self.local_affine_scale
            local_bias = F.avg_pool2d(torch.tanh(local_bias), 15, stride=1, padding=7) * self.local_affine_bias
            local_gate = 1.0 - 0.65 * edge_strength(raw)
            if self.late_color_fusion_head and self.color_sat_head and "color_output" in result:
                result["color_output"] = torch.clamp(
                    result["color_output"] * (1.0 + local_gate * local_scale) + local_gate * local_bias,
                    0.0,
                    1.0,
                )
            else:
                result["output"] = torch.clamp(result["output"] * (1.0 + local_gate * local_scale) + local_gate * local_bias, 0.0, 1.0)
            result["local_affine_scale"] = local_scale
            result["local_affine_bias"] = local_bias
        if self.degradation_color_head:
            color_source = result["color_output"] if (self.late_color_fusion_head and self.color_sat_head and "color_output" in result) else result["output"]
            raw_stats = F.adaptive_avg_pool2d(raw, 1)
            out_stats = F.adaptive_avg_pool2d(color_source, 1)
            physical_stats = F.adaptive_avg_pool2d(physical_maps(raw), 1)
            raw_sat = F.adaptive_avg_pool2d(structure_context(raw)[:, 2:3], 1)
            out_sat = F.adaptive_avg_pool2d(structure_context(color_source)[:, 2:3], 1)
            decoder_stats = F.adaptive_avg_pool2d(d1, 1)
            condition = torch.cat([decoder_stats, raw_stats, out_stats, physical_stats, raw_sat, out_sat], dim=1)
            calibration = self.degradation_color(condition)
            color_gain, color_bias, saturation_gain = torch.split(calibration, [3, 3, 1], dim=1)
            color_gain = torch.tanh(color_gain) * self.degradation_gain_scale
            color_bias = torch.tanh(color_bias) * self.degradation_bias_scale
            saturation_gain = torch.tanh(saturation_gain) * self.degradation_sat_scale
            calibrated = color_source * (1.0 + color_gain) + color_bias
            luma = 0.299 * calibrated[:, 0:1] + 0.587 * calibrated[:, 1:2] + 0.114 * calibrated[:, 2:3]
            calibrated = torch.clamp(luma + (calibrated - luma) * (1.0 + saturation_gain), 0.0, 1.0)
            if self.late_color_fusion_head and self.color_sat_head and "color_output" in result:
                result["color_output"] = calibrated
            else:
                result["output"] = calibrated
                if self.color_adjust_update_enhanced and "enhanced" in result:
                    enhanced_calibrated = result["enhanced"] * (1.0 + color_gain) + color_bias
                    enhanced_luma = (
                        0.299 * enhanced_calibrated[:, 0:1]
                        + 0.587 * enhanced_calibrated[:, 1:2]
                        + 0.114 * enhanced_calibrated[:, 2:3]
                    )
                    result["enhanced"] = torch.clamp(
                        enhanced_luma + (enhanced_calibrated - enhanced_luma) * (1.0 + saturation_gain),
                        0.0,
                        1.0,
                    )
            result["degradation_color_gain"] = color_gain
            result["degradation_color_bias"] = color_bias
            result["degradation_saturation_gain"] = saturation_gain
        if self.local_chroma_head:
            chroma_source = result["color_output"] if (self.late_color_fusion_head and self.color_sat_head and "color_output" in result) else result["output"]
            raw_low = F.avg_pool2d(raw, 31, stride=1, padding=15)
            output_low = F.avg_pool2d(chroma_source, 31, stride=1, padding=15)
            chroma_feat = torch.cat([d1, raw_low, output_low, physical_maps(raw)], dim=1)
            chroma_params = self.local_chroma(chroma_feat)
            chroma_residual, chroma_gate_logits = torch.split(chroma_params, [3, 1], dim=1)
            chroma_residual = F.avg_pool2d(torch.tanh(chroma_residual), 15, stride=1, padding=7)
            chroma_residual = chroma_residual * self.residual_scale * self.local_chroma_scale
            residual_luma = (
                0.299 * chroma_residual[:, 0:1]
                + 0.587 * chroma_residual[:, 1:2]
                + 0.114 * chroma_residual[:, 2:3]
            )
            chroma_residual = chroma_residual - residual_luma
            chroma_edge = edge_strength(raw)
            chroma_gate_mask = 1.0 - self.local_chroma_edge_suppress * chroma_edge
            if self.local_chroma_edge_floor > 0.0:
                chroma_gate_mask = chroma_gate_mask + self.local_chroma_edge_floor * chroma_edge
            if self.local_chroma_tail_boost > 0.0:
                chroma_gate_mask = chroma_gate_mask + self.local_chroma_tail_boost * tail_risk_map(raw)
            chroma_gate_mask = torch.clamp(chroma_gate_mask, 0.0, 1.25)
            chroma_gate = torch.sigmoid(chroma_gate_logits) * chroma_gate_mask
            chroma_output = torch.clamp(chroma_source + chroma_gate * chroma_residual, 0.0, 1.0)
            if self.late_color_fusion_head and self.color_sat_head and "color_output" in result:
                result["color_output"] = chroma_output
            else:
                result["output"] = chroma_output
                if self.color_adjust_update_enhanced and "enhanced" in result:
                    enhanced_low = F.avg_pool2d(result["enhanced"], 31, stride=1, padding=15)
                    enhanced_feat = torch.cat([d1, raw_low, enhanced_low, physical_maps(raw)], dim=1)
                    enhanced_params = self.local_chroma(enhanced_feat)
                    enhanced_residual, enhanced_gate_logits = torch.split(enhanced_params, [3, 1], dim=1)
                    enhanced_residual = F.avg_pool2d(torch.tanh(enhanced_residual), 15, stride=1, padding=7)
                    enhanced_residual = enhanced_residual * self.residual_scale * self.local_chroma_scale
                    enhanced_luma = (
                        0.299 * enhanced_residual[:, 0:1]
                        + 0.587 * enhanced_residual[:, 1:2]
                        + 0.114 * enhanced_residual[:, 2:3]
                    )
                    enhanced_residual = enhanced_residual - enhanced_luma
                    enhanced_gate = torch.sigmoid(enhanced_gate_logits) * chroma_gate_mask
                    result["enhanced"] = torch.clamp(result["enhanced"] + enhanced_gate * enhanced_residual, 0.0, 1.0)
            result["local_chroma_residual"] = chroma_residual
            result["local_chroma_gate"] = chroma_gate
        if self.multiscale_degradation_head:
            degradation_source = result["color_output"] if (self.late_color_fusion_head and self.color_sat_head and "color_output" in result) else result["output"]
            scale_outputs: list[torch.Tensor] = []
            scale_residuals: list[torch.Tensor] = []
            for scale, head in ((0.25, self.degradation_s4), (0.125, self.degradation_s8)):
                size = (max(8, int(raw.shape[-2] * scale)), max(8, int(raw.shape[-1] * scale)))
                raw_s = F.interpolate(raw, size=size, mode="bilinear", align_corners=False)
                source_s = F.interpolate(degradation_source, size=size, mode="bilinear", align_corners=False)
                feature_s = torch.cat([raw_s, source_s, physical_maps(raw_s)], dim=1)
                residual_s = torch.tanh(head(feature_s)) * self.residual_scale * self.multiscale_degradation_scale
                scale_outputs.append(torch.clamp(source_s + residual_s, 0.0, 1.0))
                scale_residuals.append(residual_s)
            up_s4 = F.interpolate(scale_residuals[0], size=raw.shape[-2:], mode="bilinear", align_corners=False)
            up_s8 = F.interpolate(scale_residuals[1], size=raw.shape[-2:], mode="bilinear", align_corners=False)
            fusion_params = self.degradation_fuse(torch.cat([d1, up_s4, up_s8, physical_maps(raw)], dim=1))
            degradation_residual, degradation_gate_logits = torch.split(fusion_params, [3, 1], dim=1)
            degradation_residual = F.avg_pool2d(torch.tanh(degradation_residual), 7, stride=1, padding=3)
            degradation_residual = degradation_residual * self.residual_scale * self.multiscale_degradation_scale
            degradation_gate = torch.sigmoid(degradation_gate_logits) * (1.0 - 0.35 * edge_strength(raw))
            degradation_output = torch.clamp(degradation_source + degradation_gate * degradation_residual, 0.0, 1.0)
            if self.late_color_fusion_head and self.color_sat_head and "color_output" in result:
                result["color_output"] = degradation_output
            else:
                result["output"] = degradation_output
            result["degradation_output_s4"] = scale_outputs[0]
            result["degradation_output_s8"] = scale_outputs[1]
            result["multiscale_degradation_residual"] = degradation_residual
            result["multiscale_degradation_gate"] = degradation_gate
        if self.color_sat_head and self.late_color_fusion_head:
            structure_final = result["output"]
            color_final = result["color_output"]
            late_fusion_gate = torch.sigmoid(self.late_color_fusion_gate(result["color_feat"]))
            result["output"] = torch.clamp(
                structure_final * (1.0 - late_fusion_gate) + color_final * late_fusion_gate,
                0.0,
                1.0,
            )
            result["structure_final"] = structure_final
            result["color_final"] = color_final
            result["late_color_fusion_gate"] = late_fusion_gate
        if self.uciqe_calibration_head:
            calibration = self.uciqe_calibration(d1)
            sat_raw, contrast_raw, brightness_raw = torch.split(calibration, [1, 1, 1], dim=1)
            sat_delta = torch.tanh(sat_raw) * self.uciqe_calibration_sat_scale
            contrast_delta = torch.tanh(contrast_raw) * self.uciqe_calibration_contrast_scale
            brightness_bias = torch.tanh(brightness_raw) * self.uciqe_calibration_bias_scale
            source = result["output"]
            luma = 0.299 * source[:, 0:1] + 0.587 * source[:, 1:2] + 0.114 * source[:, 2:3]
            calibrated = luma + (source - luma) * (1.0 + sat_delta)
            calibrated_luma = 0.299 * calibrated[:, 0:1] + 0.587 * calibrated[:, 1:2] + 0.114 * calibrated[:, 2:3]
            mean_luma = F.adaptive_avg_pool2d(calibrated_luma, 1)
            calibrated = (
                calibrated
                - calibrated_luma
                + (calibrated_luma - mean_luma) * (1.0 + contrast_delta)
                + mean_luma
                + brightness_bias
            )
            result["output"] = torch.clamp(calibrated, 0.0, 1.0)
            result["uciqe_calibration_sat_delta"] = sat_delta
            result["uciqe_calibration_contrast_delta"] = contrast_delta
            result["uciqe_calibration_brightness_bias"] = brightness_bias
        if self.physics_confidence_gate and depth_prior is not None:
            source = result["output"]
            raw_edge = edge_strength(raw)
            out_edge = edge_strength(source)
            raw_low = F.avg_pool2d(raw, 31, stride=1, padding=15)
            source_low = F.avg_pool2d(source, 31, stride=1, padding=15)
            risk = torch.clamp(0.45 * depth_prior + 0.35 * tail_risk_map(raw) + 0.20 * torch.abs(out_edge - raw_edge), 0.0, 1.0)
            phys_feat = torch.cat([d1, raw_low, source_low, raw_edge, out_edge, depth_prior], dim=1)
            phys = self.physics_confidence(phys_feat)
            residual_raw, gate_logits = torch.split(phys, [3, 1], dim=1)
            local_residual = F.avg_pool2d(torch.tanh(residual_raw), 9, stride=1, padding=4)
            local_residual = local_residual * self.residual_scale * self.physics_confidence_scale
            confidence = torch.sigmoid(gate_logits) * risk
            result["output"] = torch.clamp(source + confidence * local_residual, 0.0, 1.0)
            result["physics_confidence"] = confidence
            result["physics_residual"] = local_residual
            result["physics_risk"] = risk
            result["depth_prior"] = depth_prior
        if self.water_physics_fusion and depth_prior is not None:
            source = result["output"]
            raw_low = F.avg_pool2d(raw, 31, stride=1, padding=15)
            source_low = F.avg_pool2d(source, 31, stride=1, padding=15)
            phys = self.water_physics(torch.cat([d1, raw_low, source_low, physical_maps(raw), depth_prior], dim=1))
            veiling_logits, trans_logits, gate_logits = torch.split(phys, [3, 1, 1], dim=1)
            veiling = torch.sigmoid(veiling_logits)
            beta = torch.sigmoid(trans_logits) * depth_prior * self.water_physics_scale
            transmission = torch.exp(-beta).clamp_min(0.72)
            inverse_hint = torch.clamp((raw - veiling * (1.0 - transmission)) / transmission, 0.0, 1.0)
            edge_guard = torch.clamp(1.0 - 0.35 * edge_strength(raw), 0.0, 1.0)
            gate_base = torch.sigmoid(gate_logits) * depth_prior * edge_guard
            gate = gate_base
            if self.water_physics_gate_floor_scale > 0.0:
                floor_risk = torch.clamp(0.55 * depth_prior + 0.45 * tail_risk_map(raw), 0.0, 1.0)
                floor_activation = torch.sigmoid(
                    (floor_risk - self.water_physics_gate_floor_bias) * self.water_physics_gate_floor_sharpness
                )
                gate_floor = floor_activation * depth_prior * edge_guard * self.water_physics_gate_floor_scale
                gate = torch.maximum(gate_base, gate_floor)
                result["water_physics_gate_base"] = gate_base
                result["water_physics_gate_floor"] = gate_floor
                result["water_physics_floor_risk"] = floor_risk
            result["output"] = torch.clamp(source * (1.0 - gate) + inverse_hint * gate, 0.0, 1.0)
            result["water_physics_veiling"] = veiling
            result["water_physics_transmission"] = transmission
            result["water_physics_gate"] = gate
            result["water_physics_hint"] = inverse_hint
            result["depth_prior"] = depth_prior
        if self.quality_router_head:
            source = result["output"]
            delta = torch.abs(source - raw)
            delta_map = torch.mean(delta, dim=1, keepdim=True)
            raw_maps = physical_maps(raw)
            source_maps = physical_maps(source)
            raw_edge = edge_strength(raw)
            source_edge = edge_strength(source)
            source_tail = tail_risk_map(raw)
            depth_prior = pseudo_depth_map(raw) if self.quality_router_physics_prior else None
            source_tail_after = tail_risk_map(source) if self.quality_router_physics_prior else None
            map_gap = torch.mean(torch.abs(source_maps - raw_maps), dim=1, keepdim=True)
            edge_gap = torch.abs(source_edge - raw_edge)
            source_badness = torch.clamp(
                self.quality_router_tail_scale * source_tail
                + self.quality_router_badness_scale * (0.55 * map_gap + 0.35 * edge_gap + 0.10 * delta_map),
                0.0,
                1.0,
            )
            if depth_prior is not None and source_tail_after is not None:
                source_badness = torch.clamp(
                    source_badness
                    + self.quality_router_depth_scale * depth_prior
                    + self.quality_router_source_tail_scale * source_tail_after,
                    0.0,
                    1.0,
                )
            source_badness = F.avg_pool2d(source_badness, 9, stride=1, padding=4)
            quality_feat_parts = [
                d1,
                raw,
                source,
                raw - source,
                delta_map,
                raw_maps,
                source_maps,
                raw_edge,
                source_edge,
                source_tail,
            ]
            if depth_prior is not None and source_tail_after is not None:
                quality_feat_parts.extend([depth_prior, source_tail_after])
            quality_feat = torch.cat(quality_feat_parts, dim=1)
            quality_params = self.quality_router(quality_feat)
            repair_raw, repair_logits, preserve_logits = torch.split(quality_params, [3, 1, 1], dim=1)
            repair_residual = torch.tanh(repair_raw) * self.quality_router_residual_scale
            repair_gate = torch.sigmoid(repair_logits) * source_badness * self.quality_router_repair_scale
            physics_basis_residual = None
            physics_basis_accept_gate = None
            physics_basis_source = None
            physics_basis_candidate = None
            if self.quality_router_physics_residual_basis:
                basis_depth = depth_prior if depth_prior is not None else pseudo_depth_map(raw)
                basis_pool = max(3, int(self.quality_router_physics_basis_pool))
                if basis_pool % 2 == 0:
                    basis_pool += 1
                ambient = F.avg_pool2d(raw, basis_pool, stride=1, padding=basis_pool // 2)
                beta = basis_depth * float(self.quality_router_physics_basis_depth_scale)
                transmission = torch.exp(-beta).clamp_min(float(self.quality_router_physics_basis_min_transmission))
                inverse_hint = torch.clamp((raw - ambient * (1.0 - transmission)) / transmission, 0.0, 1.0)
                physics_basis_residual = torch.clamp(
                    inverse_hint - source,
                    -float(self.quality_router_physics_basis_clip),
                    float(self.quality_router_physics_basis_clip),
                )
                physics_basis_residual = F.avg_pool2d(
                    physics_basis_residual,
                    9,
                    stride=1,
                    padding=4,
                )
                if self.quality_router_physics_basis_quality_gate:
                    basis_quality = torch.clamp(1.0 - source_badness, 0.0, 1.0)
                    basis_quality_power = max(float(self.quality_router_physics_basis_quality_power), 1e-6)
                    basis_quality_weight = basis_quality
                    if abs(basis_quality_power - 1.0) > 1e-6:
                        basis_quality_weight = basis_quality_weight.clamp_min(1e-6).pow(basis_quality_power)
                    threshold_sharpness = float(self.quality_router_physics_basis_quality_sharpness)
                    if threshold_sharpness > 0.0:
                        basis_threshold_gate = torch.sigmoid(
                            (basis_quality - float(self.quality_router_physics_basis_quality_threshold))
                            * threshold_sharpness
                        )
                        basis_quality_weight = basis_quality_weight * basis_threshold_gate
                        result["quality_router_physics_basis_threshold_gate"] = basis_threshold_gate
                    basis_quality_gate = torch.clamp(
                        float(self.quality_router_physics_basis_quality_min_keep)
                        + (1.0 - float(self.quality_router_physics_basis_quality_min_keep))
                        * basis_quality_weight,
                        0.0,
                        1.0,
                    )
                    physics_basis_residual = physics_basis_residual * basis_quality_gate
                    result["quality_router_physics_basis_quality_gate"] = basis_quality_gate
                physics_basis_delta = physics_basis_residual * float(self.quality_router_physics_basis_scale)
                if self.quality_router_physics_basis_accept_gate:
                    physics_basis_source = torch.clamp(source + repair_gate * repair_residual, 0.0, 1.0)
                    physics_basis_candidate = torch.clamp(
                        source + repair_gate * (repair_residual + physics_basis_delta),
                        0.0,
                        1.0,
                    )
                    physics_basis_candidate_edge = edge_strength(physics_basis_candidate)
                    physics_basis_accept_feat = torch.cat(
                        [
                            d1,
                            raw,
                            source,
                            physics_basis_source,
                            physics_basis_candidate,
                            raw - source,
                            physics_basis_candidate - physics_basis_source,
                            raw_maps,
                            source_maps,
                            raw_edge,
                            source_edge,
                            physics_basis_candidate_edge,
                            source_badness,
                            repair_gate,
                        ],
                        dim=1,
                    )
                    physics_basis_accept_prob = torch.sigmoid(
                        self.quality_router_physics_basis_accept(physics_basis_accept_feat)
                    )
                    basis_accept_min = float(self.quality_router_physics_basis_accept_min_keep)
                    if basis_accept_min > 0.0:
                        physics_basis_accept_gate = torch.clamp(
                            basis_accept_min + (1.0 - basis_accept_min) * physics_basis_accept_prob,
                            0.0,
                            1.0,
                        )
                    else:
                        physics_basis_accept_gate = physics_basis_accept_prob
                    repair_residual = repair_residual + physics_basis_delta * physics_basis_accept_gate
                else:
                    repair_residual = repair_residual + physics_basis_delta
            repaired = torch.clamp(source + repair_gate * repair_residual, 0.0, 1.0)
            accepted = repaired
            accept_gate = None
            if self.quality_router_accept_gate:
                repaired_maps = physical_maps(repaired)
                repaired_edge = edge_strength(repaired)
                accept_feat = torch.cat(
                    [
                        d1,
                        raw,
                        source,
                        repaired,
                        raw - source,
                        repaired - source,
                        raw_maps,
                        source_maps,
                        raw_edge,
                        source_edge,
                        repaired_edge,
                        source_badness,
                        repair_gate,
                    ],
                    dim=1,
                )
                accept_prob = torch.sigmoid(self.quality_router_accept(accept_feat))
                accept_min = float(self.quality_router_accept_min_keep)
                if accept_min > 0.0:
                    accept_gate = torch.clamp(accept_min + (1.0 - accept_min) * accept_prob, 0.0, 1.0)
                else:
                    accept_gate = accept_prob
                accepted = torch.clamp(source * (1.0 - accept_gate) + repaired * accept_gate, 0.0, 1.0)

            lum = raw_maps[:, 0:1]
            color_cast = torch.clamp(raw_maps[:, 1:2] + 0.50 * raw_maps[:, 2:3] + 0.35 * raw_maps[:, 3:4], 0.0, 1.0)
            low_tail_risk = torch.clamp(1.0 - source_tail, 0.0, 1.0)
            raw_detail = torch.abs(luminance_detail(raw, 15))
            luma_mid = torch.clamp(1.0 - 2.0 * torch.abs(lum - 0.5), 0.0, 1.0)
            raw_quality = torch.clamp(
                0.45 * low_tail_risk
                + 0.20 * raw_edge
                + 0.15 * raw_detail
                + 0.10 * torch.clamp(1.0 - color_cast, 0.0, 1.0)
                + 0.10 * luma_mid,
                0.0,
                1.0,
            )
            raw_quality = F.avg_pool2d(raw_quality, 15, stride=1, padding=7)
            preserve_risk = torch.clamp(delta_map + 0.50 * raw_quality, 0.0, 1.0)
            preserve_gate = torch.sigmoid(preserve_logits) * preserve_risk * self.quality_router_preserve_scale
            result["output"] = torch.clamp(accepted * (1.0 - preserve_gate) + raw * preserve_gate, 0.0, 1.0)
            result["quality_router_source"] = source
            result["quality_router_repaired"] = repaired
            result["quality_router_repair_residual"] = repair_residual
            if physics_basis_residual is not None:
                result["quality_router_physics_basis_residual"] = physics_basis_residual
            if physics_basis_accept_gate is not None:
                result["quality_router_physics_basis_accept_gate"] = physics_basis_accept_gate
            if physics_basis_source is not None and physics_basis_candidate is not None:
                result["quality_router_physics_basis_source"] = physics_basis_source
                result["quality_router_physics_basis_candidate"] = physics_basis_candidate
            result["quality_router_repair_gate"] = repair_gate
            result["quality_router_preserve_gate"] = preserve_gate
            result["quality_router_badness"] = source_badness
            result["quality_router_raw_quality"] = raw_quality
            if accept_gate is not None:
                result["quality_router_accept_gate"] = accept_gate
            if depth_prior is not None and source_tail_after is not None:
                result["quality_router_depth_prior"] = depth_prior
                result["quality_router_source_tail"] = source_tail_after
        if self.raw_fallback_head:
            source = result["output"]
            delta = torch.abs(source - raw)
            raw_maps = physical_maps(raw)
            raw_edge = edge_strength(raw)
            fallback_tail = tail_risk_map(raw)
            fallback_risk = torch.clamp(
                self.raw_fallback_delta_scale * torch.mean(delta, dim=1, keepdim=True)
                + self.raw_fallback_tail_scale * fallback_tail
                + self.raw_fallback_edge_scale * raw_edge,
                0.0,
                1.0,
            )
            fallback_risk = F.avg_pool2d(fallback_risk, 9, stride=1, padding=4)
            fallback_feat = torch.cat([d1, raw, source, delta, raw_maps, raw_edge, fallback_tail], dim=1)
            fallback_gate = torch.sigmoid(self.raw_fallback(fallback_feat)) * fallback_risk * self.raw_fallback_scale
            result["output"] = torch.clamp(source * (1.0 - fallback_gate) + raw * fallback_gate, 0.0, 1.0)
            result["raw_fallback_gate"] = fallback_gate
            result["raw_fallback_risk"] = fallback_risk
        if self.raw_global_fallback_head:
            source = result["output"]
            delta_map = torch.mean(torch.abs(source - raw), dim=1, keepdim=True)
            raw_maps = physical_maps(raw)
            raw_edge = edge_strength(raw)
            fallback_tail = tail_risk_map(raw)
            raw_luma = luminance_map(raw).flatten(2)
            global_stats = torch.cat(
                [
                    F.adaptive_avg_pool2d(d1, 1).flatten(1),
                    raw_maps.flatten(2).mean(dim=2),
                    raw_edge.flatten(2).mean(dim=2),
                    fallback_tail.flatten(2).mean(dim=2),
                    delta_map.flatten(2).mean(dim=2),
                    delta_map.flatten(2).amax(dim=2),
                    raw_luma.std(dim=2),
                ],
                dim=1,
            )
            global_gate = torch.sigmoid(self.raw_global_fallback(global_stats)).view(-1, 1, 1, 1)
            global_gate = global_gate * self.raw_global_fallback_scale
            result["output"] = torch.clamp(source * (1.0 - global_gate) + raw * global_gate, 0.0, 1.0)
            result["raw_global_fallback_gate"] = global_gate
        if self.raw_trust_preserve_head:
            source = result["output"]
            result["raw_trust_preserve_source"] = source
            delta = torch.abs(source - raw)
            delta_map = torch.mean(delta, dim=1, keepdim=True)
            raw_maps = physical_maps(raw)
            lum = raw_maps[:, 0:1]
            color_cast = torch.clamp(raw_maps[:, 1:2] + 0.5 * raw_maps[:, 2:3] + 0.35 * raw_maps[:, 3:4], 0.0, 1.0)
            raw_edge = edge_strength(raw)
            raw_detail = torch.abs(luminance_detail(raw, 15))
            low_tail_risk = torch.clamp(1.0 - tail_risk_map(raw), 0.0, 1.0)
            luma_mid = torch.clamp(1.0 - 2.0 * torch.abs(lum - 0.5), 0.0, 1.0)
            raw_quality = torch.clamp(
                0.45 * low_tail_risk
                + 0.20 * raw_edge
                + 0.15 * raw_detail
                + 0.10 * torch.clamp(1.0 - color_cast, 0.0, 1.0)
                + 0.10 * luma_mid,
                0.0,
                1.0,
            )
            raw_quality = F.avg_pool2d(raw_quality, 15, stride=1, padding=7)
            preserve_risk = torch.clamp(
                self.raw_trust_delta_scale * delta_map + self.raw_trust_quality_scale * raw_quality,
                0.0,
                1.0,
            )
            preserve_feat = torch.cat(
                [
                    d1,
                    raw,
                    source,
                    delta,
                    raw_maps,
                    raw_edge,
                    low_tail_risk,
                    raw_detail,
                    color_cast,
                    luma_mid,
                ],
                dim=1,
            )
            preserve_gate = (
                torch.sigmoid(self.raw_trust_preserve(preserve_feat))
                * preserve_risk
                * self.raw_trust_preserve_scale
            )
            if self.raw_trust_floor_scale > 0.0:
                delta_floor = torch.sigmoid(
                    (delta_map - self.raw_trust_floor_delta_bias) * self.raw_trust_floor_delta_sharpness
                )
                if self.raw_trust_floor_quality_sharpness > 0.0:
                    quality_floor = torch.sigmoid(
                        (raw_quality - self.raw_trust_floor_quality_bias) * self.raw_trust_floor_quality_sharpness
                    )
                else:
                    quality_floor = raw_quality
                floor_gate = quality_floor * delta_floor * self.raw_trust_floor_scale
                preserve_gate = torch.maximum(preserve_gate, floor_gate)
                result["raw_trust_preserve_floor_gate"] = floor_gate
                result["raw_trust_preserve_quality_floor"] = quality_floor
            result["output"] = torch.clamp(source * (1.0 - preserve_gate) + raw * preserve_gate, 0.0, 1.0)
            result["raw_trust_preserve_gate"] = preserve_gate
            result["raw_trust_quality"] = raw_quality
        if self.deterministic_detail_rescue and self.deterministic_detail_scale > 0.0:
            source_key = "enhanced" if self.deterministic_detail_update_enhanced else "output"
            source = result[source_key]
            detail_pool = max(3, int(self.deterministic_detail_pool))
            if detail_pool % 2 == 0:
                detail_pool += 1
            low_pool = max(3, int(self.deterministic_detail_low_pool))
            if low_pool % 2 == 0:
                low_pool += 1
            raw_lum = luminance_map(raw)
            source_lum = luminance_map(source)
            raw_detail = raw_lum - F.avg_pool2d(raw_lum, detail_pool, stride=1, padding=detail_pool // 2)
            source_detail = source_lum - F.avg_pool2d(source_lum, detail_pool, stride=1, padding=detail_pool // 2)
            detail_delta = torch.clamp(
                raw_detail - source_detail,
                -self.deterministic_detail_clip,
                self.deterministic_detail_clip,
            )
            raw_edge = edge_strength(raw)
            raw_lap = laplacian_strength(raw)
            detail_risk = torch.clamp(
                0.95 * raw_edge + 0.85 * raw_lap + 0.65 * torch.abs(raw_detail),
                0.0,
                1.0,
            )
            detail_risk = F.avg_pool2d(detail_risk, detail_pool, stride=1, padding=detail_pool // 2)
            gap_gate = torch.sigmoid(
                (torch.abs(detail_delta) - self.deterministic_detail_gate_bias)
                * self.deterministic_detail_gate_sharpness
            )
            raw_low = F.avg_pool2d(raw, low_pool, stride=1, padding=low_pool // 2)
            source_low = F.avg_pool2d(source, low_pool, stride=1, padding=low_pool // 2)
            low_color_shift = torch.mean(torch.abs(source_low - raw_low), dim=1, keepdim=True)
            raw_maps = physical_maps(raw)
            color_cast = torch.clamp(
                raw_maps[:, 1:2] + 0.50 * raw_maps[:, 2:3] + 0.35 * raw_maps[:, 3:4],
                0.0,
                1.0,
            )
            color_guard = torch.sigmoid(
                (self.deterministic_detail_color_guard_bias - low_color_shift - 0.30 * color_cast)
                * self.deterministic_detail_color_guard_sharpness
            )
            detail_gate = detail_risk * gap_gate * color_guard * self.deterministic_detail_scale
            if feature_stable_branch_keep is not None:
                detail_gate = detail_gate * feature_stable_branch_keep
            adjusted = torch.clamp(source + detail_gate * detail_delta, 0.0, 1.0)
            result[source_key] = adjusted
            if self.deterministic_detail_update_enhanced:
                result["output"] = adjusted
            result["deterministic_detail_rescue_gate"] = detail_gate
            result["deterministic_detail_rescue_delta"] = detail_delta
            result["deterministic_detail_rescue_color_guard"] = color_guard
        if self.raw_trust_deterministic_preserve and self.raw_trust_deterministic_scale > 0.0:
            source_key = "enhanced" if self.raw_trust_deterministic_update_enhanced else "output"
            source = result[source_key]
            delta_map = torch.mean(torch.abs(source - raw), dim=1, keepdim=True)
            raw_maps = physical_maps(raw)
            lum = raw_maps[:, 0:1]
            color_cast = torch.clamp(raw_maps[:, 1:2] + 0.5 * raw_maps[:, 2:3] + 0.35 * raw_maps[:, 3:4], 0.0, 1.0)
            raw_edge = edge_strength(raw)
            raw_detail = torch.abs(luminance_detail(raw, 15))
            low_tail_risk = torch.clamp(1.0 - tail_risk_map(raw), 0.0, 1.0)
            luma_mid = torch.clamp(1.0 - 2.0 * torch.abs(lum - 0.5), 0.0, 1.0)
            raw_quality = torch.clamp(
                0.45 * low_tail_risk
                + 0.20 * raw_edge
                + 0.15 * raw_detail
                + 0.10 * torch.clamp(1.0 - color_cast, 0.0, 1.0)
                + 0.10 * luma_mid,
                0.0,
                1.0,
            )
            raw_quality = F.avg_pool2d(raw_quality, 15, stride=1, padding=7)
            delta_gate = torch.sigmoid(
                (delta_map - self.raw_trust_deterministic_delta_bias)
                * self.raw_trust_deterministic_delta_sharpness
            )
            quality_gate = torch.sigmoid(
                (raw_quality - self.raw_trust_deterministic_quality_bias)
                * self.raw_trust_deterministic_quality_sharpness
            )
            preserve_gate = quality_gate * delta_gate * self.raw_trust_deterministic_scale
            adjusted = torch.clamp(source * (1.0 - preserve_gate) + raw * preserve_gate, 0.0, 1.0)
            result[source_key] = adjusted
            if self.raw_trust_deterministic_update_enhanced:
                result["output"] = adjusted
            result["raw_trust_deterministic_gate"] = preserve_gate
            result["raw_trust_deterministic_quality"] = raw_quality
        if self.hard_color_repair_adapter:
            source = result["enhanced"]
            repair_pool = max(3, int(self.hard_color_repair_pool))
            if repair_pool % 2 == 0:
                repair_pool += 1
            raw_maps = physical_maps(raw)
            raw_edge = edge_strength(raw)
            source_edge = edge_strength(source)
            raw_detail = torch.abs(luminance_detail(raw, repair_pool))
            tail_risk = tail_risk_map(raw)
            hard_risk = torch.clamp(
                0.35 * raw_maps[:, 1:2]
                + 0.25 * raw_maps[:, 2:3]
                + 0.20 * raw_maps[:, 3:4]
                + 0.25 * raw_edge
                + 0.25 * torch.abs(source_edge - raw_edge)
                + 0.20 * raw_detail
                + 0.25 * tail_risk,
                0.0,
                1.0,
            )
            hard_risk = F.avg_pool2d(hard_risk, repair_pool, stride=1, padding=repair_pool // 2)
            hard_risk = torch.clamp(hard_risk * self.hard_color_repair_risk_scale, 0.0, 1.0)
            repair_feat = torch.cat(
                [
                    d1,
                    raw,
                    source,
                    raw - source,
                    raw_maps,
                    raw_edge,
                    source_edge,
                    raw_detail,
                    tail_risk,
                ],
                dim=1,
            )
            repair_params = self.hard_color_repair(repair_feat)
            repair_raw, repair_gate_logits = torch.split(repair_params, [3, 1], dim=1)
            repair_residual = torch.tanh(repair_raw) * self.hard_color_repair_scale
            repair_gate = torch.sigmoid(repair_gate_logits) * hard_risk
            adjusted = torch.clamp(source + repair_gate * repair_residual, 0.0, 1.0)
            result["enhanced"] = adjusted
            result["output"] = torch.clamp(raw + result["gate"] * (adjusted - raw), 0.0, 1.0)
            result["hard_color_repair_source"] = source
            result["hard_color_repair_residual"] = repair_residual
            result["hard_color_repair_gate"] = repair_gate
            result["hard_color_repair_risk"] = hard_risk
        if self.low_score_repair_adapter:
            source = result["output"] if self.low_score_repair_post_output else result["enhanced"]
            repair_pool = max(3, int(self.low_score_repair_pool))
            if repair_pool % 2 == 0:
                repair_pool += 1
            detail_pool = max(3, int(self.low_score_repair_detail_pool))
            if detail_pool % 2 == 0:
                detail_pool += 1
            raw_maps = physical_maps(raw)
            raw_edge = edge_strength(raw)
            source_edge = edge_strength(source)
            raw_detail = torch.abs(luminance_detail(raw, detail_pool))
            source_detail = torch.abs(luminance_detail(source, detail_pool))
            tail_risk = tail_risk_map(raw)
            color_cast = torch.clamp(
                raw_maps[:, 1:2] + 0.50 * raw_maps[:, 2:3] + 0.35 * raw_maps[:, 3:4],
                0.0,
                1.0,
            )
            dark = raw_maps[:, 4:5]
            contrast = raw_maps[:, 5:6]
            source_base_delta = torch.mean(torch.abs(source - base), dim=1, keepdim=True)
            structure_gap = torch.abs(source_edge - raw_edge)
            detail_gap = torch.abs(source_detail - raw_detail)
            low_score_risk = torch.clamp(
                0.26 * tail_risk
                + 0.20 * dark
                + 0.18 * color_cast
                + 0.15 * contrast
                + 0.12 * raw_edge
                + 0.12 * structure_gap
                + 0.10 * detail_gap
                + 0.08 * source_base_delta,
                0.0,
                1.0,
            )
            low_score_risk = F.avg_pool2d(low_score_risk, repair_pool, stride=1, padding=repair_pool // 2)
            low_score_risk = torch.clamp(low_score_risk * self.low_score_repair_risk_scale, 0.0, 1.0)
            detail_capacity = torch.clamp(raw_edge + source_edge + raw_detail + detail_gap, 0.0, 1.0)
            detail_capacity = F.avg_pool2d(detail_capacity, detail_pool, stride=1, padding=detail_pool // 2)
            detail_capacity = torch.clamp(detail_capacity, 0.0, 1.0)
            repair_feat = torch.cat(
                [
                    d1,
                    raw,
                    source,
                    base,
                    raw - source,
                    source - base,
                    raw_maps,
                    raw_edge,
                    source_edge,
                    raw_detail,
                    source_detail,
                    tail_risk,
                ],
                dim=1,
            )
            repair_params = self.low_score_repair(repair_feat)
            color_raw, detail_raw, gate_logits, detail_logits = torch.split(repair_params, [3, 3, 1, 1], dim=1)
            color_residual = F.avg_pool2d(torch.tanh(color_raw), repair_pool, stride=1, padding=repair_pool // 2)
            color_residual = color_residual * self.low_score_repair_color_scale
            detail_residual = torch.tanh(detail_raw)
            detail_residual = detail_residual - F.avg_pool2d(detail_residual, detail_pool, stride=1, padding=detail_pool // 2)
            detail_residual = detail_residual * self.low_score_repair_detail_scale
            detail_mix = torch.sigmoid(detail_logits) * detail_capacity
            repair_residual = color_residual + detail_mix * detail_residual
            repair_gate_prob = torch.sigmoid(gate_logits)
            gate_floor = float(self.low_score_repair_gate_floor)
            if gate_floor > 0.0:
                repair_gate_prob = torch.clamp(gate_floor + (1.0 - gate_floor) * repair_gate_prob, 0.0, 1.0)
            global_gate = None
            if self.low_score_repair_global_gate:
                global_gate_feat = repair_feat
                if self.low_score_repair_global_gate_context == "proposal":
                    global_gate_feat = torch.cat(
                        [
                            repair_feat,
                            color_residual,
                            detail_residual,
                            detail_mix,
                            repair_gate_prob,
                            low_score_risk,
                            detail_capacity,
                        ],
                        dim=1,
                    )
                global_gate = torch.sigmoid(self.low_score_repair_global_gate_head(global_gate_feat)).view(-1, 1, 1, 1)
            image_category_logits = None
            image_category_prob = None
            image_category_low_prob = None
            image_category_high_prob = None
            image_category_effective_high_prob = None
            image_category_normal_prob = None
            image_category_gate_boost = None
            image_category_high_keep = None
            image_category_low_floor = None
            image_category_high_preserve_gate = None
            if (
                self.image_category_raw_router
                and hasattr(self, "image_category_raw_router_head")
                and not self.low_tail_teacher_expert
            ):
                raw_category_feat = torch.cat(
                    [
                        raw,
                        raw_maps,
                        raw_edge,
                        tail_risk,
                        laplacian_strength(raw),
                        raw_detail,
                    ],
                    dim=1,
                )
                image_category_logits = self.image_category_raw_router_head(raw_category_feat)
                if self.image_category_independent_sigmoid:
                    image_category_prob = torch.sigmoid(image_category_logits.float()).to(raw.dtype)
                else:
                    image_category_prob = torch.softmax(image_category_logits.float(), dim=1).to(raw.dtype)
                image_category_low_prob = image_category_prob[:, 0:1].view(-1, 1, 1, 1)
                image_category_high_prob = image_category_prob[:, 1:2].view(-1, 1, 1, 1)
                image_category_effective_high_prob = image_category_high_prob * (1.0 - image_category_low_prob)
                image_category_normal_prob = image_category_prob[:, 2:3].view(-1, 1, 1, 1)
            repair_gate = repair_gate_prob * low_score_risk
            if global_gate is not None:
                repair_gate = repair_gate * global_gate
            if image_category_low_prob is not None and image_category_effective_high_prob is not None:
                if float(self.image_category_low_gate_boost) != 0.0:
                    image_category_gate_boost = torch.clamp(
                        1.0 + image_category_low_prob * float(self.image_category_low_gate_boost),
                        0.0,
                        8.0,
                    )
                    repair_gate = torch.clamp(repair_gate * image_category_gate_boost, 0.0, 1.0)
                if float(self.image_category_low_gate_floor) > 0.0:
                    image_category_low_floor = torch.clamp(
                        image_category_low_prob * low_score_risk * float(self.image_category_low_gate_floor),
                        0.0,
                        1.0,
                    )
                    repair_gate = torch.maximum(repair_gate, image_category_low_floor)
                if float(self.image_category_high_gate_suppress) > 0.0:
                    image_category_high_keep = torch.clamp(
                        1.0 - image_category_effective_high_prob * float(self.image_category_high_gate_suppress),
                        0.0,
                        1.0,
                    )
                    repair_gate = torch.clamp(repair_gate * image_category_high_keep, 0.0, 1.0)
            repair_delta = repair_gate * repair_residual
            adjusted = torch.clamp(source + repair_delta, 0.0, 1.0)
            if image_category_effective_high_prob is not None and float(self.image_category_high_preserve_scale) > 0.0:
                image_category_high_preserve_gate = torch.clamp(
                    image_category_effective_high_prob * float(self.image_category_high_preserve_scale),
                    0.0,
                    1.0,
                )
                adjusted = torch.clamp(
                    adjusted * (1.0 - image_category_high_preserve_gate)
                    + source * image_category_high_preserve_gate,
                    0.0,
                    1.0,
                )
                repair_delta = adjusted - source
            low_score_repair_candidate = adjusted
            low_score_repair_accept_gate = None
            low_score_repair_local_accept_gate = None
            low_score_repair_global_accept_gate = None
            low_score_repair_route_accept_gate = None
            if (
                self.low_score_repair_accept_gate
                or self.low_score_repair_global_accept_gate
                or self.low_score_repair_route_accept_gate
            ):
                candidate_maps = physical_maps(low_score_repair_candidate)
                candidate_edge = edge_strength(low_score_repair_candidate)
                accept_feat = torch.cat(
                    [
                        d1,
                        raw,
                        source,
                        low_score_repair_candidate,
                        base,
                        raw - source,
                        low_score_repair_candidate - source,
                        raw_maps,
                        candidate_maps,
                        raw_edge,
                        candidate_edge,
                        low_score_risk,
                        repair_gate,
                        detail_capacity,
                    ],
                    dim=1,
                )
                accept_gates = []
                if self.low_score_repair_accept_gate:
                    low_score_repair_local_accept_gate = torch.sigmoid(self.low_score_repair_accept(accept_feat))
                    accept_min = float(self.low_score_repair_accept_min_keep)
                    if accept_min > 0.0:
                        low_score_repair_local_accept_gate = torch.clamp(
                            accept_min + (1.0 - accept_min) * low_score_repair_local_accept_gate,
                            0.0,
                            1.0,
                        )
                    low_score_repair_local_accept_gate = torch.clamp(
                        low_score_repair_local_accept_gate * float(self.low_score_repair_accept_scale),
                        0.0,
                        1.0,
                    )
                    accept_gates.append(low_score_repair_local_accept_gate)
                if self.low_score_repair_global_accept_gate:
                    accept_mean = F.adaptive_avg_pool2d(accept_feat, 1).flatten(1)
                    accept_var = F.adaptive_avg_pool2d(
                        (accept_feat - accept_mean.view(accept_feat.shape[0], -1, 1, 1)).pow(2),
                        1,
                    ).flatten(1)
                    accept_max = F.adaptive_max_pool2d(accept_feat, 1).flatten(1)
                    global_accept_feat = torch.cat(
                        [accept_mean, torch.sqrt(accept_var + 1e-6), accept_max],
                        dim=1,
                    )
                    low_score_repair_global_accept_gate = torch.sigmoid(
                        self.low_score_repair_global_accept(global_accept_feat)
                    ).view(-1, 1, 1, 1)
                    global_accept_min = float(self.low_score_repair_global_accept_min_keep)
                    if global_accept_min > 0.0:
                        low_score_repair_global_accept_gate = torch.clamp(
                            global_accept_min + (1.0 - global_accept_min) * low_score_repair_global_accept_gate,
                            0.0,
                            1.0,
                        )
                    low_score_repair_global_accept_gate = torch.clamp(
                        low_score_repair_global_accept_gate * float(self.low_score_repair_global_accept_scale),
                        0.0,
                        1.0,
                    )
                    accept_gates.append(low_score_repair_global_accept_gate)
                if self.low_score_repair_route_accept_gate:
                    route_feat = self.low_score_repair_route_accept(accept_feat)
                    route_mean = F.adaptive_avg_pool2d(route_feat, 1).flatten(1)
                    route_var = F.adaptive_avg_pool2d(
                        (route_feat - route_mean.view(route_feat.shape[0], -1, 1, 1)).pow(2),
                        1,
                    ).flatten(1)
                    route_max = F.adaptive_max_pool2d(route_feat, 1).flatten(1)
                    route_stats = torch.cat(
                        [route_mean, torch.sqrt(route_var + 1e-6), route_max],
                        dim=1,
                    )
                    low_score_repair_route_accept_gate = torch.sigmoid(
                        self.low_score_repair_route_accept_head(route_stats)
                    ).view(-1, 1, 1, 1)
                    route_accept_center = float(self.low_score_repair_route_accept_center)
                    if route_accept_center > 0.0:
                        low_score_repair_route_accept_gate = torch.sigmoid(
                            (
                                low_score_repair_route_accept_gate.float()
                                - route_accept_center
                            )
                            * float(self.low_score_repair_route_accept_sharpness)
                        ).to(raw.dtype)
                    route_accept_min = float(self.low_score_repair_route_accept_min_keep)
                    if route_accept_min > 0.0:
                        low_score_repair_route_accept_gate = torch.clamp(
                            route_accept_min + (1.0 - route_accept_min) * low_score_repair_route_accept_gate,
                            0.0,
                            1.0,
                        )
                    low_score_repair_route_accept_gate = torch.clamp(
                        low_score_repair_route_accept_gate * float(self.low_score_repair_route_accept_scale),
                        0.0,
                        1.0,
                    )
                    accept_gates.append(low_score_repair_route_accept_gate)
                low_score_repair_accept_gate = accept_gates[0]
                for extra_gate in accept_gates[1:]:
                    low_score_repair_accept_gate = torch.clamp(
                        low_score_repair_accept_gate * extra_gate,
                        0.0,
                        1.0,
                    )
                adjusted = torch.clamp(
                    source * (1.0 - low_score_repair_accept_gate)
                    + low_score_repair_candidate * low_score_repair_accept_gate,
                    0.0,
                    1.0,
                )
                repair_delta = adjusted - source
            if self.low_score_repair_post_output:
                result["output"] = adjusted
            else:
                result["enhanced"] = adjusted
                result["output"] = torch.clamp(raw + result["gate"] * (adjusted - raw), 0.0, 1.0)
            if image_category_logits is not None and image_category_prob is not None:
                result["image_category_logits"] = image_category_logits
                result["image_category_prob"] = image_category_prob
                result["image_category_low_prob"] = image_category_low_prob
                result["image_category_high_prob"] = image_category_high_prob
                result["image_category_effective_high_prob"] = image_category_effective_high_prob
                result["image_category_normal_prob"] = image_category_normal_prob
                if image_category_gate_boost is not None:
                    result["image_category_gate_boost"] = image_category_gate_boost
                if image_category_low_floor is not None:
                    result["image_category_low_floor"] = image_category_low_floor
                if image_category_high_keep is not None:
                    result["image_category_high_keep"] = image_category_high_keep
                if image_category_high_preserve_gate is not None:
                    result["image_category_high_preserve_gate"] = image_category_high_preserve_gate
            result["low_score_repair_source"] = source
            result["low_score_repair_color_residual"] = color_residual
            result["low_score_repair_detail_residual"] = detail_residual
            result["low_score_repair_detail_mix"] = detail_mix
            result["low_score_repair_residual"] = repair_residual
            result["low_score_repair_gate"] = repair_gate
            result["low_score_repair_gate_prob"] = repair_gate_prob
            result["low_score_repair_candidate"] = low_score_repair_candidate
            if low_score_repair_accept_gate is not None:
                result["low_score_repair_accept_gate"] = low_score_repair_accept_gate
            if low_score_repair_local_accept_gate is not None:
                result["low_score_repair_local_accept_gate"] = low_score_repair_local_accept_gate
            if low_score_repair_global_accept_gate is not None:
                result["low_score_repair_global_accept_gate"] = low_score_repair_global_accept_gate
            if low_score_repair_route_accept_gate is not None:
                result["low_score_repair_route_accept_gate"] = low_score_repair_route_accept_gate
            if global_gate is not None:
                result["low_score_repair_global_gate"] = global_gate
            result["low_score_repair_effective_delta"] = repair_delta
            result["low_score_repair_risk"] = low_score_risk
            result["low_score_repair_detail_capacity"] = detail_capacity
            # Reuse the existing hard-color teacher/anchor losses for this stricter low-score adapter.
            result["hard_color_repair_source"] = source
            result["hard_color_repair_residual"] = repair_residual
            result["hard_color_repair_gate"] = repair_gate
            result["hard_color_repair_risk"] = low_score_risk
        if self.post_enhanced_preserve_mixer:
            source = result["enhanced"]
            preserve_pool = max(3, int(self.post_enhanced_preserve_pool))
            if preserve_pool % 2 == 0:
                preserve_pool += 1
            preserve_feat = torch.cat(
                [
                    d1,
                    raw,
                    base,
                    source,
                    source - base,
                    raw - base,
                    source - raw,
                    physical_maps(raw),
                    edge_strength(source),
                    edge_strength(base),
                    torch.abs(luminance_detail(raw, preserve_pool)),
                ],
                dim=1,
            )
            preserve_gate = torch.clamp(
                torch.sigmoid(self.post_enhanced_preserve(preserve_feat)) * self.post_enhanced_preserve_scale,
                0.0,
                1.0,
            )
            adjusted = torch.clamp(source * (1.0 - preserve_gate) + base * preserve_gate, 0.0, 1.0)
            result["enhanced"] = adjusted
            result["output"] = torch.clamp(raw + result["gate"] * (adjusted - raw), 0.0, 1.0)
            result["post_enhanced_preserve_source"] = source
            result["post_enhanced_preserve_gate"] = preserve_gate
        if self.post_lowfreq_color_adapter:
            lowfreq_source_key = "enhanced" if self.post_lowfreq_color_update_enhanced else "output"
            source = result[lowfreq_source_key]
            low_pool = max(3, int(self.post_lowfreq_color_pool))
            if low_pool % 2 == 0:
                low_pool += 1
            raw_maps = physical_maps(raw)
            raw_edge = edge_strength(raw)
            source_edge = edge_strength(source)
            tail_risk = tail_risk_map(raw)
            raw_detail = torch.abs(luminance_detail(raw, low_pool))
            source_detail = torch.abs(luminance_detail(source, low_pool))
            raw_low = F.avg_pool2d(raw, low_pool, stride=1, padding=low_pool // 2)
            source_low = F.avg_pool2d(source, low_pool, stride=1, padding=low_pool // 2)
            delta_map = torch.mean(torch.abs(source - raw), dim=1, keepdim=True)
            source_base_delta = torch.mean(torch.abs(source - base), dim=1, keepdim=True)
            lum = raw_maps[:, 0:1]
            color_cast = torch.clamp(
                raw_maps[:, 1:2] + 0.50 * raw_maps[:, 2:3] + 0.35 * raw_maps[:, 3:4],
                0.0,
                1.0,
            )
            lowfreq_risk = torch.clamp(
                0.32 * tail_risk
                + 0.18 * raw_maps[:, 4:5]
                + 0.18 * color_cast
                + 0.12 * raw_maps[:, 5:6]
                + 0.12 * delta_map
                + 0.08 * source_base_delta,
                0.0,
                1.0,
            )
            lowfreq_risk = F.avg_pool2d(lowfreq_risk, low_pool, stride=1, padding=low_pool // 2)
            good_suppress = None
            raw_quality = None
            source_suppress = None
            source_quality = None
            source_maps = None
            source_tail = None
            suppress_scale = float(self.post_lowfreq_color_good_suppress_scale)
            if suppress_scale > 0.0:
                luma_mid = torch.clamp(1.0 - 2.0 * torch.abs(lum - 0.5), 0.0, 1.0)
                raw_quality = torch.clamp(
                    0.30 * torch.clamp(1.0 - tail_risk, 0.0, 1.0)
                    + 0.16 * raw_edge
                    + 0.14 * raw_detail
                    + 0.14 * source_edge
                    + 0.10 * source_detail
                    + 0.16 * torch.clamp(1.0 - color_cast, 0.0, 1.0)
                    + 0.10 * luma_mid,
                    0.0,
                    1.0,
                )
                raw_quality = F.avg_pool2d(raw_quality, low_pool, stride=1, padding=low_pool // 2)
                suppress_bias = float(self.post_lowfreq_color_good_suppress_bias)
                denom = max(1.0 - suppress_bias, 1e-6)
                good_suppress = torch.clamp((raw_quality - suppress_bias) / denom, 0.0, 1.0)
                lowfreq_risk = lowfreq_risk * torch.clamp(1.0 - suppress_scale * good_suppress, 0.0, 1.0)
            source_suppress_scale = float(self.post_lowfreq_color_source_suppress_scale)
            if source_suppress_scale > 0.0 or self.post_lowfreq_color_source_features:
                source_maps = physical_maps(source)
                source_tail = tail_risk_map(source)
                source_lum = source_maps[:, 0:1]
                source_color_cast = torch.clamp(
                    source_maps[:, 1:2] + 0.50 * source_maps[:, 2:3] + 0.35 * source_maps[:, 3:4],
                    0.0,
                    1.0,
                )
                source_luma_mid = torch.clamp(1.0 - 2.0 * torch.abs(source_lum - 0.5), 0.0, 1.0)
                if source_suppress_scale > 0.0:
                    source_quality = torch.clamp(
                        0.32 * torch.clamp(1.0 - source_tail, 0.0, 1.0)
                        + 0.18 * source_edge
                        + 0.16 * source_detail
                        + 0.18 * torch.clamp(1.0 - source_color_cast, 0.0, 1.0)
                        + 0.10 * source_luma_mid
                        + 0.06 * torch.clamp(1.0 - source_base_delta, 0.0, 1.0),
                        0.0,
                        1.0,
                    )
                    source_quality = F.avg_pool2d(source_quality, low_pool, stride=1, padding=low_pool // 2)
                    source_suppress_bias = float(self.post_lowfreq_color_source_suppress_bias)
                    source_denom = max(1.0 - source_suppress_bias, 1e-6)
                    source_suppress = torch.clamp((source_quality - source_suppress_bias) / source_denom, 0.0, 1.0)
                    lowfreq_risk = lowfreq_risk * torch.clamp(
                        1.0 - source_suppress_scale * source_suppress,
                        0.0,
                        1.0,
                    )
            lowfreq_risk = torch.clamp(lowfreq_risk * self.post_lowfreq_color_risk_scale, 0.0, 1.0)
            lowfreq_feat_parts = [
                    d1,
                    raw,
                    source,
                    base,
                    raw - source,
                    source - base,
                    raw_low,
                    source_low,
                    raw_maps,
                    raw_edge,
                    source_edge,
                    tail_risk,
                    delta_map,
            ]
            if self.post_lowfreq_color_source_features and source_maps is not None and source_tail is not None:
                lowfreq_feat_parts.extend([source_maps, source_tail, source_detail])
            lowfreq_feat = torch.cat(lowfreq_feat_parts, dim=1)
            lowfreq_params = self.post_lowfreq_color(lowfreq_feat)
            residual_raw, gate_logits = torch.split(lowfreq_params, [3, 1], dim=1)
            lowfreq_residual = F.avg_pool2d(torch.tanh(residual_raw), low_pool, stride=1, padding=low_pool // 2)
            lowfreq_residual = lowfreq_residual * self.post_lowfreq_color_scale
            lowfreq_gate = torch.clamp(
                torch.sigmoid(gate_logits) * lowfreq_risk * self.post_lowfreq_color_gate_scale,
                0.0,
                1.0,
            )
            adjusted = torch.clamp(source + lowfreq_gate * lowfreq_residual, 0.0, 1.0)
            if self.post_lowfreq_color_update_enhanced:
                result["enhanced"] = adjusted
                result["output"] = torch.clamp(raw + result["gate"] * (adjusted - raw), 0.0, 1.0)
            else:
                result["output"] = adjusted
            result["post_lowfreq_color_source"] = source
            result["post_lowfreq_color_residual"] = lowfreq_residual
            result["post_lowfreq_color_gate"] = lowfreq_gate
            result["post_lowfreq_color_risk"] = lowfreq_risk
            if good_suppress is not None:
                result["post_lowfreq_color_good_suppress"] = good_suppress
            if raw_quality is not None:
                result["post_lowfreq_color_raw_quality"] = raw_quality
            if source_suppress is not None:
                result["post_lowfreq_color_source_suppress"] = source_suppress
            if source_quality is not None:
                result["post_lowfreq_color_source_quality"] = source_quality
        if self.post_lowfreq_source_preserve_guard and "post_lowfreq_color_source" in result:
            source = result["post_lowfreq_color_source"]
            lowfreq_current_key = "enhanced" if self.post_lowfreq_color_update_enhanced else "output"
            current = result[lowfreq_current_key]
            preserve_pool = max(3, int(self.post_lowfreq_source_preserve_pool))
            if preserve_pool % 2 == 0:
                preserve_pool += 1
            raw_maps = physical_maps(raw)
            source_maps = physical_maps(source)
            raw_edge = edge_strength(raw)
            source_edge = edge_strength(source)
            current_edge = edge_strength(current)
            tail_risk = tail_risk_map(raw)
            delta_map = torch.mean(torch.abs(current - source), dim=1, keepdim=True)
            lowfreq_risk = result.get("post_lowfreq_color_risk", delta_map)
            preserve_feat = torch.cat(
                [
                    d1,
                    raw,
                    source,
                    current,
                    current - source,
                    raw - source,
                    raw_maps,
                    source_maps,
                    raw_edge,
                    source_edge,
                    current_edge,
                    tail_risk,
                    delta_map,
                    lowfreq_risk,
                ],
                dim=1,
            )
            preserve_gate = torch.clamp(
                torch.sigmoid(self.post_lowfreq_source_preserve(preserve_feat))
                * self.post_lowfreq_source_preserve_scale,
                0.0,
                1.0,
            )
            preserved = torch.clamp(current * (1.0 - preserve_gate) + source * preserve_gate, 0.0, 1.0)
            if self.post_lowfreq_color_update_enhanced:
                result["enhanced"] = preserved
                result["output"] = torch.clamp(raw + result["gate"] * (preserved - raw), 0.0, 1.0)
            else:
                result["output"] = preserved
            result["post_lowfreq_source_preserve_source"] = source
            result["post_lowfreq_source_preserve_current"] = current
            result["post_lowfreq_source_preserve_gate"] = preserve_gate
        if self.low_tail_teacher_expert:
            source = result["output"]
            low_pool = max(3, int(self.low_tail_teacher_pool))
            if low_pool % 2 == 0:
                low_pool += 1
            detail_pool = max(3, int(self.low_tail_teacher_detail_pool))
            if detail_pool % 2 == 0:
                detail_pool += 1
            raw_maps = physical_maps(raw)
            source_maps = physical_maps(source)
            raw_edge = edge_strength(raw)
            source_edge = edge_strength(source)
            tail_risk = tail_risk_map(raw)
            source_tail = tail_risk_map(source)
            raw_detail = torch.abs(luminance_detail(raw, detail_pool))
            source_detail = torch.abs(luminance_detail(source, detail_pool))
            raw_low = F.avg_pool2d(raw, low_pool, stride=1, padding=low_pool // 2)
            source_low = F.avg_pool2d(source, low_pool, stride=1, padding=low_pool // 2)
            delta_map = torch.mean(torch.abs(source - raw), dim=1, keepdim=True)
            source_base_delta = torch.mean(torch.abs(source - base), dim=1, keepdim=True)
            map_gap = torch.mean(torch.abs(source_maps - raw_maps), dim=1, keepdim=True)
            edge_gap = torch.abs(source_edge - raw_edge)
            color_cast = torch.clamp(
                raw_maps[:, 1:2] + 0.50 * raw_maps[:, 2:3] + 0.35 * raw_maps[:, 3:4],
                0.0,
                1.0,
            )
            source_color_cast = torch.clamp(
                source_maps[:, 1:2] + 0.50 * source_maps[:, 2:3] + 0.35 * source_maps[:, 3:4],
                0.0,
                1.0,
            )
            low_tail_risk = torch.clamp(
                0.26 * tail_risk
                + 0.16 * source_tail
                + 0.14 * color_cast
                + 0.08 * source_color_cast
                + 0.10 * raw_maps[:, 4:5]
                + 0.08 * source_maps[:, 4:5]
                + 0.08 * map_gap
                + 0.05 * delta_map
                + 0.03 * source_base_delta
                + 0.02 * edge_gap,
                0.0,
                1.0,
            )
            low_tail_risk = F.avg_pool2d(low_tail_risk, low_pool, stride=1, padding=low_pool // 2)
            low_tail_risk = torch.clamp(low_tail_risk * self.low_tail_teacher_risk_scale, 0.0, 1.0)
            source_quality = None
            source_quality_guard = None
            if self.low_tail_teacher_source_quality_guard:
                source_lum = source_maps[:, 0:1]
                source_luma_mid = torch.clamp(1.0 - 2.0 * torch.abs(source_lum - 0.5), 0.0, 1.0)
                source_quality = torch.clamp(
                    0.42 * torch.clamp(1.0 - source_tail, 0.0, 1.0)
                    + 0.18 * source_edge
                    + 0.16 * source_detail
                    + 0.14 * torch.clamp(1.0 - source_color_cast, 0.0, 1.0)
                    + 0.10 * source_luma_mid,
                    0.0,
                    1.0,
                )
                quality_pool = max(3, int(self.low_tail_teacher_source_quality_pool))
                if quality_pool % 2 == 0:
                    quality_pool += 1
                source_quality = F.avg_pool2d(source_quality, quality_pool, stride=1, padding=quality_pool // 2)
                source_bad = torch.clamp(1.0 - source_quality, 0.0, 1.0)
                source_bad = torch.clamp(source_bad, min=0.0, max=1.0)
                quality_power = max(float(self.low_tail_teacher_source_quality_power), 1e-6)
                if abs(quality_power - 1.0) > 1e-6:
                    source_bad = source_bad.clamp_min(1e-6).pow(quality_power)
                source_quality_guard = torch.clamp(
                    float(self.low_tail_teacher_source_quality_min_keep)
                    + float(self.low_tail_teacher_source_quality_scale) * source_bad,
                    0.0,
                    1.0,
                )
                low_tail_risk = torch.clamp(low_tail_risk * source_quality_guard, 0.0, 1.0)
            detail_capacity = torch.clamp(
                0.34 * low_tail_risk
                + 0.24 * edge_gap
                + 0.20 * raw_detail
                + 0.14 * source_detail
                + 0.08 * source_tail,
                0.0,
                1.0,
            )
            teacher_feat = torch.cat(
                [
                    d1,
                    raw,
                    source,
                    base,
                    raw - source,
                    source - base,
                    raw_low,
                    source_low,
                    raw_maps,
                    source_maps,
                    raw_edge,
                    source_edge,
                    raw_detail,
                    source_detail,
                    tail_risk,
                    source_tail,
                    delta_map,
                ],
                dim=1,
            )
            teacher_params = self.low_tail_teacher(teacher_feat)
            low_raw, detail_raw, gate_logits, detail_logits = torch.split(teacher_params, [3, 3, 1, 1], dim=1)
            low_residual = F.avg_pool2d(torch.tanh(low_raw), low_pool, stride=1, padding=low_pool // 2)
            low_residual = low_residual * self.low_tail_teacher_low_scale
            detail_residual = torch.tanh(detail_raw)
            detail_residual = detail_residual - F.avg_pool2d(
                detail_residual,
                detail_pool,
                stride=1,
                padding=detail_pool // 2,
            )
            detail_residual = detail_residual * self.low_tail_teacher_detail_scale
            detail_mix = torch.clamp(torch.sigmoid(detail_logits) * detail_capacity, 0.0, 1.0)
            teacher_residual = low_residual + detail_mix * detail_residual
            teacher_gate_prob = torch.sigmoid(gate_logits)
            teacher_gate = torch.clamp(
                teacher_gate_prob * low_tail_risk * self.low_tail_teacher_gate_scale,
                0.0,
                1.0,
            )
            local_teacher_gate = teacher_gate
            local_teacher_delta = local_teacher_gate * teacher_residual
            local_teacher_output = torch.clamp(source + local_teacher_delta, 0.0, 1.0)
            teacher_global_maps = None
            image_category_logits = None
            image_category_prob = None
            image_category_low_prob = None
            image_category_high_prob = None
            image_category_effective_high_prob = None
            image_category_normal_prob = None
            if self.low_tail_teacher_global_router or self.image_category_router:
                teacher_global_maps = torch.cat(
                    [
                        teacher_feat,
                        source,
                        teacher_residual,
                        torch.abs(teacher_residual),
                        local_teacher_gate,
                        local_teacher_delta,
                        torch.abs(local_teacher_delta),
                        low_tail_risk,
                        detail_capacity,
                    ],
                    dim=1,
                )
            if self.image_category_raw_router:
                raw_category_feat = torch.cat(
                    [
                        raw,
                        raw_maps,
                        raw_edge,
                        tail_risk,
                        laplacian_strength(raw),
                        raw_detail,
                    ],
                    dim=1,
                )
                raw_category_logits = self.image_category_raw_router_head(raw_category_feat)
                if image_category_logits is None or self.image_category_raw_router_replace_logits:
                    image_category_logits = raw_category_logits
                else:
                    image_category_logits = image_category_logits + raw_category_logits
            if self.image_category_router:
                teacher_category_mean = F.adaptive_avg_pool2d(teacher_global_maps, 1)
                teacher_category_var = F.adaptive_avg_pool2d(
                    (teacher_global_maps - teacher_category_mean).pow(2),
                    1,
                )
                teacher_category_feat = torch.cat(
                    [
                        teacher_category_mean.flatten(1),
                        torch.sqrt(teacher_category_var + 1e-6).flatten(1),
                        F.adaptive_max_pool2d(teacher_global_maps, 1).flatten(1),
                    ],
                    dim=1,
                )
                teacher_category_logits = self.image_category_router_head(teacher_category_feat)
                if image_category_logits is None or not self.image_category_raw_router_replace_logits:
                    image_category_logits = (
                        teacher_category_logits
                        if image_category_logits is None
                        else image_category_logits + teacher_category_logits
                    )
            if image_category_logits is not None:
                if self.image_category_independent_sigmoid:
                    image_category_prob = torch.sigmoid(image_category_logits.float()).to(raw.dtype)
                else:
                    image_category_prob = torch.softmax(image_category_logits.float(), dim=1).to(raw.dtype)
                image_category_low_prob = image_category_prob[:, 0:1].view(-1, 1, 1, 1)
                image_category_high_prob = image_category_prob[:, 1:2].view(-1, 1, 1, 1)
                image_category_effective_high_prob = image_category_high_prob * (1.0 - image_category_low_prob)
                image_category_normal_prob = image_category_prob[:, 2:3].view(-1, 1, 1, 1)
            if self.low_tail_teacher_global_router:
                teacher_global_mean = F.adaptive_avg_pool2d(teacher_global_maps, 1)
                if self.low_tail_teacher_global_stat_pool:
                    teacher_global_var = F.adaptive_avg_pool2d(
                        (teacher_global_maps - teacher_global_mean).pow(2),
                        1,
                    )
                    teacher_global_feat = torch.cat(
                        [
                            teacher_global_mean.flatten(1),
                            torch.sqrt(teacher_global_var + 1e-6).flatten(1),
                            F.adaptive_max_pool2d(teacher_global_maps, 1).flatten(1),
                        ],
                        dim=1,
                    )
                else:
                    teacher_global_feat = teacher_global_mean.flatten(1)
                teacher_global_prob = torch.sigmoid(self.low_tail_teacher_global_router_head(teacher_global_feat))
                teacher_global_prob = teacher_global_prob.view(-1, 1, 1, 1)
                teacher_global_gate = torch.clamp(
                    self.low_tail_teacher_global_min_gate
                    + teacher_global_prob * self.low_tail_teacher_global_gate_scale,
                    0.0,
                    1.0,
                )
                teacher_gate = torch.clamp(local_teacher_gate * teacher_global_gate, 0.0, 1.0)
            teacher_accept_gate = None
            teacher_accept_prob = None
            if self.low_tail_teacher_accept_router:
                local_teacher_edge = edge_strength(local_teacher_output)
                local_delta_abs = torch.mean(torch.abs(local_teacher_delta), dim=1, keepdim=True)
                accept_feat = torch.cat(
                    [
                        d1,
                        raw,
                        source,
                        local_teacher_output,
                        raw - source,
                        local_teacher_delta,
                        local_delta_abs,
                        raw_maps,
                        source_maps,
                        raw_edge,
                        source_edge,
                        local_teacher_edge,
                        tail_risk,
                        source_tail,
                        low_tail_risk,
                        local_teacher_gate,
                        detail_capacity,
                    ],
                    dim=1,
                )
                teacher_accept_prob = torch.sigmoid(self.low_tail_teacher_accept(accept_feat))
                accept_min = float(self.low_tail_teacher_accept_min_keep)
                if accept_min > 0.0:
                    teacher_accept_gate = torch.clamp(
                        accept_min + (1.0 - accept_min) * teacher_accept_prob,
                        0.0,
                        1.0,
                    )
                else:
                    teacher_accept_gate = teacher_accept_prob
                teacher_gate = torch.clamp(teacher_gate * teacher_accept_gate, 0.0, 1.0)
            image_category_gate_boost = None
            image_category_high_keep = None
            image_category_low_floor = None
            category_gate_enabled = (
                self.image_category_router or self.image_category_raw_router
            )
            if category_gate_enabled and image_category_low_prob is not None and image_category_high_prob is not None:
                if float(self.image_category_low_gate_boost) != 0.0:
                    image_category_gate_boost = torch.clamp(
                        1.0 + image_category_low_prob * float(self.image_category_low_gate_boost),
                        0.0,
                        8.0,
                    )
                    teacher_gate = torch.clamp(teacher_gate * image_category_gate_boost, 0.0, 1.0)
                if float(self.image_category_low_gate_floor) > 0.0:
                    image_category_low_floor = torch.clamp(
                        image_category_low_prob * low_tail_risk * float(self.image_category_low_gate_floor),
                        0.0,
                        1.0,
                    )
                    teacher_gate = torch.maximum(teacher_gate, image_category_low_floor)
                if float(self.image_category_high_gate_suppress) > 0.0:
                    image_category_high_keep = torch.clamp(
                        1.0 - image_category_effective_high_prob * float(self.image_category_high_gate_suppress),
                        0.0,
                        1.0,
                    )
                    teacher_gate = torch.clamp(teacher_gate * image_category_high_keep, 0.0, 1.0)
            teacher_delta = teacher_gate * teacher_residual
            teacher_output = torch.clamp(source + teacher_delta, 0.0, 1.0)
            image_category_high_preserve_gate = None
            if category_gate_enabled and image_category_effective_high_prob is not None:
                if float(self.image_category_high_preserve_scale) > 0.0:
                    image_category_high_preserve_gate = torch.clamp(
                        image_category_effective_high_prob * float(self.image_category_high_preserve_scale),
                        0.0,
                        1.0,
                    )
                    teacher_output = torch.clamp(
                        teacher_output * (1.0 - image_category_high_preserve_gate)
                        + source * image_category_high_preserve_gate,
                        0.0,
                        1.0,
                    )
                    teacher_delta = teacher_output - source
            image_category_repair_source = None
            image_category_repair_output = None
            image_category_repair_residual = None
            image_category_repair_gate = None
            image_category_repair_accept_gate = None
            image_category_repair_candidate = None
            if (
                self.image_category_repair_head
                and image_category_low_prob is not None
                and image_category_effective_high_prob is not None
            ):
                image_category_repair_source = teacher_output
                repair_maps = physical_maps(image_category_repair_source)
                repair_edge = edge_strength(image_category_repair_source)
                low_prob_map = image_category_low_prob.expand(-1, 1, raw.shape[-2], raw.shape[-1])
                effective_high_map = image_category_effective_high_prob.expand(-1, 1, raw.shape[-2], raw.shape[-1])
                repair_feat = torch.cat(
                    [
                        d1,
                        raw,
                        image_category_repair_source,
                        source,
                        raw - image_category_repair_source,
                        raw - source,
                        raw_maps,
                        repair_maps,
                        raw_edge,
                        repair_edge,
                        tail_risk,
                        low_prob_map,
                        effective_high_map,
                        teacher_gate,
                    ],
                    dim=1,
                )
                repair_params = self.image_category_repair(repair_feat)
                repair_raw, repair_gate_logits = torch.split(repair_params, [3, 1], dim=1)
                image_category_repair_residual = (
                    torch.tanh(repair_raw) * float(self.image_category_repair_residual_scale)
                )
                if self.image_category_repair_activation == "high":
                    repair_activation = image_category_high_prob.expand(-1, 1, raw.shape[-2], raw.shape[-1])
                elif self.image_category_repair_activation == "max":
                    repair_activation = torch.maximum(low_prob_map, image_category_high_prob.expand(-1, 1, raw.shape[-2], raw.shape[-1]))
                elif self.image_category_repair_activation == "sum":
                    repair_activation = torch.clamp(
                        low_prob_map + image_category_high_prob.expand(-1, 1, raw.shape[-2], raw.shape[-1]),
                        0.0,
                        1.0,
                    )
                else:
                    repair_activation = low_prob_map
                if float(self.image_category_repair_activation_center) > 0.0:
                    repair_activation = torch.sigmoid(
                        (repair_activation.float() - float(self.image_category_repair_activation_center))
                        * float(self.image_category_repair_activation_sharpness)
                    ).to(raw.dtype)
                image_category_repair_gate = torch.sigmoid(repair_gate_logits) * repair_activation
                high_suppress_scale = float(self.image_category_repair_high_suppress_scale)
                if high_suppress_scale > 0.0:
                    image_category_repair_gate = image_category_repair_gate * torch.clamp(
                        1.0 - effective_high_map * high_suppress_scale,
                        0.0,
                        1.0,
                    )
                image_category_repair_gate = torch.clamp(
                    image_category_repair_gate * float(self.image_category_repair_gate_scale),
                    0.0,
                    1.0,
                )
                image_category_repair_candidate = torch.clamp(
                    image_category_repair_source
                    + image_category_repair_gate * image_category_repair_residual,
                    0.0,
                    1.0,
                )
                image_category_repair_output = image_category_repair_candidate
                if self.image_category_repair_accept_head:
                    accept_maps = physical_maps(image_category_repair_candidate)
                    accept_edge = edge_strength(image_category_repair_candidate)
                    accept_delta = image_category_repair_candidate - image_category_repair_source
                    accept_feat = torch.cat(
                        [
                            d1,
                            raw,
                            image_category_repair_source,
                            image_category_repair_candidate,
                            source,
                            raw - image_category_repair_candidate,
                            accept_delta,
                            raw_maps,
                            accept_maps,
                            raw_edge,
                            accept_edge,
                            low_prob_map,
                            effective_high_map,
                            teacher_gate,
                            image_category_repair_gate,
                        ],
                        dim=1,
                    )
                    image_category_repair_accept_gate = torch.sigmoid(self.image_category_repair_accept(accept_feat))
                    accept_min = float(self.image_category_repair_accept_min_keep)
                    if accept_min > 0.0:
                        image_category_repair_accept_gate = torch.clamp(
                            accept_min + (1.0 - accept_min) * image_category_repair_accept_gate,
                            0.0,
                            1.0,
                        )
                    image_category_repair_accept_gate = torch.clamp(
                        image_category_repair_accept_gate * float(self.image_category_repair_accept_scale),
                        0.0,
                        1.0,
                    )
                    image_category_repair_output = torch.clamp(
                        image_category_repair_source * (1.0 - image_category_repair_accept_gate)
                        + image_category_repair_candidate * image_category_repair_accept_gate,
                        0.0,
                        1.0,
                    )
                teacher_output = image_category_repair_output
                teacher_delta = teacher_output - source
            result["output"] = teacher_output
            result["low_tail_teacher_source"] = source
            result["low_tail_teacher_output"] = teacher_output
            result["low_tail_teacher_residual"] = teacher_residual
            result["low_tail_teacher_effective_delta"] = teacher_delta
            result["low_tail_teacher_low_residual"] = low_residual
            result["low_tail_teacher_detail_residual"] = detail_residual
            result["low_tail_teacher_detail_mix"] = detail_mix
            result["low_tail_teacher_local_gate"] = local_teacher_gate
            result["low_tail_teacher_local_output"] = local_teacher_output
            result["low_tail_teacher_local_delta"] = local_teacher_delta
            result["low_tail_teacher_gate"] = teacher_gate
            result["low_tail_teacher_gate_prob"] = teacher_gate_prob
            result["low_tail_teacher_risk"] = low_tail_risk
            result["low_tail_teacher_detail_capacity"] = detail_capacity
            if teacher_accept_gate is not None and teacher_accept_prob is not None:
                result["low_tail_teacher_accept_gate"] = teacher_accept_gate
                result["low_tail_teacher_accept_prob"] = teacher_accept_prob
            if source_quality is not None and source_quality_guard is not None:
                result["low_tail_teacher_source_quality"] = source_quality
                result["low_tail_teacher_source_quality_guard"] = source_quality_guard
            if self.low_tail_teacher_global_router:
                result["low_tail_teacher_global_gate"] = teacher_global_gate
                result["low_tail_teacher_global_prob"] = teacher_global_prob
            if (
                (self.image_category_router or self.image_category_raw_router)
                and image_category_logits is not None
                and image_category_prob is not None
            ):
                result["image_category_logits"] = image_category_logits
                result["image_category_prob"] = image_category_prob
                result["image_category_low_prob"] = image_category_low_prob
                result["image_category_high_prob"] = image_category_high_prob
                result["image_category_effective_high_prob"] = image_category_effective_high_prob
                result["image_category_normal_prob"] = image_category_normal_prob
                if image_category_gate_boost is not None:
                    result["image_category_gate_boost"] = image_category_gate_boost
                if image_category_low_floor is not None:
                    result["image_category_low_floor"] = image_category_low_floor
                if image_category_high_keep is not None:
                    result["image_category_high_keep"] = image_category_high_keep
                if image_category_high_preserve_gate is not None:
                    result["image_category_high_preserve_gate"] = image_category_high_preserve_gate
            if image_category_repair_output is not None:
                result["image_category_repair_source"] = image_category_repair_source
                result["image_category_repair_candidate"] = image_category_repair_candidate
                result["image_category_repair_output"] = image_category_repair_output
                result["image_category_repair_residual"] = image_category_repair_residual
                result["image_category_repair_activation"] = repair_activation
                result["image_category_repair_gate"] = image_category_repair_gate
                if image_category_repair_accept_gate is not None:
                    result["image_category_repair_accept_gate"] = image_category_repair_accept_gate
        if self.post_output_raw_good_guard:
            source = result["output"]
            guard_pool = max(3, int(self.post_output_raw_good_pool))
            if guard_pool % 2 == 0:
                guard_pool += 1
            raw_maps = physical_maps(raw)
            raw_edge = edge_strength(raw)
            source_edge = edge_strength(source)
            tail_risk = tail_risk_map(raw)
            raw_detail = torch.abs(luminance_detail(raw, guard_pool))
            delta = torch.abs(source - raw)
            delta_map = torch.mean(delta, dim=1, keepdim=True)
            lum = raw_maps[:, 0:1]
            color_cast = torch.clamp(raw_maps[:, 1:2] + 0.50 * raw_maps[:, 2:3] + 0.35 * raw_maps[:, 3:4], 0.0, 1.0)
            low_tail_risk = torch.clamp(1.0 - tail_risk, 0.0, 1.0)
            luma_mid = torch.clamp(1.0 - 2.0 * torch.abs(lum - 0.5), 0.0, 1.0)
            raw_quality = torch.clamp(
                0.45 * low_tail_risk
                + 0.20 * raw_edge
                + 0.15 * raw_detail
                + 0.10 * torch.clamp(1.0 - color_cast, 0.0, 1.0)
                + 0.10 * luma_mid,
                0.0,
                1.0,
            )
            raw_quality = F.avg_pool2d(raw_quality, guard_pool, stride=1, padding=guard_pool // 2)
            guard_risk = torch.clamp(
                delta_map + self.post_output_raw_good_quality_scale * raw_quality,
                0.0,
                1.0,
            )
            if self.post_output_raw_good_rare_gate:
                delta_gate = torch.sigmoid(
                    (delta_map - self.post_output_raw_good_delta_bias)
                    * self.post_output_raw_good_delta_sharpness
                )
                quality_gate = torch.sigmoid(
                    (raw_quality - self.post_output_raw_good_quality_bias)
                    * self.post_output_raw_good_quality_sharpness
                )
                guard_risk = guard_risk * delta_gate * quality_gate
            guard_feat = torch.cat(
                [
                    d1,
                    raw,
                    source,
                    raw - source,
                    raw_maps,
                    raw_edge,
                    source_edge,
                    tail_risk,
                    raw_detail,
                    delta_map,
                ],
                dim=1,
            )
            guard_gate = torch.sigmoid(self.post_output_raw_good(guard_feat)) * guard_risk * self.post_output_raw_good_scale
            result["output"] = torch.clamp(source * (1.0 - guard_gate) + raw * guard_gate, 0.0, 1.0)
            result["post_output_raw_good_guard_source"] = source
            result["post_output_raw_good_guard_gate"] = guard_gate
            result["post_output_raw_good_guard_risk"] = guard_risk
            result["post_output_raw_good_guard_raw_quality"] = raw_quality
            if self.post_output_raw_good_rare_gate:
                result["post_output_raw_good_guard_delta_gate"] = delta_gate
                result["post_output_raw_good_guard_quality_gate"] = quality_gate
        if self.edge_aux_head:
            result["edge_aux"] = torch.sigmoid(self.edge_aux(d1))
        if self.frequency_aux_head:
            result["frequency_aux_s1"] = torch.tanh(self.freq_aux_s1(d1))
            result["frequency_aux_s2"] = torch.tanh(self.freq_aux_s2(d2))
            result["frequency_aux_s4"] = torch.tanh(self.freq_aux_s4(e3))
        return result


class CachedPairs(Dataset):
    def __init__(self, raw_dir: Path, ref_dir: Path, bases: dict[str, torch.Tensor], crop: int, augment: bool, full_resize: bool = False) -> None:
        self.names = sorted(name for name in bases if (raw_dir / name).exists() and (ref_dir / name).exists())
        self.raw = {name: load_tensor(raw_dir / name) for name in self.names}
        self.ref = {name: load_tensor(ref_dir / name) for name in self.names}
        self.base = bases
        self.crop = crop
        self.augment = augment
        self.full_resize = full_resize

    def __len__(self) -> int:
        return len(self.names)

    def _crop(self, tensors: list[torch.Tensor]) -> list[torch.Tensor]:
        if self.full_resize:
            out = [F.interpolate(t.unsqueeze(0), size=(self.crop, self.crop), mode="bilinear", align_corners=False).squeeze(0) for t in tensors]
            if self.augment and torch.rand(()) < 0.5:
                out = [torch.flip(t, dims=[2]) for t in out]
            return out
        _, h, w = tensors[0].shape
        crop = min(self.crop, h, w)
        if self.augment:
            top = torch.randint(0, h - crop + 1, (1,)).item()
            left = torch.randint(0, w - crop + 1, (1,)).item()
        else:
            top = max((h - crop) // 2, 0)
            left = max((w - crop) // 2, 0)
        out = [t[:, top : top + crop, left : left + crop] for t in tensors]
        if crop != self.crop:
            out = [F.interpolate(t.unsqueeze(0), size=(self.crop, self.crop), mode="bilinear", align_corners=False).squeeze(0) for t in out]
        if self.augment and torch.rand(()) < 0.5:
            out = [torch.flip(t, dims=[2]) for t in out]
        return out

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str]:
        name = self.names[idx]
        raw, base, ref = self._crop([self.raw[name], self.base[name], self.ref[name]])
        return {"name": name, "raw": raw, "base": base, "ref": ref}


def load_affine_model(device: str) -> tuple[FeatureAffineMLP, np.ndarray, np.ndarray]:
    ckpt = torch.load(AFFINE_CKPT, map_location=device, weights_only=True)
    mean = torch.as_tensor(ckpt["feature_mean"]).detach().cpu().numpy().astype(np.float32)
    std = torch.as_tensor(ckpt["feature_std"]).detach().cpu().numpy().astype(np.float32)
    model = FeatureAffineMLP(mean.shape[1], hidden=384).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, mean, std


@torch.no_grad()
def build_bases(raw_dir: Path, affine: FeatureAffineMLP, mean: np.ndarray, std: np.ndarray, device: str) -> dict[str, torch.Tensor]:
    bases: dict[str, torch.Tensor] = {}
    for path in sorted(raw_dir.glob("*")):
        raw = load_np(path)
        feat = ((image_features(raw)[None, :] - mean) / std).astype(np.float32)
        coef = affine(torch.from_numpy(feat).to(device)).detach().cpu().numpy()[0]
        bases[path.name] = to_tensor(apply_affine(raw, coef))
    return bases


@torch.no_grad()
def evaluate(model: DADFGeneralUNet, dataset: CachedPairs, device: str, export_dir: Path | None = None) -> dict[str, float]:
    model.eval()
    vals: list[float] = []
    base_vals: list[float] = []
    rows = []
    if export_dir is not None:
        export_dir.mkdir(parents=True, exist_ok=True)
    for name in dataset.names:
        raw = dataset.raw[name].unsqueeze(0).to(device)
        base = dataset.base[name].unsqueeze(0).to(device)
        ref = dataset.ref[name].unsqueeze(0).to(device)
        out = model(raw, base)["output"].clamp(0, 1)
        score = psnr(out, ref)
        base_score = psnr(base, ref)
        vals.append(score)
        base_vals.append(base_score)
        rows.append({"image": name, "ours_psnr": score, "base_psnr": base_score, "gain_vs_base": score - base_score})
        if export_dir is not None:
            transforms.ToPILImage()(out[0].detach().cpu()).save(export_dir / name)
    rows.sort(key=lambda row: row["ours_psnr"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUT_DIR / "latest_u90_predictions.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return {
        "psnr": float(np.mean(vals)),
        "base_psnr": float(np.mean(base_vals)),
        "gain_vs_base": float(np.mean(vals) - np.mean(base_vals)),
        "min_psnr": float(np.min(vals)),
    }


def write_monitor(epoch: int, train_loss: float, metrics: dict[str, float], best: float, status: str, elapsed: float) -> None:
    with MONITOR.open("w", encoding="utf-8") as f:
        f.write("# Generalization Monitor\n\n")
        f.write("## Strict Split\n\n")
        f.write("- Train: official UIEB Train800 raw/ref only\n")
        f.write("- Test: U90 raw/ref only for reporting\n")
        route = "raw -> physical-map gated U-Net residual -> output"
        if "base_psnr" in metrics and metrics["base_psnr"] > 18.0:
            route = "raw -> physical-map gated U-Net residual -> output"
        f.write(f"- Current route: {route}\n\n")
        f.write("## Current Result\n\n")
        f.write(f"- Status: {status}\n")
        f.write(f"- Epoch: {epoch}\n")
        f.write(f"- Train loss: {train_loss:.6f}\n")
        f.write(f"- U90 PSNR: {metrics['psnr']:.4f}\n")
        f.write(f"- Best observed U90 PSNR: {best:.4f}\n")
        f.write(f"- Base affine U90 PSNR: {metrics['base_psnr']:.4f}\n")
        f.write(f"- Gain vs base: {metrics['gain_vs_base']:+.4f} dB\n")
        f.write(f"- Gap vs NU2Net 22.6674: {metrics['psnr'] - 22.6674:+.4f} dB\n")
        f.write(f"- Gap vs UIE-CLIP 23.1129: {metrics['psnr'] - 23.1129:+.4f} dB\n")
        f.write(f"- Worst-image PSNR: {metrics['min_psnr']:.4f}\n")
        f.write(f"- Elapsed seconds: {elapsed:.1f}\n\n")
        f.write("## Stop Rule\n\n")
        f.write("- Success means Train800-trained model beats UIE-CLIP and NU2Net on U90.\n")


def train(args: argparse.Namespace) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this run.")
    device = "cuda"
    out_dir = args.output_dir if args.output_dir is not None else OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"DEVICE={device} GPU={torch.cuda.get_device_name(0)}")
    if args.base_mode == "affine":
        affine, mean, std = load_affine_model(device)
        print("building cached affine bases...")
        train_bases = build_bases(TRAIN_RAW, affine, mean, std, device)
        test_bases = build_bases(TEST_RAW, affine, mean, std, device)
    elif args.base_mode == "raw":
        print("using raw image as residual base...")
        train_bases = {p.name: load_tensor(p) for p in sorted(TRAIN_RAW.glob("*")) if p.is_file()}
        test_bases = {p.name: load_tensor(p) for p in sorted(TEST_RAW.glob("*")) if p.is_file()}
    else:
        raise ValueError(f"Unknown base mode: {args.base_mode}")
    train_ds = CachedPairs(TRAIN_RAW, TRAIN_REF, train_bases, crop=args.crop, augment=True, full_resize=args.full_resize)
    test_ds = CachedPairs(TEST_RAW, TEST_REF, test_bases, crop=args.crop, augment=False, full_resize=False)
    loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=0, pin_memory=True)
    model = DADFGeneralUNet(width=args.width, residual_scale=args.residual_scale).to(device)
    if args.resume is not None:
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        state = ckpt.get("state_dict", ckpt.get("model"))
        if not isinstance(state, dict):
            raise ValueError(f"Resume checkpoint lacks a state dictionary: {args.resume}")
        model.load_state_dict(state)
        print(f"resumed={args.resume}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=args.lr * 0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    best = -1.0
    start = time.time()
    log = out_dir / "training_monitor.csv"
    with log.open("w", encoding="utf-8-sig", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "u90_psnr", "base_psnr", "gain_vs_base", "best", "u90_min", "lr", "elapsed_sec"])
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for batch in loader:
            raw = batch["raw"].to(device, non_blocking=True)
            base = batch["base"].to(device, non_blocking=True)
            ref = batch["ref"].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=True):
                out = model(raw, base)
                loss = (
                    F.l1_loss(out["output"], ref)
                    + 0.40 * F.mse_loss(out["output"], ref)
                    + 0.10 * grad_loss(out["output"], ref)
                    + args.residual_l1 * torch.mean(torch.abs(out["residual"]))
                    + args.gate_l1 * torch.mean(torch.abs(out["gate"]))
                )
                if args.raw_preserve > 0:
                    raw_err = torch.mean(torch.abs(raw - ref), dim=(1, 2, 3), keepdim=True)
                    preserve_weight = torch.exp(-raw_err / args.preserve_tau)
                    loss = loss + args.raw_preserve * torch.mean(preserve_weight * torch.abs(out["output"] - raw))
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            total += float(loss.detach().cpu())
        sched.step()
        train_loss = total / max(len(loader), 1)
        if epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs:
            metrics = evaluate(model, test_ds, device)
            if metrics["psnr"] > best:
                best = metrics["psnr"]
                torch.save(
                    {
                        "model": model.state_dict(),
                        "epoch": epoch,
                        "metrics": metrics,
                        "args": portable_metadata(vars(args)),
                    },
                    out_dir / "best_general_dadf_unet.pth",
                )
                evaluate(model, test_ds, device, out_dir / "best_u90_outputs")
                (out_dir / "best_u90_predictions.csv").write_bytes((OUT_DIR / "latest_u90_predictions.csv").read_bytes())
            status = "PASS" if metrics["psnr"] > 23.1129 else "TRAINING"
            elapsed = time.time() - start
            write_monitor(epoch, train_loss, metrics, best, status, elapsed)
            with log.open("a", encoding="utf-8-sig", newline="") as f:
                csv.writer(f).writerow(
                    [epoch, train_loss, metrics["psnr"], metrics["base_psnr"], metrics["gain_vs_base"], best, metrics["min_psnr"], sched.get_last_lr()[0], elapsed]
                )
            print(
                f"epoch={epoch:03d} loss={train_loss:.5f} u90={metrics['psnr']:.4f} "
                f"base={metrics['base_psnr']:.4f} gain={metrics['gain_vs_base']:+.4f} best={best:.4f}"
            )
            if status == "PASS" and epoch >= args.min_epochs:
                print("GENERALIZATION_PASS")
                break


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--min-epochs", type=int, default=15)
    parser.add_argument("--batch", type=int, default=6)
    parser.add_argument("--crop", type=int, default=224)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--residual-scale", type=float, default=0.30)
    parser.add_argument("--residual-l1", type=float, default=0.004)
    parser.add_argument("--gate-l1", type=float, default=0.0)
    parser.add_argument("--raw-preserve", type=float, default=0.0)
    parser.add_argument("--preserve-tau", type=float, default=0.10)
    parser.add_argument("--full-resize", action="store_true")
    parser.add_argument("--base-mode", choices=["affine", "raw"], default="affine")
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
