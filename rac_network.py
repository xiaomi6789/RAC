from __future__ import annotations

"""Checkpoint-compatible RAC learned core (3,865,908 parameters).

This is the compact, modular form of the formal frozen LSUI C20B/A0 network. The
formal LSUI and UIEB checkpoints use ``residual_scale=0.30`` and ``0.70``,
respectively. DGC, GCC, LCR and RFB live in ``modules/``; the six physical maps
live in ``priors/``. FSC is a separate zero-parameter inference tail and is not
included in the parameter count of this learned core.
"""

from collections.abc import Mapping
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from modules.dgc import DegradationGuidedController
from modules.gcc import GlobalColorCalibration
from modules.lcr import LocalChromaRefinement
from modules.rfb import GlobalRawFallback, LocalRawFallback, apply_raw_fallback
from priors.physical_priors import physical_maps


def luminance_map(x: torch.Tensor) -> torch.Tensor:
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def edge_strength(x: torch.Tensor) -> torch.Tensor:
    luminance = luminance_map(x)
    dx = F.pad(torch.abs(luminance[..., :, 1:] - luminance[..., :, :-1]), (0, 1, 0, 0))
    dy = F.pad(torch.abs(luminance[..., 1:, :] - luminance[..., :-1, :]), (0, 0, 0, 1))
    return torch.clamp(dx + dy, 0.0, 1.0)


def structure_context(x: torch.Tensor) -> torch.Tensor:
    luminance = luminance_map(x)
    local_mean = F.avg_pool2d(luminance, 15, stride=1, padding=7)
    local_contrast = torch.abs(luminance - local_mean)
    max_rgb = torch.max(x, dim=1, keepdim=True)[0]
    min_rgb = torch.min(x, dim=1, keepdim=True)[0]
    saturation = (max_rgb - min_rgb) / (max_rgb + 1e-6)
    return torch.cat([edge_strength(x), local_contrast, saturation], dim=1)


def degradation_context(x: torch.Tensor) -> torch.Tensor:
    """3 RGB + 6 physical maps + 3 structure maps = 12 channels."""
    return torch.cat([x, physical_maps(x), structure_context(x)], dim=1)


def tail_risk_map(x: torch.Tensor) -> torch.Tensor:
    maps = physical_maps(x)
    structure = structure_context(x)
    luminance = maps[:, 0:1]
    red_deficit = maps[:, 1:2]
    cyan_cast = maps[:, 2:3]
    green_cast = maps[:, 3:4]
    dark_channel = maps[:, 4:5]
    local_contrast = maps[:, 5:6]
    edge = structure[:, 0:1]
    saturation = structure[:, 2:3]
    low_luminance = torch.clamp(1.0 - luminance, 0.0, 1.0)
    color_cast = torch.clamp(red_deficit + 0.5 * cyan_cast + 0.35 * green_cast, 0.0, 1.0)
    weak_structure = torch.clamp(1.0 - 4.0 * (edge + local_contrast), 0.0, 1.0)
    risk = (
        0.30 * low_luminance
        + 0.25 * dark_channel
        + 0.20 * color_cast
        + 0.15 * saturation
        + 0.10 * weak_structure
    )
    return torch.clamp(F.avg_pool2d(risk, 15, stride=1, padding=7), 0.0, 1.0)


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, padding_mode="reflect"),
            nn.GroupNorm(8, out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, padding_mode="reflect"),
            nn.GroupNorm(8, out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class RAC(nn.Module):
    """Risk-Aware Control learned core used by the formal LSUI checkpoint."""

    def __init__(
        self,
        width: int = 64,
        residual_scale: float = 0.30,
        tail_local_router_scale: float = 0.45,
        degradation_controller_scale: float = 0.10,
        degradation_gate_scale: float = 0.20,
        degradation_gain_scale: float = 0.10,
        degradation_bias_scale: float = 0.04,
        degradation_sat_scale: float = 0.12,
        local_chroma_scale: float = 0.12,
        local_chroma_edge_suppress: float = 0.80,
        raw_fallback_scale: float = 0.45,
        raw_fallback_delta_scale: float = 1.00,
        raw_fallback_tail_scale: float = 0.35,
        raw_fallback_edge_scale: float = 0.20,
        raw_global_fallback_scale: float = 0.35,
    ) -> None:
        super().__init__()
        self.width = width
        self.residual_scale = residual_scale
        self.tail_local_router_scale = tail_local_router_scale
        self.degradation_controller_scale = degradation_controller_scale
        self.degradation_gate_scale = degradation_gate_scale
        self.degradation_gain_scale = degradation_gain_scale
        self.degradation_bias_scale = degradation_bias_scale
        self.degradation_sat_scale = degradation_sat_scale
        self.local_chroma_scale = local_chroma_scale
        self.local_chroma_edge_suppress = local_chroma_edge_suppress
        self.raw_fallback_scale = raw_fallback_scale
        self.raw_fallback_delta_scale = raw_fallback_delta_scale
        self.raw_fallback_tail_scale = raw_fallback_tail_scale
        self.raw_fallback_edge_scale = raw_fallback_edge_scale
        self.raw_global_fallback_scale = raw_global_fallback_scale

        self.enc1 = ConvBlock(15, width)
        self.enc2 = ConvBlock(width, width * 2)
        self.enc3 = ConvBlock(width * 2, width * 4)
        self.mid = nn.Sequential(
            ConvBlock(width * 4, width * 4),
            nn.Conv2d(width * 4, width * 4, 3, padding=2, dilation=2, padding_mode="reflect"),
            nn.SiLU(inplace=True),
        )
        self.dec2 = ConvBlock(width * 6, width * 2)
        self.dec1 = ConvBlock(width * 3, width)
        self.out = nn.Conv2d(width, 3, 3, padding=1, padding_mode="reflect")
        self.gate = nn.Conv2d(width, 1, 3, padding=1, padding_mode="reflect")

        self.tail_local_router = nn.Sequential(
            nn.Conv2d(width + 4, width, 3, padding=1, padding_mode="reflect"),
            nn.SiLU(inplace=True),
            nn.Conv2d(width, 1, 3, padding=1, padding_mode="reflect"),
        )
        self.degradation_controller = DegradationGuidedController(width)
        self.raw_fallback = LocalRawFallback(width)
        self.raw_global_fallback = GlobalRawFallback(width)
        self.degradation_color = GlobalColorCalibration(width)
        self.local_chroma = LocalChromaRefinement(width)

    def forward(self, raw: torch.Tensor, base: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        if base is None:
            base = raw
        if raw.shape != base.shape or raw.ndim != 4 or raw.shape[1] != 3:
            raise ValueError(f"raw/base must be equal-shape NCHW RGB tensors, got {raw.shape} and {base.shape}")

        raw_maps = physical_maps(raw)
        x = torch.cat([raw, base, raw_maps, base - raw], dim=1)
        e1 = self.enc1(x)
        e2 = self.enc2(F.avg_pool2d(e1, 2))
        e3 = self.enc3(F.avg_pool2d(e2, 2))
        middle = self.mid(e3)
        d2 = F.interpolate(middle, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        residual = torch.tanh(self.out(d1)) * self.residual_scale
        local_tail_risk = tail_risk_map(raw)
        raw_low = F.avg_pool2d(raw, 31, stride=1, padding=15)
        router_logits = self.tail_local_router(torch.cat([d1, raw_low, local_tail_risk], dim=1))
        local_tail_protection = (
            torch.sigmoid(router_logits) * local_tail_risk * self.tail_local_router_scale
        )
        residual = residual * (1.0 - local_tail_protection)

        residual, residual_gain, gate_bias = self.degradation_controller.control(
            d1,
            degradation_context(raw),
            residual,
            self.degradation_controller_scale,
            self.degradation_gate_scale,
        )
        enhanced = torch.clamp(base + residual, 0.0, 1.0)
        gate = torch.sigmoid(self.gate(d1) + gate_bias)
        output = torch.clamp(raw + gate * (enhanced - raw), 0.0, 1.0)
        result = {
            "output": output,
            "enhanced": enhanced,
            "residual": residual,
            "gate": gate,
            "base": base,
            "local_tail_protection": local_tail_protection,
            "local_tail_risk": local_tail_risk,
            "degradation_residual_gain": residual_gain,
            "degradation_gate_bias": gate_bias,
        }

        raw_structure = structure_context(raw)
        output_structure = structure_context(output)
        output, gcc_result = self.degradation_color.calibrate(
            output,
            raw,
            d1,
            raw_maps,
            raw_structure[:, 2:3],
            output_structure[:, 2:3],
            self.degradation_gain_scale,
            self.degradation_bias_scale,
            self.degradation_sat_scale,
        )
        result.update(gcc_result)

        output, lcr_result = self.local_chroma.refine(
            output,
            raw,
            d1,
            raw_maps,
            edge_strength(raw),
            self.residual_scale,
            self.local_chroma_scale,
            self.local_chroma_edge_suppress,
        )
        result.update(lcr_result)

        output, rfb_result = apply_raw_fallback(
            output,
            raw,
            d1,
            raw_maps,
            edge_strength(raw),
            tail_risk_map(raw),
            self.raw_fallback,
            self.raw_global_fallback,
            self.raw_fallback_scale,
            self.raw_fallback_delta_scale,
            self.raw_fallback_tail_scale,
            self.raw_fallback_edge_scale,
            self.raw_global_fallback_scale,
        )
        result.update(rfb_result)
        result["output"] = output
        return result


C20B3p8M = RAC

RAC_ARCHITECTURE_FIELDS = (
    "width",
    "residual_scale",
    "tail_local_router_scale",
    "degradation_controller_scale",
    "degradation_gate_scale",
    "degradation_gain_scale",
    "degradation_bias_scale",
    "degradation_sat_scale",
    "local_chroma_scale",
    "local_chroma_edge_suppress",
    "raw_fallback_scale",
    "raw_fallback_delta_scale",
    "raw_fallback_tail_scale",
    "raw_fallback_edge_scale",
    "raw_global_fallback_scale",
)


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def extract_model_state(checkpoint: object) -> dict[str, torch.Tensor]:
    if not isinstance(checkpoint, Mapping):
        raise TypeError("RAC checkpoint must be a mapping")
    state = checkpoint.get("state_dict")
    if not isinstance(state, Mapping):
        raise TypeError("RAC checkpoint must contain a mapping named 'state_dict'")
    if not state or not all(isinstance(key, str) and torch.is_tensor(value) for key, value in state.items()):
        raise TypeError("RAC state_dict must contain only string keys and tensors")
    return dict(state)


def extract_architecture(checkpoint: object, state: Mapping[str, torch.Tensor]) -> dict[str, int | float]:
    if not isinstance(checkpoint, Mapping):
        raise TypeError("RAC checkpoint must be a mapping")
    architecture = checkpoint.get("architecture")
    if not isinstance(architecture, Mapping):
        raise TypeError("RAC checkpoint must contain a mapping named 'architecture'")

    expected = set(RAC_ARCHITECTURE_FIELDS)
    actual = set(architecture)
    missing = sorted(expected - actual)
    unexpected = sorted(actual - expected)
    if missing or unexpected:
        raise ValueError(
            f"Invalid RAC architecture fields: missing={missing}, unexpected={unexpected}"
        )

    width = architecture["width"]
    if isinstance(width, bool) or not isinstance(width, int) or width <= 0:
        raise TypeError(f"architecture.width must be a positive integer, got {width!r}")
    values: dict[str, int | float] = {"width": width}
    for key in RAC_ARCHITECTURE_FIELDS[1:]:
        value = architecture[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"architecture.{key} must be numeric, got {value!r}")
        values[key] = float(value)

    first_weight = state.get("enc1.net.0.weight")
    if first_weight is None or first_weight.ndim != 4:
        raise ValueError("state_dict lacks the expected enc1.net.0.weight tensor")
    if tuple(first_weight.shape[:2]) != (width, 15):
        raise ValueError(
            "architecture.width is inconsistent with enc1.net.0.weight: "
            f"width={width}, shape={tuple(first_weight.shape)}"
        )
    return values


def load_rac_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> RAC:
    """Safely load a metadata-minimal RAC checkpoint with strict key checking."""
    checkpoint = torch.load(Path(path), map_location=map_location, weights_only=True)
    if not isinstance(checkpoint, Mapping):
        raise TypeError("RAC checkpoint must be a mapping")
    unexpected_top_level = sorted(set(checkpoint) - {"state_dict", "architecture"})
    missing_top_level = sorted({"state_dict", "architecture"} - set(checkpoint))
    if missing_top_level or unexpected_top_level:
        raise ValueError(
            "Invalid RAC checkpoint schema: "
            f"missing={missing_top_level}, unexpected={unexpected_top_level}"
        )
    state = extract_model_state(checkpoint)
    architecture = extract_architecture(checkpoint, state)
    model = RAC(**architecture)
    model.load_state_dict(state, strict=True)
    return model


if __name__ == "__main__":
    model = RAC()
    print({"parameters": count_parameters(model), "state_tensors": len(model.state_dict())})
