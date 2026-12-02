from __future__ import annotations

"""RFB: local and global Raw Fallback."""

import torch
import torch.nn.functional as F
from torch import nn


class LocalRawFallback(nn.Sequential):
    """Predict a local conservative fallback gate from an 81-channel input."""

    def __init__(self, width: int) -> None:
        super().__init__(
            nn.Conv2d(width + 17, width, 3, padding=1, padding_mode="reflect"),
            nn.SiLU(inplace=True),
            nn.Conv2d(width, width, 3, padding=1, padding_mode="reflect"),
            nn.SiLU(inplace=True),
            nn.Conv2d(width, 1, 3, padding=1, padding_mode="reflect"),
        )


class GlobalRawFallback(nn.Sequential):
    """Predict the image-level fallback gate from a 75-D global condition."""

    def __init__(self, width: int) -> None:
        super().__init__(
            nn.Linear(width + 11, width),
            nn.SiLU(inplace=True),
            nn.Linear(width, 1),
        )


def apply_raw_fallback(
    output: torch.Tensor,
    raw: torch.Tensor,
    decoder_feature: torch.Tensor,
    raw_physical_maps: torch.Tensor,
    raw_edge: torch.Tensor,
    tail_risk: torch.Tensor,
    local_head: LocalRawFallback,
    global_head: GlobalRawFallback,
    local_scale: float,
    delta_scale: float,
    tail_scale: float,
    edge_scale: float,
    global_scale: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    source = output
    delta = torch.abs(source - raw)
    fallback_risk = torch.clamp(
        delta_scale * torch.mean(delta, dim=1, keepdim=True)
        + tail_scale * tail_risk
        + edge_scale * raw_edge,
        0.0,
        1.0,
    )
    fallback_risk = F.avg_pool2d(fallback_risk, 9, stride=1, padding=4)
    fallback_feature = torch.cat(
        [decoder_feature, raw, source, delta, raw_physical_maps, raw_edge, tail_risk],
        dim=1,
    )
    local_gate = torch.sigmoid(local_head(fallback_feature)) * fallback_risk * local_scale
    output = torch.clamp(source * (1.0 - local_gate) + raw * local_gate, 0.0, 1.0)

    source = output
    delta_map = torch.mean(torch.abs(source - raw), dim=1, keepdim=True)
    raw_luminance = (
        0.299 * raw[:, 0:1] + 0.587 * raw[:, 1:2] + 0.114 * raw[:, 2:3]
    ).flatten(2)
    global_stats = torch.cat(
        [
            F.adaptive_avg_pool2d(decoder_feature, 1).flatten(1),
            raw_physical_maps.flatten(2).mean(dim=2),
            raw_edge.flatten(2).mean(dim=2),
            tail_risk.flatten(2).mean(dim=2),
            delta_map.flatten(2).mean(dim=2),
            delta_map.flatten(2).amax(dim=2),
            raw_luminance.std(dim=2),
        ],
        dim=1,
    )
    global_gate = torch.sigmoid(global_head(global_stats)).view(-1, 1, 1, 1) * global_scale
    output = torch.clamp(source * (1.0 - global_gate) + raw * global_gate, 0.0, 1.0)
    return output, {
        "raw_fallback_gate": local_gate,
        "raw_fallback_risk": fallback_risk,
        "raw_global_fallback_gate": global_gate,
    }
