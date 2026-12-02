from __future__ import annotations

"""LCR: Local Chroma Refinement."""

import torch
import torch.nn.functional as F
from torch import nn


class LocalChromaRefinement(nn.Sequential):
    """Apply low-frequency chroma correction with edge suppression."""

    def __init__(self, width: int) -> None:
        super().__init__(
            nn.Conv2d(width + 12, width // 2, 3, padding=1, padding_mode="reflect"),
            nn.SiLU(inplace=True),
            nn.Conv2d(width // 2, 4, 3, padding=1, padding_mode="reflect"),
        )

    def refine(
        self,
        output: torch.Tensor,
        raw: torch.Tensor,
        decoder_feature: torch.Tensor,
        physical_maps: torch.Tensor,
        edge_strength: torch.Tensor,
        residual_scale: float,
        chroma_scale: float,
        edge_suppress: float,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        raw_low = F.avg_pool2d(raw, 31, stride=1, padding=15)
        output_low = F.avg_pool2d(output, 31, stride=1, padding=15)
        chroma_feature = torch.cat([decoder_feature, raw_low, output_low, physical_maps], dim=1)
        chroma_params = self(chroma_feature)
        chroma_residual, chroma_gate_logits = torch.split(chroma_params, [3, 1], dim=1)
        chroma_residual = F.avg_pool2d(torch.tanh(chroma_residual), 15, stride=1, padding=7)
        chroma_residual = chroma_residual * residual_scale * chroma_scale
        residual_luminance = (
            0.299 * chroma_residual[:, 0:1]
            + 0.587 * chroma_residual[:, 1:2]
            + 0.114 * chroma_residual[:, 2:3]
        )
        chroma_residual = chroma_residual - residual_luminance
        edge_mask = torch.clamp(1.0 - edge_suppress * edge_strength, 0.0, 1.25)
        chroma_gate = torch.sigmoid(chroma_gate_logits) * edge_mask
        refined = torch.clamp(output + chroma_gate * chroma_residual, 0.0, 1.0)
        return refined, {
            "local_chroma_residual": chroma_residual,
            "local_chroma_gate": chroma_gate,
        }
