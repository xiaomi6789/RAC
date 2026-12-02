from __future__ import annotations

"""DGC: Degradation-Guided Controller."""

import torch
from torch import nn


class DegradationGuidedController(nn.Sequential):
    """Predict spatial residual gain and fusion-gate bias from 12-D context.

    The Sequential indices intentionally preserve the frozen checkpoint keys:
    ``degradation_controller.0`` and ``degradation_controller.2``.
    """

    def __init__(self, width: int) -> None:
        super().__init__(
            nn.Conv2d(width + 12, width, 3, padding=1, padding_mode="reflect"),
            nn.SiLU(inplace=True),
            nn.Conv2d(width, 2, 3, padding=1, padding_mode="reflect"),
        )

    def control(
        self,
        decoder_feature: torch.Tensor,
        degradation_context: torch.Tensor,
        residual: torch.Tensor,
        residual_gain_scale: float,
        gate_bias_scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        controller = self(torch.cat([decoder_feature, degradation_context], dim=1))
        residual_gain_raw, gate_bias_raw = torch.split(controller, [1, 1], dim=1)
        residual_gain = torch.tanh(residual_gain_raw) * residual_gain_scale
        gate_bias = torch.tanh(gate_bias_raw) * gate_bias_scale
        controlled_residual = residual * (1.0 + residual_gain)
        return controlled_residual, residual_gain, gate_bias
