from __future__ import annotations

"""GCC: Global Color Calibration."""

import torch
import torch.nn.functional as F
from torch import nn


class GlobalColorCalibration(nn.Sequential):
    """Predict global RGB gain/bias and a saturation gain."""

    def __init__(self, width: int) -> None:
        super().__init__(
            nn.Conv2d(width + 14, width // 2, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(width // 2, 7, 1),
        )

    def calibrate(
        self,
        output: torch.Tensor,
        raw: torch.Tensor,
        decoder_feature: torch.Tensor,
        physical_maps: torch.Tensor,
        raw_saturation: torch.Tensor,
        output_saturation: torch.Tensor,
        gain_scale: float,
        bias_scale: float,
        saturation_scale: float,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        raw_stats = F.adaptive_avg_pool2d(raw, 1)
        output_stats = F.adaptive_avg_pool2d(output, 1)
        physical_stats = F.adaptive_avg_pool2d(physical_maps, 1)
        raw_sat_stats = F.adaptive_avg_pool2d(raw_saturation, 1)
        output_sat_stats = F.adaptive_avg_pool2d(output_saturation, 1)
        decoder_stats = F.adaptive_avg_pool2d(decoder_feature, 1)
        condition = torch.cat(
            [decoder_stats, raw_stats, output_stats, physical_stats, raw_sat_stats, output_sat_stats],
            dim=1,
        )
        calibration = self(condition)
        color_gain, color_bias, saturation_gain = torch.split(calibration, [3, 3, 1], dim=1)
        color_gain = torch.tanh(color_gain) * gain_scale
        color_bias = torch.tanh(color_bias) * bias_scale
        saturation_gain = torch.tanh(saturation_gain) * saturation_scale

        calibrated = output * (1.0 + color_gain) + color_bias
        luminance = (
            0.299 * calibrated[:, 0:1]
            + 0.587 * calibrated[:, 1:2]
            + 0.114 * calibrated[:, 2:3]
        )
        calibrated = torch.clamp(
            luminance + (calibrated - luminance) * (1.0 + saturation_gain),
            0.0,
            1.0,
        )
        return calibrated, {
            "degradation_color_gain": color_gain,
            "degradation_color_bias": color_bias,
            "degradation_saturation_gain": saturation_gain,
        }
