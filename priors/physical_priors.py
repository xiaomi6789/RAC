from __future__ import annotations

"""The six deterministic physical-prior maps used by RAC.

All functions accept an NCHW RGB tensor in [0, 1] and return one N1HW map.
``physical_maps`` concatenates them in the checkpoint-compatible order.
"""

import torch
import torch.nn.functional as F


PHYSICAL_PRIOR_NAMES = (
    "luminance",
    "red_deficit",
    "cyan_cast",
    "green_cast",
    "dark_channel",
    "local_contrast",
)


def _check_rgb(x: torch.Tensor) -> None:
    if x.ndim != 4 or x.shape[1] != 3:
        raise ValueError(f"expected NCHW RGB tensor, got {tuple(x.shape)}")


def luminance_prior(x: torch.Tensor) -> torch.Tensor:
    _check_rgb(x)
    r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    return 0.299 * r + 0.587 * g + 0.114 * b


def red_deficit_prior(x: torch.Tensor) -> torch.Tensor:
    _check_rgb(x)
    r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    return torch.clamp((g + b) * 0.5 - r, min=0.0)


def cyan_cast_prior(x: torch.Tensor) -> torch.Tensor:
    _check_rgb(x)
    r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    return torch.clamp(torch.minimum(g, b) - r, min=0.0)


def green_cast_prior(x: torch.Tensor) -> torch.Tensor:
    _check_rgb(x)
    r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    return torch.clamp(g - torch.maximum(r, b), min=0.0)


def dark_channel_prior(x: torch.Tensor, kernel_size: int = 15) -> torch.Tensor:
    _check_rgb(x)
    if kernel_size % 2 != 1:
        raise ValueError("kernel_size must be odd")
    padding = kernel_size // 2
    channel_min = torch.min(x, dim=1, keepdim=True)[0]
    return -F.max_pool2d(-channel_min, kernel_size, stride=1, padding=padding)


def local_contrast_prior(x: torch.Tensor, kernel_size: int = 15) -> torch.Tensor:
    _check_rgb(x)
    if kernel_size % 2 != 1:
        raise ValueError("kernel_size must be odd")
    padding = kernel_size // 2
    luminance = luminance_prior(x)
    local_mean = F.avg_pool2d(luminance, kernel_size, stride=1, padding=padding)
    return torch.abs(luminance - local_mean)


def physical_maps(x: torch.Tensor) -> torch.Tensor:
    """Return the six priors in the exact order used by the RAC checkpoint."""
    return torch.cat(
        [
            luminance_prior(x),
            red_deficit_prior(x),
            cyan_cast_prior(x),
            green_cast_prior(x),
            dark_channel_prior(x),
            local_contrast_prior(x),
        ],
        dim=1,
    )
