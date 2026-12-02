from __future__ import annotations

from math import exp

import torch
import torch.nn.functional as F


def gaussian(window_size: int, sigma: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    values = [exp(-((x - window_size // 2) ** 2) / float(2 * sigma**2)) for x in range(window_size)]
    window = torch.tensor(values, device=device, dtype=dtype)
    return window / window.sum()


def create_window(window_size: int, channel: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    one_d = gaussian(window_size, 1.5, device, dtype).unsqueeze(1)
    two_d = one_d.mm(one_d.t()).float().to(device=device, dtype=dtype).unsqueeze(0).unsqueeze(0)
    return two_d.expand(channel, 1, window_size, window_size).contiguous()


def _ssim(
    img1: torch.Tensor,
    img2: torch.Tensor,
    window: torch.Tensor,
    window_size: int,
    channel: int,
    size_average: bool = True,
) -> torch.Tensor:
    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2

    c1 = 0.01**2
    c2 = 0.03**2
    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    )

    if size_average:
        return ssim_map.mean()
    return ssim_map.mean(1).mean(1).mean(1)


class SSIM(torch.nn.Module):
    """SS-UIE public-repo SSIM implementation with modern tensor handling."""

    def __init__(self, window_size: int = 11, size_average: bool = True) -> None:
        super().__init__()
        self.window_size = window_size
        self.size_average = size_average
        self.channel = 0
        self.register_buffer("window", torch.empty(0), persistent=False)

    def forward(self, img1: torch.Tensor, img2: torch.Tensor) -> torch.Tensor:
        _, channel, _, _ = img1.size()
        if (
            self.window.numel() == 0
            or self.channel != channel
            or self.window.device != img1.device
            or self.window.dtype != img1.dtype
        ):
            self.window = create_window(self.window_size, channel, img1.device, img1.dtype)
            self.channel = channel
        return _ssim(img1, img2, self.window, self.window_size, channel, self.size_average)


def ssim(
    img1: torch.Tensor,
    img2: torch.Tensor,
    window_size: int = 11,
    size_average: bool = True,
) -> torch.Tensor:
    _, channel, _, _ = img1.size()
    window = create_window(window_size, channel, img1.device, img1.dtype)
    return _ssim(img1, img2, window, window_size, channel, size_average)
