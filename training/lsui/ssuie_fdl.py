from __future__ import annotations

import torch
import torch.nn as nn


class FDL(nn.Module):
    """Frequency domain learning loss used by the public SS-UIE code."""

    def __init__(
        self,
        loss_weight: float = 1.0,
        alpha: float = 1.0,
        patch_factor: int = 1,
        ave_spectrum: bool = False,
        log_matrix: bool = False,
        batch_matrix: bool = False,
    ) -> None:
        super().__init__()
        self.loss_weight = loss_weight
        self.alpha = alpha
        self.patch_factor = patch_factor
        self.ave_spectrum = ave_spectrum
        self.log_matrix = log_matrix
        self.batch_matrix = batch_matrix

    @staticmethod
    def rfft(tensor: torch.Tensor) -> torch.Tensor:
        freq = torch.fft.fft2(tensor, dim=(-2, -1), norm="ortho")
        return torch.stack((freq.real, freq.imag), -1)

    def tensor2freq(self, tensor: torch.Tensor) -> torch.Tensor:
        patch_factor = self.patch_factor
        _, _, height, width = tensor.shape
        if height % patch_factor != 0 or width % patch_factor != 0:
            raise ValueError("Patch factor should divide image height and width")
        patch_height = height // patch_factor
        patch_width = width // patch_factor
        patches = []
        for i in range(patch_factor):
            for j in range(patch_factor):
                patches.append(
                    tensor[
                        :,
                        :,
                        i * patch_height : (i + 1) * patch_height,
                        j * patch_width : (j + 1) * patch_width,
                    ]
                )
        return self.rfft(torch.stack(patches, 1))

    def loss_formulation(
        self,
        recon_freq: torch.Tensor,
        real_freq: torch.Tensor,
        matrix: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if matrix is not None:
            weight_matrix = matrix.detach()
        else:
            matrix_tmp = (recon_freq - real_freq) ** 2
            matrix_tmp = torch.sqrt(matrix_tmp[..., 0] + matrix_tmp[..., 1]) ** self.alpha
            if self.log_matrix:
                matrix_tmp = torch.log(matrix_tmp + 1.0)

            if self.batch_matrix:
                matrix_tmp = matrix_tmp / matrix_tmp.max().clamp_min(1e-12)
            else:
                denom = matrix_tmp.max(-1).values.max(-1).values[:, :, :, None, None].clamp_min(1e-12)
                matrix_tmp = matrix_tmp / denom

            matrix_tmp = torch.nan_to_num(matrix_tmp, nan=0.0, posinf=1.0, neginf=0.0)
            weight_matrix = torch.clamp(matrix_tmp, min=0.0, max=1.0).detach()

        freq_distance = (recon_freq - real_freq) ** 2
        freq_distance = freq_distance[..., 0] + freq_distance[..., 1]
        return torch.mean(weight_matrix * freq_distance)

    def forward(self, pred: torch.Tensor, target: torch.Tensor, matrix: torch.Tensor | None = None) -> torch.Tensor:
        pred_freq = self.tensor2freq(pred)
        target_freq = self.tensor2freq(target)

        if self.ave_spectrum:
            pred_freq = torch.mean(pred_freq, 0, keepdim=True)
            target_freq = torch.mean(target_freq, 0, keepdim=True)

        return self.loss_formulation(pred_freq, target_freq, matrix) * self.loss_weight
