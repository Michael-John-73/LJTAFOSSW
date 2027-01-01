"""GPU metrics for generated-image checks."""
from __future__ import annotations

import torch
import torch.nn.functional as F


@torch.inference_mode()
def bit_accuracy(features: torch.Tensor, key01: torch.Tensor) -> torch.Tensor:
    return ((features > 0) == key01.bool()).float().mean(dim=1)


@torch.inference_mode()
def psnr(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    x, y = a.double(), b.double()
    mse = (x - y).square().mean(dim=(1, 2, 3))
    value = 10 * torch.log10(255.0**2 / mse.clamp_min(1e-12))
    return torch.where(mse == 0, torch.full_like(value, torch.inf), value)


@torch.inference_mode()
def ssim(a: torch.Tensor, b: torch.Tensor, window: int = 7) -> torch.Tensor:
    """Match skimage's uniform-window SSIM, channel-wise, with data_range=255."""
    x = a.permute(0, 3, 1, 2).double()
    y = b.permute(0, 3, 1, 2).double()
    ux = F.avg_pool2d(x, window, stride=1)
    uy = F.avg_pool2d(y, window, stride=1)
    uxx = F.avg_pool2d(x.square(), window, stride=1)
    uyy = F.avg_pool2d(y.square(), window, stride=1)
    uxy = F.avg_pool2d(x * y, window, stride=1)
    correction = window**2 / (window**2 - 1)
    vx = correction * (uxx - ux.square())
    vy = correction * (uyy - uy.square())
    vxy = correction * (uxy - ux * uy)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    score = ((2 * ux * uy + c1) * (2 * vxy + c2)) / (
        (ux.square() + uy.square() + c1) * (vx + vy + c2)
    )
    return score.mean(dim=(1, 2, 3))
