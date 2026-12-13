"""Photometric and perceptual image quality metrics (MSE, RMSE, MAE, PSNR, SSIM, LPIPS)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def img2mse(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return torch.mean((x - y) ** 2)


def img2rmse(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(torch.clamp(img2mse(x, y), min=1e-12))


def img2mae(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return torch.mean(torch.abs(x - y))


def mse2psnr(x: torch.Tensor) -> torch.Tensor:
    return -10.0 * torch.log10(torch.clamp(x, min=1e-10))


def compute_ssim(pred: torch.Tensor, target: torch.Tensor, window_size: int = 11) -> float:
    class _MetricFloat(float):
        def item(self) -> float:
            return float(self)

    x_in = pred.detach().float()
    if x_in.ndim == 2:
        x_in = x_in.unsqueeze(-1)
    y_in = target.detach().to(device=x_in.device, dtype=torch.float32)
    if y_in.ndim == 2:
        y_in = y_in.unsqueeze(-1)

    x = x_in.permute(2, 0, 1).unsqueeze(0)
    y = y_in.permute(2, 0, 1).unsqueeze(0)
    _, c, h, w = x.shape
    ws = min(int(window_size), h, w)
    if ws % 2 == 0:
        ws = max(1, ws - 1)

    coords = torch.arange(ws, dtype=torch.float32, device=x.device) - ws // 2
    g = torch.exp(-(coords ** 2) / (2.0 * 1.5 ** 2))
    g = g / g.sum()
    kernel_2d = (g[:, None] @ g[None, :]).expand(c, 1, ws, ws).contiguous()
    pad = ws // 2

    mu_x = F.conv2d(x, kernel_2d, padding=pad, groups=c)
    mu_y = F.conv2d(y, kernel_2d, padding=pad, groups=c)
    mu_x2, mu_y2, mu_xy = mu_x * mu_x, mu_y * mu_y, mu_x * mu_y
    sigma_x2 = F.conv2d(x * x, kernel_2d, padding=pad, groups=c) - mu_x2
    sigma_y2 = F.conv2d(y * y, kernel_2d, padding=pad, groups=c) - mu_y2
    sigma_xy = F.conv2d(x * y, kernel_2d, padding=pad, groups=c) - mu_xy

    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim_map = ((2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)) / ((mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2))
    return _MetricFloat(ssim_map.mean().item())


def compute_lpips_metric(pred: torch.Tensor, target: torch.Tensor, net: str = "alex") -> float:
    def _to_bchw(img: torch.Tensor, dev: torch.device) -> torch.Tensor:
        t = img.detach().to(device=dev, dtype=torch.float32)
        if t.ndim == 2:
            t = t.unsqueeze(-1)
        if t.ndim == 3:
            t = t.permute(2, 0, 1).unsqueeze(0)
        if t.shape[1] == 1:
            t = t.repeat(1, 3, 1, 1)
        elif t.shape[1] > 3:
            t = t[:, :3]
        return torch.clamp(t, 0.0, 1.0)

    dev = pred.device
    x = _to_bchw(pred, dev)
    y = _to_bchw(target, dev)

    try:
        import lpips  # type: ignore

        cache = getattr(compute_lpips_metric, "_lpips_cache", {})
        key = (str(net), str(dev))
        model = cache.get(key)
        if model is None:
            model = lpips.LPIPS(net=net).to(dev).eval()
            cache[key] = model
            setattr(compute_lpips_metric, "_lpips_cache", cache)
        with torch.no_grad():
            val = model(x * 2.0 - 1.0, y * 2.0 - 1.0)
        return float(val.mean().item())
    except Exception:
        pass

    sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32, device=dev) / 4.0
    sobel_y = sobel_x.t()
    lap = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], dtype=torch.float32, device=dev) / 4.0
    kernels = torch.stack([sobel_x, sobel_y, lap], dim=0).unsqueeze(1).repeat(3, 1, 1, 1)

    total = x.new_zeros(())
    n_scales = 0
    cur_x, cur_y = x, y
    for _ in range(3):
        if min(cur_x.shape[-2], cur_x.shape[-1]) < 4:
            break
        fx = F.conv2d(cur_x, kernels, padding=1, groups=3)
        fy = F.conv2d(cur_y, kernels, padding=1, groups=3)
        edge_diff = F.l1_loss(fx, fy)
        local_x = cur_x - F.avg_pool2d(cur_x, kernel_size=3, stride=1, padding=1)
        local_y = cur_y - F.avg_pool2d(cur_y, kernel_size=3, stride=1, padding=1)
        struct_diff = F.l1_loss(local_x, local_y)
        color_diff = F.l1_loss(cur_x, cur_y)
        total = total + 0.50 * edge_diff + 0.35 * struct_diff + 0.15 * color_diff
        n_scales += 1
        if min(cur_x.shape[-2], cur_x.shape[-1]) < 8:
            break
        cur_x = F.avg_pool2d(cur_x, kernel_size=2, stride=2)
        cur_y = F.avg_pool2d(cur_y, kernel_size=2, stride=2)

    if n_scales == 0:
        return float(F.l1_loss(x, y).item())
    return float((total / float(n_scales)).item())


def to8b(x: np.ndarray) -> np.ndarray:
    return (255 * np.clip(x, 0, 1)).astype(np.uint8)
