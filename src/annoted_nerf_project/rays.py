"""Camera ray generation, NDC projection, and Mip-NeRF 360 spatial contraction."""

from __future__ import annotations

import numpy as np
import torch


def get_rays(H: int, W: int, K, c2w: torch.Tensor):
    dev, dtype = c2w.device, c2w.dtype
    K_t = torch.as_tensor(K, dtype=dtype, device=dev)
    i, j = torch.meshgrid(
        torch.arange(W, dtype=dtype, device=dev),
        torch.arange(H, dtype=dtype, device=dev),
        indexing="xy",
    )
    dirs = torch.stack(
        [(i - K_t[0, 2]) / K_t[0, 0], -(j - K_t[1, 2]) / K_t[1, 1], -torch.ones_like(i)],
        dim=-1,
    )
    rays_d = dirs @ c2w[:3, :3].T
    rays_o = c2w[:3, 3].expand(rays_d.shape)
    return rays_o, rays_d


def get_rays_np(H: int, W: int, K: np.ndarray, c2w: np.ndarray):
    K_f = np.asarray(K, dtype=np.float32)
    c2w_f = np.asarray(c2w, dtype=np.float32)
    i, j = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32), indexing="xy")
    dirs = np.stack([(i - K_f[0, 2]) / K_f[0, 0], -(j - K_f[1, 2]) / K_f[1, 1], -np.ones_like(i)], axis=-1)
    rays_d = (dirs @ c2w_f[:3, :3].T).astype(np.float32, copy=False)
    rays_o = np.broadcast_to(c2w_f[:3, 3], rays_d.shape)
    return rays_o, rays_d


def ndc_rays(H: int, W: int, focal: float, near: float, rays_o: torch.Tensor, rays_d: torch.Tensor):
    dz = rays_d[..., 2]
    dz_sign = torch.where(dz >= 0.0, 1.0, -1.0)
    safe_dz = torch.where(dz.abs() < 1e-8, dz_sign * 1e-8, dz)
    t = -(near + rays_o[..., 2]) / safe_dz
    rays_o = rays_o + t[..., None] * rays_d
    oz = rays_o[..., 2]
    oz_sign = torch.where(oz >= 0.0, 1.0, -1.0)
    safe_oz = torch.where(oz.abs() < 1e-8, oz_sign * 1e-8, oz)

    fx_scale = -1.0 / (W / (2.0 * focal))
    fy_scale = -1.0 / (H / (2.0 * focal))
    o0 = fx_scale * rays_o[..., 0] / safe_oz
    o1 = fy_scale * rays_o[..., 1] / safe_oz
    o2 = 1.0 + 2.0 * near / safe_oz
    d0 = fx_scale * (rays_d[..., 0] / safe_dz - rays_o[..., 0] / safe_oz)
    d1 = fy_scale * (rays_d[..., 1] / safe_dz - rays_o[..., 1] / safe_oz)
    d2 = -2.0 * near / safe_oz
    return torch.stack([o0, o1, o2], dim=-1), torch.stack([d0, d1, d2], dim=-1)


def ndc_rays_np(H: int, W: int, focal: float, near: float, rays_o: np.ndarray, rays_d: np.ndarray):
    ro = np.asarray(rays_o, dtype=np.float32)
    rd = np.asarray(rays_d, dtype=np.float32)
    dz = rd[..., 2]
    safe_dz = np.where(np.abs(dz) < 1e-8, np.where(dz >= 0.0, 1e-8, -1e-8), dz)
    t = -(float(near) + ro[..., 2]) / safe_dz
    ro = ro + t[..., None] * rd
    oz = ro[..., 2]
    safe_oz = np.where(np.abs(oz) < 1e-8, np.where(oz >= 0.0, 1e-8, -1e-8), oz)

    fx_scale = -1.0 / (W / (2.0 * float(focal)))
    fy_scale = -1.0 / (H / (2.0 * float(focal)))
    o0 = fx_scale * ro[..., 0] / safe_oz
    o1 = fy_scale * ro[..., 1] / safe_oz
    o2 = 1.0 + 2.0 * float(near) / safe_oz
    d0 = fx_scale * (rd[..., 0] / safe_dz - ro[..., 0] / safe_oz)
    d1 = fy_scale * (rd[..., 1] / safe_dz - ro[..., 1] / safe_oz)
    d2 = -2.0 * float(near) / safe_oz
    return (
        np.stack([o0, o1, o2], axis=-1).astype(np.float32),
        np.stack([d0, d1, d2], axis=-1).astype(np.float32),
    )


def contract_coords(x: torch.Tensor, order: float | None = None) -> torch.Tensor:
    x_f = x.float()
    ord_val = 2 if order is None else order
    mag = torch.linalg.vector_norm(x_f, ord=ord_val, dim=-1, keepdim=True)
    safe_mag = torch.clamp(mag, min=1e-8)
    scale = torch.where(mag <= 1.0, torch.ones_like(mag), (2.0 - 1.0 / safe_mag) / safe_mag)
    return (x_f * scale).to(x.dtype)
