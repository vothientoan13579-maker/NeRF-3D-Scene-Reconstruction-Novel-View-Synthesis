"""Positional/Hash embeddings, SE(3) pose residuals, OccupancyGrid, and NeRF MLP."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .rays import contract_coords


def _unwrap_compiled(net):
    if net is None:
        return None
    while hasattr(net, "_orig_mod"):
        net = net._orig_mod
    return net


class Embedder(nn.Module):
    def __init__(self, input_dims: int = 3, num_freqs: int = 10, include_input: bool = True, pad_to: int = 16):
        super().__init__()
        self.input_dims = int(input_dims)
        self.num_freqs = int(num_freqs)
        self.include_input = bool(include_input)
        self.pad_to = int(pad_to)
        if self.num_freqs > 0:
            bands = 2.0 ** torch.linspace(0.0, self.num_freqs - 1, steps=self.num_freqs)
        else:
            bands = torch.empty(0, dtype=torch.float32)
        self.register_buffer("freq_bands", bands, persistent=False)

        raw_dim = (self.input_dims if self.include_input else 0) + 2 * self.num_freqs * self.input_dims
        self.raw_out_dim = raw_dim
        self.pad_dim = (self.pad_to - (raw_dim % self.pad_to)) % self.pad_to if self.pad_to > 1 else 0
        self.out_dim = raw_dim + self.pad_dim

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if self.num_freqs > 0:
            scaled = inputs.unsqueeze(-2) * self.freq_bands.to(device=inputs.device, dtype=inputs.dtype).unsqueeze(-1)
            trig = torch.stack((torch.sin(scaled), torch.cos(scaled)), dim=-2).reshape(*inputs.shape[:-1], -1)
            out = torch.cat((inputs, trig), dim=-1) if self.include_input else trig
        else:
            out = inputs if self.include_input else inputs[..., :0]
        if self.pad_dim > 0:
            out = F.pad(out, (0, self.pad_dim))
        return out


class HashEmbedder(nn.Module):
    def __init__(
        self,
        num_levels: int = 16,
        features_per_level: int = 2,
        log2_hashmap_size: int = 16,
        base_res: int = 16,
        finest_res: int = 512,
        bound: float = 2.0,
        include_input: bool = True,
        pad_to: int = 16,
    ):
        super().__init__()
        self.num_levels = int(num_levels)
        self.features_per_level = int(features_per_level)
        self.log2_hashmap_size = int(log2_hashmap_size)
        self.hashmap_size = 1 << self.log2_hashmap_size
        self.base_res = int(base_res)
        self.finest_res = int(finest_res)
        self.bound = float(bound)
        self.include_input = bool(include_input)
        self.pad_to = int(pad_to)

        if self.num_levels > 1:
            growth = float(np.exp((np.log(self.finest_res) - np.log(self.base_res)) / (self.num_levels - 1)))
        else:
            growth = 1.0
        resolutions = [int(np.floor(self.base_res * (growth ** lvl))) for lvl in range(self.num_levels)]
        self.register_buffer("resolutions", torch.tensor(resolutions, dtype=torch.float32), persistent=False)
        self.register_buffer(
            "level_offsets",
            torch.arange(self.num_levels, dtype=torch.long) * self.hashmap_size,
            persistent=False,
        )
        corners = torch.tensor(
            [[dx, dy, dz] for dx in (0, 1) for dy in (0, 1) for dz in (0, 1)],
            dtype=torch.long,
        )
        self.register_buffer("corner_offsets", corners, persistent=False)

        self.embeddings = nn.Embedding(self.num_levels * self.hashmap_size, self.features_per_level)
        nn.init.uniform_(self.embeddings.weight, -1e-4, 1e-4)

        raw_dim = (3 if self.include_input else 0) + self.num_levels * self.features_per_level
        self.raw_out_dim = raw_dim
        self.pad_dim = (self.pad_to - (raw_dim % self.pad_to)) % self.pad_to if self.pad_to > 1 else 0
        self.out_dim = raw_dim + self.pad_dim

    def _encode_chunk(self, flat_pts: torch.Tensor) -> torch.Tensor:
        x_norm = torch.clamp((flat_pts.float() + self.bound) / (2.0 * self.bound), 0.0, 1.0 - 1e-6)
        res = self.resolutions.to(device=flat_pts.device, dtype=torch.float32).view(1, self.num_levels, 1)
        scaled = x_norm.unsqueeze(1) * res
        x0 = torch.floor(scaled).long()
        w = scaled - x0.float()

        offsets = self.corner_offsets.to(device=flat_pts.device)
        corners = x0.unsqueeze(2) + offsets.view(1, 1, 8, 3)
        hashed = (
            (corners[..., 0] * 1)
            ^ (corners[..., 1] * 2654435761)
            ^ (corners[..., 2] * 805459861)
        ) & (self.hashmap_size - 1)
        hashed = hashed + self.level_offsets.to(device=flat_pts.device).view(1, self.num_levels, 1)
        corner_feats = self.embeddings(hashed)

        wx = torch.where(offsets[:, 0].view(1, 1, 8) == 0, 1.0 - w[..., 0:1], w[..., 0:1])
        wy = torch.where(offsets[:, 1].view(1, 1, 8) == 0, 1.0 - w[..., 1:2], w[..., 1:2])
        wz = torch.where(offsets[:, 2].view(1, 1, 8) == 0, 1.0 - w[..., 2:3], w[..., 2:3])
        weights = (wx * wy * wz).unsqueeze(-1).to(dtype=corner_feats.dtype)

        feats = (corner_feats * weights).sum(dim=2).reshape(flat_pts.shape[0], self.num_levels * self.features_per_level)
        feats = feats.to(dtype=flat_pts.dtype)
        out = torch.cat((flat_pts, feats), dim=-1) if self.include_input else feats
        if self.pad_dim > 0:
            out = F.pad(out, (0, self.pad_dim))
        return out

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        orig_shape = inputs.shape[:-1]
        flat = inputs.reshape(-1, 3)
        max_chunk = 65536
        if flat.shape[0] <= max_chunk:
            out_flat = self._encode_chunk(flat)
        else:
            out_flat = torch.cat([self._encode_chunk(flat[i : i + max_chunk]) for i in range(0, flat.shape[0], max_chunk)], dim=0)
        return out_flat.reshape(*orig_shape, self.out_dim)


def get_embedder(multires: int, i: int = 0, pad_to: int = 16, bound: float = 2.0):
    if i == -1:
        return nn.Identity(), 3
    if i == 0:
        eo = Embedder(input_dims=3, num_freqs=multires, include_input=True, pad_to=pad_to)
        return eo, eo.out_dim
    if i == 1:
        eo = HashEmbedder(bound=bound, pad_to=pad_to)
        return eo, eo.out_dim
    raise ValueError(f"Unsupported i_embed={i}; expected -1, 0, or 1.")


class PoseResidualSE3(nn.Module):
    def __init__(self, num_poses: int):
        super().__init__()
        self.num_poses = max(1, int(num_poses))
        self.r = nn.Parameter(torch.zeros((self.num_poses, 3), dtype=torch.float32))
        self.t = nn.Parameter(torch.zeros((self.num_poses, 3), dtype=torch.float32))

    def _rodrigues(self, w: torch.Tensor) -> torch.Tensor:
        theta2 = (w * w).sum(dim=-1, keepdim=True)
        theta = torch.sqrt(torch.clamp(theta2, min=1e-16))
        small = theta2 < 1e-8
        a = torch.where(small, 1.0 - theta2 / 6.0, torch.sin(theta) / theta).unsqueeze(-1)
        b = torch.where(small, 0.5 - theta2 / 24.0, (1.0 - torch.cos(theta)) / torch.clamp(theta2, min=1e-16)).unsqueeze(-1)

        zero = torch.zeros_like(w[..., 0])
        wx, wy, wz = w[..., 0], w[..., 1], w[..., 2]
        K = torch.stack(
            [
                torch.stack([zero, -wz, wy], dim=-1),
                torch.stack([wz, zero, -wx], dim=-1),
                torch.stack([-wy, wx, zero], dim=-1),
            ],
            dim=-2,
        )
        eye = torch.eye(3, dtype=w.dtype, device=w.device).expand_as(K)
        return eye + a * K + b * (K @ K)

    def get_delta_se3(self, pose_idx, device: torch.device | None = None, dtype: torch.dtype = torch.float32):
        idx_t = torch.as_tensor(pose_idx, dtype=torch.long, device=self.r.device)
        idx_t = torch.clamp(idx_t, 0, self.num_poses - 1)
        w = self.r[idx_t].float()
        dt = self.t[idx_t].float()
        R_delta = self._rodrigues(w)
        if device is not None:
            R_delta = R_delta.to(device=device, dtype=dtype)
            dt = dt.to(device=device, dtype=dtype)
        else:
            R_delta = R_delta.to(dtype=dtype)
            dt = dt.to(dtype=dtype)
        return R_delta, dt

    def forward(self, c2w: torch.Tensor, pose_idx=None) -> torch.Tensor:
        if pose_idx is None:
            return c2w
        c2w_f = c2w.float()
        R_delta, dt = self.get_delta_se3(pose_idx, device=c2w.device, dtype=torch.float32)
        R_new = R_delta @ c2w_f[..., :3, :3]
        t_new = (R_delta @ c2w_f[..., :3, 3:4]).squeeze(-1) + dt
        top = torch.cat([R_new, t_new.unsqueeze(-1)], dim=-1)
        if c2w.shape[-2] == 4:
            bottom = c2w_f[..., 3:4, :]
            out = torch.cat([top, bottom], dim=-2)
        else:
            out = top
        return out.to(dtype=c2w.dtype)

    def transform_rays(self, rays_o: torch.Tensor, rays_d: torch.Tensor, pose_idx=None):
        if pose_idx is None:
            return rays_o, rays_d
        R_delta, dt = self.get_delta_se3(pose_idx, device=rays_o.device, dtype=torch.float32)
        ro_f = rays_o.float()
        rd_f = rays_d.float()
        if R_delta.ndim == 2:
            ro_new = ro_f @ R_delta.T + dt
            rd_new = rd_f @ R_delta.T
        else:
            ro_new = torch.bmm(R_delta, ro_f.unsqueeze(-1)).squeeze(-1) + dt
            rd_new = torch.bmm(R_delta, rd_f.unsqueeze(-1)).squeeze(-1)
        return ro_new.to(dtype=rays_o.dtype), rd_new.to(dtype=rays_d.dtype)


class NeRF(nn.Module):
    def __init__(
        self,
        D: int = 8,
        W: int = 256,
        input_ch: int = 3,
        input_ch_views: int = 3,
        output_ch: int = 4,
        skips=(4,),
        use_viewdirs: bool = False,
        input_ch_appear: int = 0,
    ):
        super().__init__()
        self.D = int(D)
        self.W = int(W)
        self.input_ch = int(input_ch)
        self.input_ch_views = int(input_ch_views)
        self.input_ch_appear = int(input_ch_appear)
        self.output_ch = int(output_ch)
        self.skips = {int(s) for s in skips if 0 <= int(s) < self.D - 1}
        self.use_viewdirs = bool(use_viewdirs)

        self.pts_linears = nn.ModuleList(
            [nn.Linear(self.input_ch, self.W)]
            + [
                nn.Linear(self.W + self.input_ch, self.W)
                if i in self.skips
                else nn.Linear(self.W, self.W)
                for i in range(self.D - 1)
            ]
        )
        self.views_linears = nn.ModuleList(
            [nn.Linear(self.input_ch_views + self.input_ch_appear + self.W, self.W // 2)]
        )
        if self.use_viewdirs:
            self.feature_linear = nn.Linear(self.W, self.W)
            self.alpha_linear = nn.Linear(self.W, 1)
            self.rgb_linear = nn.Linear(self.W // 2, 3)
        else:
            self.output_linear = nn.Linear(self.W, self.output_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_pts = x[..., : self.input_ch]
        h = input_pts
        for i, layer in enumerate(self.pts_linears):
            h = F.relu_(layer(h))
            if i in self.skips:
                h = torch.cat([input_pts, h], dim=-1)
        if self.use_viewdirs:
            alpha = self.alpha_linear(h)
            input_cond = x[..., self.input_ch :]
            expected_cond = self.input_ch_views + self.input_ch_appear
            if input_cond.shape[-1] < expected_cond:
                input_cond = F.pad(input_cond, (0, expected_cond - input_cond.shape[-1]))
            elif input_cond.shape[-1] > expected_cond:
                input_cond = input_cond[..., :expected_cond]
            h = torch.cat([self.feature_linear(h), input_cond], dim=-1)
            for layer in self.views_linears:
                h = F.relu_(layer(h))
            return torch.cat([self.rgb_linear(h), alpha], dim=-1)
        return self.output_linear(h)


class OccupancyGrid(nn.Module):
    def __init__(
        self,
        resolution: int = 128,
        bound: float = 1.5,
        decay: float = 0.95,
        density_thresh: float = 1e-3,
        contracted: bool = False,
    ):
        super().__init__()
        self.resolution = int(resolution)
        self.bound = float(bound)
        self.decay = float(decay)
        self.density_thresh = float(density_thresh)
        self.contracted = bool(contracted)
        self.register_buffer(
            "density_grid",
            torch.zeros((self.resolution, self.resolution, self.resolution), dtype=torch.float32),
        )
        self.register_buffer(
            "occ_grid",
            torch.zeros((self.resolution, self.resolution, self.resolution), dtype=torch.bool),
        )
        self.register_buffer("initialized", torch.tensor(False, dtype=torch.bool))
        self._active = False

    def _refresh_active(self) -> None:
        self._active = bool(self.initialized.item() and self.occ_grid.any().item())

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        self._refresh_active()

    @property
    def is_active(self) -> bool:
        return self._active

    def query(self, pts: torch.Tensor) -> torch.Tensor:
        if not self._active:
            return torch.ones(pts.shape[:-1], dtype=torch.bool, device=pts.device)
        norm = (pts.float() + self.bound) / (2.0 * self.bound)
        in_bounds = (norm >= 0.0).all(dim=-1) & (norm < 1.0).all(dim=-1)
        idx = torch.clamp((norm * float(self.resolution)).long(), 0, self.resolution - 1)
        occ = self.occ_grid[idx[..., 0], idx[..., 1], idx[..., 2]]
        return torch.where(in_bounds, occ, torch.ones_like(occ))

    def is_occupied(self, pts: torch.Tensor) -> torch.Tensor:
        return self.query(pts)

    @torch.no_grad()
    def update(
        self,
        eval_fn,
        network_fn=None,
        threshold: float | None = None,
        decay: float | None = None,
        coarse_stride: int | None = None,
        chunk: int = 65536,
        use_viewdirs: bool = False,
    ) -> float:
        dev = self.occ_grid.device
        thresh = float(self.density_thresh if threshold is None else threshold)
        dec = float(self.decay if decay is None else decay)

        if coarse_stride is None:
            if self.resolution <= 64 or dev.type == "cuda":
                stride = 1
            elif dev.type in ("mps", "xpu"):
                stride = 2
            else:
                stride = 4
        else:
            stride = max(1, int(coarse_stride))
        if self.resolution % stride != 0:
            stride = 1
        r_eval = self.resolution // stride

        step = (2.0 * self.bound) / float(r_eval)
        coords_1d = torch.linspace(-self.bound + 0.5 * step, self.bound - 0.5 * step, r_eval, device=dev, dtype=torch.float32)
        gx, gy, gz = torch.meshgrid(coords_1d, coords_1d, coords_1d, indexing="ij")
        pts = torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3)
        pts = pts + (torch.rand_like(pts) - 0.5) * step

        if self.contracted:
            mag = torch.linalg.vector_norm(pts, dim=-1, keepdim=True)
            safe_mag = torch.clamp(mag, min=1e-8)
            inv_scale = torch.where(
                mag <= 1.0,
                torch.ones_like(mag),
                (1.0 / torch.clamp(2.0 - mag, min=1e-3)) / safe_mag,
            )
            pts_eval = pts * inv_scale
        else:
            pts_eval = pts

        need_vd = use_viewdirs
        if network_fn is not None:
            raw_net = _unwrap_compiled(network_fn)
            need_vd = bool(getattr(raw_net, "use_viewdirs", use_viewdirs))

        sigmas = []
        n_total = pts_eval.shape[0]
        for i in range(0, n_total, int(chunk)):
            pts_c = pts_eval[i : i + int(chunk)]
            if network_fn is not None:
                vd_c = torch.zeros((pts_c.shape[0], 3), dtype=torch.float32, device=dev) if need_vd else None
                out = eval_fn(pts_c.unsqueeze(1), vd_c, network_fn)
                sig = F.relu(out[..., -1].reshape(-1).float())
            else:
                out = eval_fn(pts_c)
                if out.ndim >= 2 and out.shape[-1] >= 4:
                    sig = F.relu(out[..., -1].reshape(-1).float())
                else:
                    sig = F.relu(out.reshape(-1).float())
            sigmas.append(sig)

        sigma_grid = torch.cat(sigmas, dim=0).reshape(r_eval, r_eval, r_eval)
        if stride > 1:
            sigma_grid = (
                sigma_grid.repeat_interleave(stride, dim=0)
                .repeat_interleave(stride, dim=1)
                .repeat_interleave(stride, dim=2)
            )

        if not bool(self.initialized.item()):
            self.density_grid.copy_(sigma_grid)
            self.initialized.fill_(True)
        else:
            self.density_grid.mul_(dec)
            torch.maximum(self.density_grid, sigma_grid, out=self.density_grid)

        raw_occ = (self.density_grid > thresh).float()
        dilated = F.max_pool3d(raw_occ.unsqueeze(0).unsqueeze(0), kernel_size=3, stride=1, padding=1)[0, 0] > 0.5
        self.occ_grid.copy_(dilated)
        self._refresh_active()
        return float(self.occ_grid.float().mean().item())


def batchify(fn, chunk: int | None):
    if chunk is None or chunk <= 0:
        return fn
    return lambda inputs: torch.cat([fn(inputs[i : i + chunk]) for i in range(0, inputs.shape[0], chunk)], dim=0)


def run_network(
    inputs: torch.Tensor,
    viewdirs: torch.Tensor | None,
    fn,
    embed_fn,
    embeddirs_fn,
    netchunk: int = 1024 * 32,
    appear_codes: torch.Tensor | None = None,
    scene_contraction: bool = False,
    occ_mask: torch.Tensor | None = None,
):
    pts_in = contract_coords(inputs) if scene_contraction else inputs
    lead_shape = list(inputs.shape[:-1])
    pts_flat = pts_in.reshape(-1, inputs.shape[-1])
    n_total = pts_flat.shape[0]
    step = int(netchunk) if (netchunk is not None and int(netchunk) > 0) else max(1, n_total)

    embedded_dirs = None
    pts_per_ray = 1
    if viewdirs is not None and embeddirs_fn is not None:
        embedded_dirs = embeddirs_fn(viewdirs)
        if appear_codes is not None:
            ac = appear_codes.to(device=embedded_dirs.device, dtype=embedded_dirs.dtype)
            if ac.ndim == 1:
                ac = ac.unsqueeze(0).expand(embedded_dirs.shape[0], -1)
            embedded_dirs = torch.cat([embedded_dirs, ac], dim=-1)
        n_rays = max(1, int(viewdirs.shape[0]))
        pts_per_ray = max(1, n_total // n_rays)

    if occ_mask is not None:
        flat_mask = occ_mask.reshape(-1)
        occ_idx = torch.nonzero(flat_mask, as_tuple=False).squeeze(-1)
        if occ_idx.numel() > 0 and occ_idx.numel() < n_total:
            occ_pts = pts_flat[occ_idx]
            occ_ray_idx = occ_idx // pts_per_ray
            chunks_out = []
            for i in range(0, occ_pts.shape[0], step):
                emb_p = embed_fn(occ_pts[i : i + step])
                if embedded_dirs is not None:
                    emb_d = embedded_dirs[occ_ray_idx[i : i + step]].to(device=emb_p.device, dtype=emb_p.dtype)
                    emb_in = torch.cat([emb_p, emb_d], dim=-1)
                else:
                    emb_in = emb_p
                chunks_out.append(fn(emb_in))
            occ_out = torch.cat(chunks_out, dim=0)
            out_ch = occ_out.shape[-1]
            outputs_flat = occ_out.new_zeros((n_total, out_ch))
            if out_ch >= 4:
                outputs_flat[:, 3] = -1e4
            outputs_flat[occ_idx] = occ_out
            return torch.reshape(outputs_flat, lead_shape + [out_ch])

    chunks_out = []
    for i in range(0, n_total, step):
        end = min(n_total, i + step)
        emb_p = embed_fn(pts_flat[i:end])
        if embedded_dirs is not None:
            if pts_per_ray == 1:
                emb_d = embedded_dirs[i:end]
            else:
                ray_idx = torch.arange(i, end, device=pts_flat.device) // pts_per_ray
                emb_d = embedded_dirs[ray_idx]
            emb_in = torch.cat([emb_p, emb_d.to(device=emb_p.device, dtype=emb_p.dtype)], dim=-1)
        else:
            emb_in = emb_p
        chunks_out.append(fn(emb_in))

    outputs_flat = torch.cat(chunks_out, dim=0) if len(chunks_out) > 1 else chunks_out[0]
    return torch.reshape(outputs_flat, lead_shape + [outputs_flat.shape[-1]])
