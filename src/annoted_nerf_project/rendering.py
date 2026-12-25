"""Volume rendering equations, distortion regularizer, importance sampling, and path renderer."""

from __future__ import annotations

import contextlib
import os

import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from .rays import contract_coords, get_rays, ndc_rays
from .runtime import get_autocast_context


def _fp32_autocast(dev: torch.device):
    if dev.type in ("cuda", "xpu"):
        return torch.amp.autocast(device_type=dev.type, enabled=False)
    return contextlib.nullcontext()


def normalize_disparity_maps(disps: np.ndarray, upper_percentile: float = 99.5) -> np.ndarray:
    clean = np.nan_to_num(np.asarray(disps, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    clean = np.maximum(clean, 0.0)
    pos = clean[clean > 0.0]
    if pos.size == 0:
        return np.zeros_like(clean, dtype=np.float32)
    hi = float(np.percentile(pos, upper_percentile)) if pos.size >= 16 else float(np.max(pos))
    if hi <= 1e-8:
        hi = float(np.max(pos))
    if hi <= 1e-8:
        return np.zeros_like(clean, dtype=np.float32)
    return np.clip(clean / hi, 0.0, 1.0).astype(np.float32)


def compute_distortion_loss(weights: torch.Tensor, z_vals: torch.Tensor) -> torch.Tensor:
    dev = weights.device
    with _fp32_autocast(dev):
        w = weights.float()
        z = z_vals.float()
        if z.shape[-1] < 2:
            return w.sum() * 0.0

        z_min = z[..., :1]
        z_max = z[..., -1:]
        s = (z - z_min) / torch.clamp(z_max - z_min, min=1e-6)
        mids = 0.5 * (s[..., 1:] + s[..., :-1])
        edges = torch.cat([s[..., :1], mids, s[..., -1:]], dim=-1)
        m = 0.5 * (edges[..., 1:] + edges[..., :-1])
        delta = torch.clamp(edges[..., 1:] - edges[..., :-1], min=0.0)

        w_cum = torch.cumsum(w, dim=-1)
        wm_cum = torch.cumsum(w * m, dim=-1)
        zeros = torch.zeros_like(w[..., :1])
        w_before = torch.cat([zeros, w_cum[..., :-1]], dim=-1)
        wm_before = torch.cat([zeros, wm_cum[..., :-1]], dim=-1)

        pair_term = 2.0 * torch.sum(w * (m * w_before - wm_before), dim=-1)
        self_term = (1.0 / 3.0) * torch.sum((w * w) * delta, dim=-1)
        ray_dist = torch.clamp(pair_term + self_term, min=0.0)
        return ray_dist.mean()


def raw2outputs(raw: torch.Tensor, z_vals: torch.Tensor, rays_d: torch.Tensor, raw_noise_std: float = 0.0, white_bkgd: bool = False):
    dev = z_vals.device
    with _fp32_autocast(dev):
        raw = raw.float()
        z_vals = z_vals.float()
        rays_d = rays_d.float()

        dists = z_vals[..., 1:] - z_vals[..., :-1]
        far_inf = torch.tensor([1e10], device=dev, dtype=torch.float32).expand(dists[..., :1].shape)
        dists = torch.cat([dists, far_inf], dim=-1) * torch.norm(rays_d[..., None, :], dim=-1)

        rgb = torch.sigmoid(raw[..., :3])
        noise = torch.randn(raw[..., 3].shape, device=dev, dtype=torch.float32) * raw_noise_std if raw_noise_std > 0.0 else 0.0
        alpha = 1.0 - torch.exp(-F.relu(raw[..., 3] + noise) * dists)
        ones_lead = torch.ones_like(alpha[..., :1])
        transmittance = torch.cumprod(torch.cat([ones_lead, 1.0 - alpha + 1e-10], dim=-1), dim=-1)[..., :-1]
        weights = alpha * transmittance

        rgb_map = torch.sum(weights[..., None] * rgb, dim=-2)
        depth_map = torch.sum(weights * z_vals, dim=-1)
        acc_map = torch.sum(weights, dim=-1)
        safe_acc = torch.clamp(acc_map, min=1e-10)
        mean_depth = torch.clamp(depth_map / safe_acc, min=1e-10)
        disp_map = torch.where(acc_map > 1e-4, 1.0 / mean_depth, torch.zeros_like(acc_map))
        if white_bkgd:
            rgb_map = rgb_map + (1.0 - acc_map[..., None])
    return rgb_map, disp_map, acc_map, weights, depth_map


def sample_pdf(bins: torch.Tensor, weights: torch.Tensor, N_samples: int, det: bool = False) -> torch.Tensor:
    dev = weights.device
    with _fp32_autocast(dev):
        bins = bins.float()
        weights = torch.clamp(weights.float(), min=0.0) + 1e-5
        pdf = weights / torch.sum(weights, dim=-1, keepdim=True)
        cdf = torch.cat([torch.zeros_like(pdf[..., :1]), torch.cumsum(pdf, dim=-1)], dim=-1)

        if det:
            u = torch.linspace(0.0, 1.0, steps=N_samples, device=dev, dtype=torch.float32).expand(
                list(cdf.shape[:-1]) + [N_samples]
            )
        else:
            u = torch.rand(list(cdf.shape[:-1]) + [N_samples], device=dev, dtype=torch.float32)
        u = u.contiguous()

        try:
            inds = torch.searchsorted(cdf, u, right=True)
        except (NotImplementedError, RuntimeError):
            inds = torch.searchsorted(cdf.cpu(), u.cpu(), right=True).to(dev)

        inds_g = torch.stack([torch.clamp(inds - 1, min=0), torch.clamp(inds, max=cdf.shape[-1] - 1)], dim=-1)
        matched_shape = [*inds_g.shape[:-1], cdf.shape[-1]]
        cdf_g = torch.gather(cdf.unsqueeze(-2).expand(matched_shape), -1, inds_g)
        bins_g = torch.gather(bins.unsqueeze(-2).expand(matched_shape), -1, inds_g)

        denom = cdf_g[..., 1] - cdf_g[..., 0]
        denom = torch.where(denom < 1e-5, torch.ones_like(denom), denom)
        t = (u - cdf_g[..., 0]) / denom
        return bins_g[..., 0] + t * (bins_g[..., 1] - bins_g[..., 0])


def render_rays(
    ray_batch: torch.Tensor,
    network_fn,
    network_query_fn,
    N_samples: int,
    lindisp: bool = False,
    perturb: float = 0.0,
    N_importance: int = 0,
    network_fine=None,
    white_bkgd: bool = False,
    raw_noise_std: float = 0.0,
    occ_grid=None,
    occupancy_grid=None,
    scene_contraction: bool = False,
    appear_codes: torch.Tensor | None = None,
):
    dev = ray_batch.device
    N_rays = ray_batch.shape[0]
    rays_o, rays_d = ray_batch[:, 0:3], ray_batch[:, 3:6]
    viewdirs = ray_batch[:, 8:11] if ray_batch.shape[-1] >= 11 else None
    bounds = torch.reshape(ray_batch[..., 6:8], [-1, 1, 2])
    near, far = bounds[..., 0], bounds[..., 1]

    t_vals = torch.linspace(0.0, 1.0, steps=N_samples, device=dev, dtype=torch.float32)
    z_vals = (
        near * (1.0 - t_vals) + far * t_vals
        if not lindisp
        else 1.0 / (1.0 / torch.clamp(near, min=1e-8) * (1.0 - t_vals) + 1.0 / torch.clamp(far, min=1e-8) * t_vals)
    )
    z_vals = z_vals.expand([N_rays, N_samples])

    if perturb > 0.0:
        mids = 0.5 * (z_vals[..., 1:] + z_vals[..., :-1])
        upper = torch.cat([mids, z_vals[..., -1:]], dim=-1)
        lower = torch.cat([z_vals[..., :1], mids], dim=-1)
        z_vals = lower + (upper - lower) * torch.rand(z_vals.shape, device=dev, dtype=torch.float32)

    active_occ = occupancy_grid if occupancy_grid is not None else occ_grid

    def _eval_points(pts_tensor: torch.Tensor, target_net):
        occ_mask = None
        if active_occ is not None and getattr(active_occ, "is_active", False):
            pts_occ = contract_coords(pts_tensor) if scene_contraction else pts_tensor
            cand_mask = active_occ.query(pts_occ)
            if torch.any(cand_mask):
                occ_mask = cand_mask
            elif not torch.is_grad_enabled():
                raw_empty = pts_tensor.new_zeros((*pts_tensor.shape[:-1], 4))
                raw_empty[..., 3] = -1e4
                return raw_empty
        if occ_mask is None and appear_codes is None:
            return network_query_fn(pts_tensor, viewdirs, target_net)
        return network_query_fn(pts_tensor, viewdirs, target_net, appear_codes=appear_codes, occ_mask=occ_mask)

    pts = rays_o[..., None, :] + rays_d[..., None, :] * z_vals[..., :, None]
    raw = _eval_points(pts, network_fn)
    rgb_map, disp_map, acc_map, weights, _ = raw2outputs(
        raw, z_vals, rays_d, raw_noise_std=raw_noise_std, white_bkgd=white_bkgd
    )
    dist_loss = compute_distortion_loss(weights, z_vals)

    ret = {}
    if N_importance > 0:
        ret["rgb0"] = rgb_map
        ret["acc0"] = acc_map
        z_samples = sample_pdf(
            0.5 * (z_vals[..., 1:] + z_vals[..., :-1]),
            weights[..., 1:-1],
            N_importance,
            det=(perturb == 0.0),
        ).detach()
        z_vals, _ = torch.sort(torch.cat([z_vals, z_samples], dim=-1), dim=-1)
        pts = rays_o[..., None, :] + rays_d[..., None, :] * z_vals[..., :, None]
        raw = _eval_points(pts, network_fn if network_fine is None else network_fine)
        rgb_map, disp_map, acc_map, weights_fine, _ = raw2outputs(
            raw, z_vals, rays_d, raw_noise_std=raw_noise_std, white_bkgd=white_bkgd
        )
        dist_loss = dist_loss + compute_distortion_loss(weights_fine, z_vals)

    ret.update({"rgb_map": rgb_map, "disp_map": disp_map, "acc_map": acc_map, "dist_loss": dist_loss})
    return ret


def batchify_rays(rays_flat: torch.Tensor, chunk: int = 1024 * 8, **kwargs) -> dict:
    n_total = int(rays_flat.shape[0])
    if n_total == 0:
        return {}
    cur_chunk = max(1, int(chunk))
    oom_cls = getattr(torch, "OutOfMemoryError", getattr(torch.cuda, "OutOfMemoryError", RuntimeError))

    while True:
        all_ret: dict[str, list[torch.Tensor]] = {}
        chunk_weights: list[int] = []
        try:
            for i in range(0, n_total, cur_chunk):
                sub_kwargs = dict(kwargs)
                if sub_kwargs.get("appear_codes") is not None:
                    sub_kwargs["appear_codes"] = sub_kwargs["appear_codes"][i : i + cur_chunk]
                ret = render_rays(rays_flat[i : i + cur_chunk], **sub_kwargs)
                chunk_weights.append(min(cur_chunk, n_total - i))
                for k, v in ret.items():
                    all_ret.setdefault(k, []).append(v)

            total_w = float(max(1, sum(chunk_weights)))
            out = {}
            for k, vals in all_ret.items():
                if vals[0].ndim == 0:
                    w_sum = sum(v * float(w) for v, w in zip(vals, chunk_weights))
                    out[k] = w_sum / total_w
                else:
                    out[k] = torch.cat(vals, dim=0)
            return out
        except (oom_cls, RuntimeError) as exc:
            is_oom = isinstance(exc, oom_cls) or ("out of memory" in str(exc).lower())
            if not is_oom:
                raise
            del all_ret
            if rays_flat.device.type == "cuda":
                torch.cuda.empty_cache()
            elif rays_flat.device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                torch.mps.empty_cache()
            if cur_chunk <= 512:
                raise
            cur_chunk = max(512, cur_chunk // 2)


def render(
    H: int,
    W: int,
    K,
    chunk: int = 1024 * 8,
    rays=None,
    c2w=None,
    ndc: bool = True,
    near: float = 0.0,
    far: float = 1.0,
    use_viewdirs: bool = False,
    appearance_embed=None,
    appear_codes: torch.Tensor | None = None,
    img_idx=None,
    pose_refine=None,
    embed_fn=None,
    embeddirs_fn=None,
    disp_opacity_threshold: float = 0.0,
    **kwargs,
):
    del embed_fn, embeddirs_fn
    if c2w is not None:
        if pose_refine is not None and img_idx is not None:
            c2w = pose_refine(c2w, img_idx)
        rays_o, rays_d = get_rays(H, W, K, c2w)
    else:
        rays_o, rays_d = rays
        if pose_refine is not None and img_idx is not None:
            rays_o, rays_d = pose_refine.transform_rays(rays_o, rays_d, img_idx)

    sh = rays_d.shape
    if use_viewdirs:
        viewdirs = torch.reshape(rays_d / torch.clamp(torch.norm(rays_d, dim=-1, keepdim=True), min=1e-8), [-1, 3]).float()

    if ndc:
        f_val = float(K[0, 0]) if hasattr(K, "__getitem__") else float(K)
        rays_o, rays_d = ndc_rays(H, W, f_val, 1.0, rays_o, rays_d)

    rays_o = torch.reshape(rays_o, [-1, 3]).float()
    rays_d = torch.reshape(rays_d, [-1, 3]).float()
    n_rays = rays_o.shape[0]

    resolved_appear = appear_codes
    if resolved_appear is not None:
        if resolved_appear.ndim == 1:
            resolved_appear = resolved_appear.unsqueeze(0).expand(n_rays, -1)
        elif resolved_appear.shape[0] != n_rays:
            resolved_appear = resolved_appear.reshape(n_rays, -1)
    elif appearance_embed is not None:
        if img_idx is not None:
            idx_t = torch.as_tensor(img_idx, dtype=torch.long, device=rays_o.device)
            idx_t = torch.clamp(idx_t, 0, appearance_embed.num_embeddings - 1)
            if idx_t.ndim == 0:
                resolved_appear = appearance_embed(idx_t).unsqueeze(0).expand(n_rays, -1)
            else:
                resolved_appear = appearance_embed(idx_t.reshape(-1))
        else:
            resolved_appear = appearance_embed.weight.mean(dim=0, keepdim=True).expand(n_rays, -1)

    ray_batch = torch.cat(
        [rays_o, rays_d, near * torch.ones_like(rays_d[..., :1]), far * torch.ones_like(rays_d[..., :1])],
        dim=-1,
    )
    if use_viewdirs:
        ray_batch = torch.cat([ray_batch, viewdirs], dim=-1)

    all_ret = batchify_rays(ray_batch, chunk=chunk, appear_codes=resolved_appear, **kwargs)
    for k in all_ret:
        if all_ret[k].ndim > 0:
            all_ret[k] = torch.reshape(all_ret[k], list(sh[:-1]) + list(all_ret[k].shape[1:]))

    disp_map = all_ret["disp_map"]
    if disp_opacity_threshold and float(disp_opacity_threshold) > 0.0:
        disp_map = disp_map * (all_ret["acc_map"] > float(disp_opacity_threshold)).to(disp_map.dtype)

    return all_ret["rgb_map"], disp_map, all_ret["acc_map"], {
        k: v for k, v in all_ret.items() if k not in ("rgb_map", "disp_map", "acc_map")
    }


def render_path(
    render_poses,
    hwf,
    K: np.ndarray,
    chunk: int,
    render_kwargs: dict,
    savedir: str | None = None,
    render_factor: int = 0,
    device: torch.device | None = None,
    amp_enabled: bool = False,
    amp_dtype: torch.dtype = torch.float16,
):
    H, W = int(hwf[0]), int(hwf[1])
    K_render = np.array(K, dtype=np.float32, copy=True)
    if render_factor and int(render_factor) > 1:
        new_H = max(1, H // int(render_factor))
        new_W = max(1, W // int(render_factor))
        K_render[0, :] *= float(new_W) / max(float(W), 1e-8)
        K_render[1, :] *= float(new_H) / max(float(H), 1e-8)
        H, W = new_H, new_W

    if len(render_poses) == 0:
        return np.zeros((0, H, W, 3), dtype=np.float32), np.zeros((0, H, W), dtype=np.float32)

    dev = device
    if dev is None:
        net_fn = render_kwargs.get("network_fn")
        if net_fn is not None:
            params = list(net_fn.parameters())
            dev = params[0].device if params else torch.device("cpu")
        else:
            dev = torch.device("cpu")

    K_t = torch.as_tensor(K_render, dtype=torch.float32, device=dev)
    ii, jj = torch.meshgrid(
        torch.arange(W, dtype=torch.float32, device=dev),
        torch.arange(H, dtype=torch.float32, device=dev),
        indexing="xy",
    )
    dirs_cam = torch.stack(
        [(ii - K_t[0, 2]) / K_t[0, 0], -(jj - K_t[1, 2]) / K_t[1, 1], -torch.ones_like(ii)],
        dim=-1,
    )

    ac_ctx_fn = globals().get("get_autocast_context")
    rgbs, disps = [], []
    with torch.inference_mode():
        for i, c2w in enumerate(tqdm(render_poses, desc="Rendering views", leave=False)):
            c2w_t = torch.as_tensor(c2w[:3, :4], dtype=torch.float32, device=dev)
            rays_d = dirs_cam @ c2w_t[:3, :3].T
            rays_o = c2w_t[:3, 3].expand(rays_d.shape)
            ctx = ac_ctx_fn(dev, amp_enabled, amp_dtype) if ac_ctx_fn is not None else contextlib.nullcontext()
            with ctx:
                rgb, disp, _, _ = render(H, W, K_render, chunk=chunk, rays=(rays_o, rays_d), **render_kwargs)
            rgbs.append(rgb.float().detach().cpu().numpy())
            disps.append(disp.float().detach().cpu().numpy())
            if savedir is not None:
                os.makedirs(savedir, exist_ok=True)
                imageio.imwrite(os.path.join(savedir, f"{i:03d}.png"), (255 * np.clip(rgbs[-1], 0, 1)).astype(np.uint8))

    return np.stack(rgbs, 0), np.stack(disps, 0)
