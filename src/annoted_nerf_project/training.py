"""Async ray batching, zero-stall NeRF training loop, benchmark reporting, and test evaluation."""

from __future__ import annotations

from dataclasses import asdict
import importlib.util
import json
import os
import time

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm, trange

if importlib.util.find_spec("psutil") is not None:
    import psutil
else:  # pragma: no cover - optional dependency
    psutil = None

from .checkpoint import (
    _load_checkpoint_compat,
    _restore_best_weights,
    _save_best_checkpoint,
    _save_checkpoint,
    create_nerf,
    export_standalone_model,
)
from .config import NeRFConfig
from .metrics import (
    compute_lpips_metric,
    compute_ssim,
    img2mae,
    img2mse,
    img2rmse,
    mse2psnr,
    to8b,
)
from .rays import get_rays, get_rays_np, ndc_rays_np
from .rendering import normalize_disparity_maps, render
from .runtime import (
    StepTimer,
    clear_accelerator_cache,
    get_accelerator_memory_gb,
    get_autocast_context,
    make_grad_scaler,
)


def _init_training_history(cfg: NeRFConfig, rt_info: dict, amp_enabled: bool, amp_dtype: torch.dtype) -> dict:
    return {
        "steps": [],
        "loss": [],
        "fine_mse": [],
        "coarse_mse": [],
        "rmse": [],
        "mae": [],
        "psnr": [],
        "lr": [],
        "step_ms": [],
        "rays_per_sec": [],
        "mem_gb": [],
        "val_steps": [],
        "val_mse": [],
        "val_psnr": [],
        "val_ssim": [],
        "val_lpips": [],
        "warmup_mask": [],
        "warmup_steps": 0,
        "completed_iterations": 0,
        "telemetry_stride": int(max(1, int(getattr(cfg, "i_telemetry", 100) or 100))),
        "skipped_nonfinite_steps": 0,
        "early_stopped": False,
        "early_stop_step": None,
        "early_stop_patience": int(getattr(cfg, "early_stop_patience", 8)),
        "no_improve_checks": 0,
        "best_val_step": None,
        "best_val_psnr": None,
        "best_val_mse": None,
        "backend": rt_info.get("backend", "cpu"),
        "accelerator_name": rt_info.get("accelerator_name", "CPU"),
        "precision": str(amp_dtype if amp_enabled else torch.float32),
        "N_rand": int(cfg.N_rand),
        "total_time_s": 0.0,
    }


def _save_benchmark_history(exp_dir: str, history: dict) -> str:
    os.makedirs(exp_dir, exist_ok=True)
    bench_path = os.path.join(exp_dir, "benchmark_history.json")
    tmp_path = bench_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    os.replace(tmp_path, bench_path)
    return bench_path


def _load_resumed_history(cfg: NeRFConfig, exp_dir: str, start: int) -> dict | None:
    if start <= 0 or cfg.no_reload:
        return None
    raw_hist = None
    # Prefer standalone benchmark_history.json (v2 checkpoints intentionally omit history)
    for fname in ("benchmark_history.json", "history.json"):
        fpath = os.path.join(exp_dir, fname)
        if os.path.isfile(fpath):
            try:
                with open(fpath, "r", encoding="utf-8") as f:
                    raw_hist = json.load(f)
                break
            except Exception:
                raw_hist = None
    # Legacy fallback: inspect checkpoint dictionary if json file is absent
    if raw_hist is None:
        if cfg.ft_path is not None and cfg.ft_path != "None":
            ckpts = [cfg.ft_path]
        else:
            latest_path = os.path.join(exp_dir, "latest.tar")
            step_ckpts = [
                os.path.join(exp_dir, f)
                for f in sorted(os.listdir(exp_dir))
                if f.endswith(".tar") and f not in ("latest.tar", "best.tar")
            ]
            ckpts = [latest_path] if os.path.exists(latest_path) else step_ckpts
        if ckpts and os.path.isfile(ckpts[-1]):
            try:
                ckpt = _load_checkpoint_compat(ckpts[-1], torch.device("cpu"))
                if isinstance(ckpt, dict) and isinstance(ckpt.get("history"), dict):
                    raw_hist = ckpt["history"]
            except Exception:
                raw_hist = None

    if not isinstance(raw_hist, dict):
        return None

    steps = [int(s) for s in raw_hist.get("steps", [])]
    keep_idx = [idx for idx, s in enumerate(steps) if s <= start]
    kept_n = len(keep_idx)
    resumed = {
        "steps": [steps[idx] for idx in keep_idx],
        "mem_gb": [],
        "val_steps": [],
        "val_mse": [],
        "val_psnr": [],
        "val_ssim": [],
        "val_lpips": [],
        "warmup_mask": [],
        "warmup_steps": 0,
        "completed_iterations": int(start),
        "telemetry_stride": int(max(1, int(getattr(cfg, "i_telemetry", 100) or 100))),
        "skipped_nonfinite_steps": int(raw_hist.get("skipped_nonfinite_steps", 0) or 0),
        "backend": raw_hist.get("backend", "cpu"),
        "accelerator_name": raw_hist.get("accelerator_name", "CPU"),
        "precision": raw_hist.get("precision", "torch.float32"),
        "N_rand": int(raw_hist.get("N_rand", cfg.N_rand)),
        "total_time_s": float(raw_hist.get("total_time_s", 0.0)),
    }
    for key in ("loss", "fine_mse", "coarse_mse", "rmse", "mae", "psnr", "lr", "step_ms", "rays_per_sec"):
        vals = list(raw_hist.get(key, []))
        resumed[key] = [float(vals[idx]) for idx in keep_idx if idx < len(vals)]

    raw_mem = list(raw_hist.get("mem_gb", []))
    if len(raw_mem) == len(steps):
        resumed["mem_gb"] = [float(raw_mem[idx]) for idx in keep_idx]
    elif raw_mem:
        resumed["mem_gb"] = [float(v) for v in raw_mem[:kept_n]]

    raw_mask = raw_hist.get("warmup_mask")
    if isinstance(raw_mask, list) and len(raw_mask) == len(steps):
        resumed["warmup_mask"] = [bool(raw_mask[idx]) for idx in keep_idx]
    else:
        prior_ws = int(raw_hist.get("warmup_steps", 0) or 0)
        resumed["warmup_mask"] = [idx < min(prior_ws, kept_n) for idx in range(kept_n)]
    resumed["warmup_steps"] = int(sum(1 for w in resumed["warmup_mask"] if w))

    val_steps = [int(s) for s in raw_hist.get("val_steps", [])]
    val_keep = [idx for idx, s in enumerate(val_steps) if s <= start]
    resumed["val_steps"] = [val_steps[idx] for idx in val_keep]
    for key in ("val_mse", "val_psnr", "val_ssim", "val_lpips"):
        vals = list(raw_hist.get(key, []))
        resumed[key] = [float(vals[idx]) for idx in val_keep if idx < len(vals)]

    min_delta = float(getattr(cfg, "early_stop_min_delta", 1e-4))
    best_psnr = None
    best_mse = None
    best_step = None
    no_improve = 0
    for idx, vs in enumerate(resumed["val_steps"]):
        if idx >= len(resumed["val_psnr"]):
            break
        vp = float(resumed["val_psnr"][idx])
        vm = float(resumed["val_mse"][idx]) if idx < len(resumed["val_mse"]) else 0.0
        if best_psnr is None or vp > best_psnr + min_delta:
            best_psnr = vp
            best_mse = vm
            best_step = int(vs)
            no_improve = 0
        else:
            no_improve += 1

    resumed["early_stopped"] = False
    resumed["early_stop_step"] = None
    resumed["early_stop_patience"] = int(getattr(cfg, "early_stop_patience", 8))
    resumed["no_improve_checks"] = 0 if raw_hist.get("early_stopped") else int(no_improve)
    resumed["best_val_step"] = best_step
    resumed["best_val_psnr"] = best_psnr
    resumed["best_val_mse"] = best_mse
    return resumed


def _save_training_metadata(exp_dir: str, cfg: NeRFConfig, data: dict) -> None:
    H, W, focal = data["hwf"]
    with open(os.path.join(exp_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, indent=2, default=str)
    with open(os.path.join(exp_dir, "scene_meta.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "expname": cfg.expname,
                "datadir": cfg.datadir,
                "dataset_type": cfg.dataset_type,
                "hwf": [int(H), int(W), float(focal)],
                "K": np.asarray(data["K"], dtype=np.float32).tolist(),
                "near": float(data["near"]),
                "far": float(data["far"]),
                "is_360_scene": bool(data.get("is_360_scene", cfg.spherify)),
                "has_alphas": data.get("alphas") is not None,
            },
            f,
            indent=2,
        )


def _prepare_ray_batches(
    images: np.ndarray,
    poses: np.ndarray,
    i_train: np.ndarray,
    H: int,
    W: int,
    K: np.ndarray,
    Ks: np.ndarray | None,
    device: torch.device,
    keep_rays_on_gpu: bool,
    ndc: bool = False,
    alphas: np.ndarray | None = None,
    ram_fraction: float = 0.55,
    balance_fg_bg_rays: bool = False,
    fg_alpha_threshold: float = 0.5,
    bad_bg_img_ids: tuple[int, ...] | list[int] | None = None,
):
    """Pre-compute training rays into a single contiguous float32 buffer with RAM/VRAM guards.

    Applies per-image `ndc_rays_np` when `ndc=True`, checks `0.55 * psutil.virtual_memory().available`
    to auto-fallback to `use_batching=False` (returning `None` for `rays_rgb_t`), pins CPU RAM when
    training on CUDA with CPU-resident rays, and preserves pixel order so `train_nerf` can sample
    via zero-copy index permutations.

    Returns:
        `(rays_rgb_t, alphas_t, ray_img_ids_t, rays_on_gpu, rays_already_ndc)`
    """
    n_train = int(len(i_train))
    H, W = int(H), int(W)
    if n_train <= 0 or H <= 0 or W <= 0:
        return None, None, None, False, False

    n_total = n_train * H * W
    has_alphas = alphas is not None
    est_bytes = n_total * 9 * 4 + (n_total * 4 if has_alphas else 0) + n_total * 4

    avail_ram = None
    try:
        import psutil as _psutil
        avail_ram = int(_psutil.virtual_memory().available)
    except Exception:
        avail_ram = None

    if avail_ram is not None and est_bytes > float(ram_fraction) * float(avail_ram):
        print(
            f"[MEMORY GUARD] Precomputed ray buffer ({est_bytes / (1024 ** 3):.2f} GB) exceeds "
            f"{int(ram_fraction * 100)}% of available RAM ({avail_ram / (1024 ** 3):.2f} GB); "
            f"falling back to per-image ray sampling (use_batching=False)."
        )
        return None, None, None, False, False

    # Single-buffer allocation (1x peak RAM instead of 2.6x stack/concat/transpose spikes)
    rays_rgb_buf = np.empty((n_train, H, W, 3, 3), dtype=np.float32)
    alphas_buf = np.empty((n_train, H, W, 1), dtype=np.float32) if has_alphas else None
    ray_img_ids_buf = np.empty((n_train, H, W), dtype=np.int32)

    for slot, raw_idx in enumerate(i_train):
        idx = int(raw_idx)
        K_img = Ks[idx] if Ks is not None else K
        ro, rd = get_rays_np(H, W, K_img, poses[idx, :3, :4])
        if ndc:
            ro, rd = ndc_rays_np(H, W, float(K_img[0, 0]), 1.0, ro, rd)
        rays_rgb_buf[slot, :, :, 0, :] = ro
        rays_rgb_buf[slot, :, :, 1, :] = rd
        rays_rgb_buf[slot, :, :, 2, :] = images[idx]
        if alphas_buf is not None:
            a_img = np.asarray(alphas[idx], dtype=np.float32)
            if a_img.ndim == 2:
                a_img = a_img[..., None]
            alphas_buf[slot] = a_img
        ray_img_ids_buf[slot] = idx

    # Zero-copy flat views wrapped as PyTorch tensors
    rays_rgb_t = torch.from_numpy(rays_rgb_buf.reshape(-1, 3, 3))
    alphas_t = torch.from_numpy(alphas_buf.reshape(-1, 1)) if alphas_buf is not None else None
    ray_img_ids_t = torch.from_numpy(ray_img_ids_buf.reshape(-1))
    del rays_rgb_buf, alphas_buf, ray_img_ids_buf

    if balance_fg_bg_rays:
        if alphas_t is None:
            print("[BALANCED RAYS] Warning: balance_fg_bg_rays=True requires RGBA alphas; keeping all rays.")
        else:
            bad_ids_list = [int(x) for x in (bad_bg_img_ids or ())]
            if bad_ids_list:
                bad_ids_t = torch.tensor(bad_ids_list, device=ray_img_ids_t.device, dtype=ray_img_ids_t.dtype)
                is_bad = torch.isin(ray_img_ids_t, bad_ids_t).to(alphas_t.device)
            else:
                is_bad = torch.zeros(alphas_t.shape[0], dtype=torch.bool, device=alphas_t.device)
            fg_thresh = float(fg_alpha_threshold)
            fg_idx = torch.nonzero(alphas_t[:, 0] > fg_thresh, as_tuple=False)[:, 0]
            bg_idx = torch.nonzero((alphas_t[:, 0] <= fg_thresh) & (~is_bad), as_tuple=False)[:, 0]
            n_pair = min(int(fg_idx.numel()), int(bg_idx.numel()))
            n_total_pre = int(alphas_t.shape[0])
            if n_pair > 0:
                fg_sel = fg_idx[torch.randperm(int(fg_idx.numel()), device=fg_idx.device)[:n_pair]]
                bg_sel = bg_idx[torch.randperm(int(bg_idx.numel()), device=bg_idx.device)[:n_pair]]
                sel_idx = torch.cat([fg_sel, bg_sel], dim=0)
                n_bad_imgs = int(torch.unique(ray_img_ids_t[is_bad]).numel()) if bad_ids_list else 0
                print(
                    f"[BALANCED RAYS] Foreground {int(fg_idx.numel()) / max(1, n_total_pre):.1%} | "
                    f"excluded bg from {n_bad_imgs} bad train image(s) | "
                    f"sampled {n_pair:,} fg + {n_pair:,} bg = {2 * n_pair:,} rays"
                )
                rays_rgb_t = rays_rgb_t[sel_idx]
                alphas_t = alphas_t[sel_idx]
                ray_img_ids_t = ray_img_ids_t[sel_idx]
            else:
                print(
                    f"[BALANCED RAYS] Warning: insufficient foreground ({int(fg_idx.numel())}) or valid "
                    f"background ({int(bg_idx.numel())}) rays; keeping all {n_total_pre:,} rays."
                )

    rays_on_gpu = False
    total_bytes = (
        rays_rgb_t.nbytes
        + (alphas_t.nbytes if alphas_t is not None else 0)
        + ray_img_ids_t.nbytes
    )
    if keep_rays_on_gpu and device.type == "cuda":
        try:
            free_vram, total_vram = torch.cuda.mem_get_info(device)
            vram_budget = min(int(0.25 * total_vram), int(0.45 * free_vram))
        except Exception:
            total_vram = torch.cuda.get_device_properties(device).total_memory
            vram_budget = int(0.25 * total_vram)
        if total_bytes < vram_budget:
            rays_rgb_t = rays_rgb_t.to(device)
            if alphas_t is not None:
                alphas_t = alphas_t.to(device)
            ray_img_ids_t = ray_img_ids_t.to(device)
            rays_on_gpu = True

    if not rays_on_gpu and device.type == "cuda":
        try:
            rays_rgb_t = rays_rgb_t.pin_memory()
            if alphas_t is not None:
                alphas_t = alphas_t.pin_memory()
            ray_img_ids_t = ray_img_ids_t.pin_memory()
        except Exception:
            pass

    return rays_rgb_t, alphas_t, ray_img_ids_t, rays_on_gpu, bool(ndc)


def train_nerf(cfg: NeRFConfig, data: dict, device: torch.device, rt_info: dict):
    import inspect as _inspect

    images = data["images"]
    poses = data["poses"]
    alphas = data.get("alphas")
    H, W, focal = data["hwf"]
    H, W = int(H), int(W)
    K = data["K"]
    Ks = data.get("Ks")
    i_train, i_val = data["i_train"], data["i_val"]

    exp_dir = os.path.join(cfg.basedir, cfg.expname)
    os.makedirs(exp_dir, exist_ok=True)
    _save_training_metadata(exp_dir, cfg, data)

    _cn_params = _inspect.signature(create_nerf).parameters
    _cn_kwargs = {}
    if "num_images" in _cn_params:
        _cn_kwargs["num_images"] = int(len(images))
    if "num_poses" in _cn_params:
        _cn_kwargs["num_poses"] = int(len(poses))
    if "data" in _cn_params:
        _cn_kwargs["data"] = data
    render_kwargs_train, render_kwargs_test, start, grad_vars, optimizer = create_nerf(
        cfg, device, **_cn_kwargs
    )

    resumed_i_batch = int(getattr(optimizer, "_resume_i_batch", 0) or render_kwargs_train.pop("i_batch", 0) or 0)
    render_kwargs_test.pop("i_batch", None)
    if resumed_i_batch == 0 and start > 0 and not cfg.no_reload:
        _latest_p = os.path.join(exp_dir, "latest.tar")
        if os.path.isfile(_latest_p):
            try:
                _ck = _load_checkpoint_compat(_latest_p, torch.device("cpu"))
                resumed_i_batch = int(_ck.get("i_batch", 0) or 0)
            except Exception:
                resumed_i_batch = 0

    bds_dict = {"near": float(data["near"]), "far": float(data["far"])}
    render_kwargs_train.update(bds_dict)
    render_kwargs_test.update(bds_dict)

    # Conflict Rule 3: Scene Contraction forces ndc=False; OccupancyGrid active only when not ndc
    scene_contraction = bool(getattr(cfg, "scene_contraction", False))
    use_ndc = bool(render_kwargs_train.get("ndc", cfg.dataset_type == "llff" and not cfg.no_ndc))
    if scene_contraction:
        use_ndc = False
        render_kwargs_train["ndc"] = False
        render_kwargs_test["ndc"] = False
        render_kwargs_train["scene_contraction"] = True
        render_kwargs_test["scene_contraction"] = True

    pose_refine = render_kwargs_train.get("pose_refine")
    refine_poses = bool(getattr(cfg, "refine_poses", False) and pose_refine is not None)
    appearance_embed = render_kwargs_train.get("appearance_embed")
    use_appearance = bool(getattr(cfg, "use_appearance_embed", False) and appearance_embed is not None)

    occ_grid = render_kwargs_train.get("occupancy_grid")
    if occ_grid is None:
        occ_grid = render_kwargs_train.get("occ_grid")
    use_occ_grid = bool(getattr(cfg, "use_occupancy_grid", False) and occ_grid is not None and not use_ndc)
    occ_warmup_iters = max(0, int(getattr(cfg, "occ_warmup_iters", 256) or 0))
    occ_update_every = max(1, int(getattr(cfg, "occ_update_interval", getattr(cfg, "occ_update_every", 256)) or 256))
    if not use_occ_grid:
        if "occupancy_grid" in render_kwargs_train:
            render_kwargs_train["occupancy_grid"] = None
        if "occupancy_grid" in render_kwargs_test:
            render_kwargs_test["occupancy_grid"] = None

    amp_enabled = bool(cfg.use_amp and rt_info.get("amp_enabled", False) and device.type in ("cuda", "xpu", "cpu"))
    amp_dtype = rt_info.get("amp_dtype", torch.float32)
    use_scaler = bool(amp_enabled and rt_info.get("use_grad_scaler", False) and device.type == "cuda")
    scaler = make_grad_scaler(device, enabled=use_scaler)

    print(
        f"Training '{cfg.expname}' on {device} ({rt_info.get('accelerator_name', 'CPU')}) | "
        f"N_rand={cfg.N_rand} | AMP={amp_dtype if amp_enabled else 'FP32'} | Save dir={os.path.abspath(exp_dir)}"
    )

    global_step = int(start)
    # Conflict Rule 5: refine_poses forces use_batching=False so pose gradients flow through get_rays
    use_batching = bool(cfg.use_batching)
    if refine_poses and use_batching:
        print("[INFO] refine_poses=True requires dynamic pose gradients; switching to use_batching=False.")
        use_batching = False

    rays_rgb_t = alphas_t = ray_img_ids_t = None
    rays_on_gpu = False
    rays_already_ndc = False
    i_batch = int(resumed_i_batch)
    ray_perm = None
    n_total_rays = 0
    if use_batching:
        rays_rgb_t, alphas_t, ray_img_ids_t, rays_on_gpu, rays_already_ndc = _prepare_ray_batches(
            images,
            poses,
            i_train,
            H,
            W,
            K,
            Ks,
            device,
            cfg.keep_rays_on_gpu,
            ndc=use_ndc,
            alphas=alphas,
            balance_fg_bg_rays=bool(getattr(cfg, "balance_fg_bg_rays", False)),
            fg_alpha_threshold=float(getattr(cfg, "fg_alpha_threshold", 0.5)),
            bad_bg_img_ids=getattr(cfg, "bad_bg_img_ids", ()),
        )
        if rays_rgb_t is None:
            use_batching = False
        else:
            n_total_rays = int(rays_rgb_t.shape[0])
            ray_perm = torch.randperm(n_total_rays, device=rays_rgb_t.device)
            if i_batch < 0 or i_batch >= n_total_rays:
                i_batch = 0

    # Precompute pixel coordinate grids once for unbatched sampling
    full_coords = None
    precrop_coords = None
    if not use_batching:
        _ii, _jj = torch.meshgrid(
            torch.arange(H, dtype=torch.long, device=device),
            torch.arange(W, dtype=torch.long, device=device),
            indexing="ij",
        )
        full_coords = torch.stack([_ii, _jj], dim=-1).reshape(-1, 2)
        if full_coords.shape[0] <= 0:
            raise ValueError(f"Image dimensions ({H}x{W}) yielded zero pixels for ray sampling.")
        if int(cfg.precrop_iters) > 0:
            dH = max(1, int(H // 2 * cfg.precrop_frac))
            dW = max(1, int(W // 2 * cfg.precrop_frac))
            _r0 = max(0, H // 2 - dH)
            _r1 = min(H, H // 2 + dH)
            _c0 = max(0, W // 2 - dW)
            _c1 = min(W, W // 2 + dW)
            if _r1 > _r0 and _c1 > _c0:
                _pi, _pj = torch.meshgrid(
                    torch.arange(_r0, _r1, dtype=torch.long, device=device),
                    torch.arange(_c0, _c1, dtype=torch.long, device=device),
                    indexing="ij",
                )
                precrop_coords = torch.stack([_pi, _pj], dim=-1).reshape(-1, 2)

    poses_t = torch.as_tensor(poses, dtype=torch.float32, device=device)
    history = _load_resumed_history(cfg, exp_dir, start)
    if history is None:
        history = _init_training_history(cfg, rt_info, amp_enabled, amp_dtype)
    else:
        history["backend"] = rt_info.get("backend", "cpu")
        history["accelerator_name"] = rt_info.get("accelerator_name", "CPU")
        history["precision"] = str(amp_dtype if amp_enabled else torch.float32)
        history["N_rand"] = int(cfg.N_rand)

    patience = max(0, int(getattr(cfg, "early_stop_patience", 8)))
    min_delta = float(getattr(cfg, "early_stop_min_delta", 1e-4))
    best_val_psnr = history.get("best_val_psnr")
    best_val_mse = history.get("best_val_mse")
    best_val_step = history.get("best_val_step")
    no_improve_checks = int(history.get("no_improve_checks", 0))
    history["early_stop_patience"] = patience

    i_telemetry = max(1, int(getattr(cfg, "i_telemetry", 100) or 100))
    lr_warmup_steps = max(0, int(getattr(cfg, "lr_warmup_steps", 0) or 0))
    grad_clip_norm = float(getattr(cfg, "grad_clip_norm", 1.0) or 0.0)
    opacity_loss_weight = float(getattr(cfg, "opacity_loss_weight", 0.0) or 0.0)
    distortion_loss_weight = float(getattr(cfg, "distortion_loss_weight", 0.0) or 0.0)
    dist_warm = (
        0
        if int(cfg.training_iterations) <= 100
        else max(0, int(getattr(cfg, "distortion_warmup_iters", 1000) or 0))
    )
    restore_best_on_finish = bool(getattr(cfg, "restore_best_on_finish", True))
    max_keep_ckpts = max(1, int(getattr(cfg, "max_keep_ckpts", 3) or 3))

    # Support both cfg.i_img and optional cfg.i_val overrides
    _i_img = max(1, int(getattr(cfg, "i_img", 500) or 500))
    _i_val = getattr(cfg, "i_val", None)
    val_every = min(_i_img, int(_i_val)) if (_i_val is not None and int(_i_val) > 0) else _i_img

    # Preserve relative per-group LR scales (e.g., lower pose-refinement LR)
    base_pg0_lr = (
        max(float(optimizer.param_groups[0]["lr"]), 1e-12)
        if optimizer.param_groups
        else max(float(cfg.lrate), 1e-12)
    )
    pg_lr_ratios = [
        float(pg.get("lr_scale", float(pg["lr"]) / base_pg0_lr))
        for pg in optimizer.param_groups
    ]

    def _compute_lr(step_val: int) -> float:
        raw_decay = max(1.0, float(cfg.lrate_decay) * 1000.0)
        decay_steps = (
            min(raw_decay, max(10000.0, float(cfg.training_iterations)))
            if bool(getattr(cfg, "auto_scale_lrate_decay", True))
            else raw_decay
        )
        base_lr = float(cfg.lrate) * (0.1 ** (float(step_val) / decay_steps))
        if lr_warmup_steps > 0 and step_val < lr_warmup_steps:
            warmup_mult = 0.1 + 0.9 * (float(step_val) / float(lr_warmup_steps))
            return base_lr * warmup_mult
        return base_lr

    def _apply_lr(lr_val: float) -> None:
        for pg, ratio in zip(optimizer.param_groups, pg_lr_ratios):
            pg["lr"] = lr_val * ratio

    def _call_save_ckpt(step_val: int, save_step_file: bool) -> str:
        _sc_params = _inspect.signature(_save_checkpoint).parameters
        _sc_kw = {"save_step_file": save_step_file}
        if "i_batch" in _sc_params:
            _sc_kw["i_batch"] = int(i_batch)
        if "max_keep_ckpts" in _sc_params:
            _sc_kw["max_keep_ckpts"] = int(max_keep_ckpts)
        return _save_checkpoint(exp_dir, step_val, render_kwargs_train, optimizer, **_sc_kw)

    def _update_occ_grid_step(step_val: int) -> None:
        if occ_grid is None:
            return
        upd_fn = getattr(occ_grid, "update", None) or getattr(occ_grid, "update_step", None)
        if upd_fn is None:
            return

        upd_params = _inspect.signature(upd_fn).parameters
        target_net = render_kwargs_test.get("network_fine") or render_kwargs_test["network_fn"]
        if "network_fn" in upd_params:
            with get_autocast_context(device, amp_enabled, amp_dtype):
                upd_fn(
                    render_kwargs_test["network_query_fn"],
                    network_fn=target_net,
                    chunk=int(cfg.netchunk),
                    use_viewdirs=bool(render_kwargs_test.get("use_viewdirs", False)),
                )
            return

        def _density_fn(pts_world: torch.Tensor) -> torch.Tensor:
            with torch.inference_mode(), get_autocast_context(device, amp_enabled, amp_dtype):
                net_q = render_kwargs_test["network_query_fn"]
                pts_in = pts_world[:, None, :]
                vd_in = (
                    torch.zeros_like(pts_world)
                    if render_kwargs_test.get("use_viewdirs", False)
                    else None
                )
                raw_out = net_q(pts_in, vd_in, target_net)
                return F.relu(raw_out[..., 3].float().reshape(-1))

        upd_names = list(upd_params.keys())
        if len(upd_names) >= 2 and ("step" in upd_names[0].lower() or "iter" in upd_names[0].lower()):
            upd_fn(step_val, _density_fn)
        else:
            upd_fn(_density_fn)

    # Apply initial LR (including warmup for step 0) before the first backward pass
    _apply_lr(_compute_lr(global_step))

    prior_time_s = float(history.get("total_time_s", 0.0))
    new_iters = max(0, int(cfg.training_iterations) - int(start))
    session_warmup = min(new_iters, 1 if new_iters <= 4 else 2)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    elif device.type == "xpu" and hasattr(torch.xpu, "reset_peak_memory_stats"):
        torch.xpu.reset_peak_memory_stats(device)

    step_timer = StepTimer(device)
    train_step_kwargs = dict(render_kwargs_train)
    train_step_kwargs["ndc"] = bool(use_ndc and not (use_batching and rays_already_ndc))

    session_start_t = time.perf_counter()

    for session_step_idx, i in enumerate(trange(start + 1, cfg.training_iterations + 1, desc=f"Training {cfg.expname}")):
        is_telemetry = bool(
            session_step_idx < session_warmup
            or (i % i_telemetry == 0)
            or (i % cfg.i_print == 0)
            or (i == cfg.training_iterations)
        )
        if is_telemetry:
            step_timer.start()

        # Activate occupancy grid skipping only after occ_warmup_iters
        if use_occ_grid:
            active_occ = occ_grid if i >= occ_warmup_iters else None
            if "occupancy_grid" in train_step_kwargs:
                train_step_kwargs["occupancy_grid"] = active_occ
            if "occ_grid" in train_step_kwargs:
                train_step_kwargs["occ_grid"] = active_occ

        target_alpha = None
        batch_img_ids = None

        if use_batching:
            n_pick = min(int(cfg.N_rand), n_total_rays)
            if i_batch + n_pick > n_total_rays:
                ray_perm = torch.randperm(n_total_rays, device=rays_rgb_t.device)
                i_batch = 0
            batch_idx = ray_perm[i_batch : i_batch + n_pick]
            i_batch += n_pick

            batch = rays_rgb_t[batch_idx]
            if not rays_on_gpu:
                batch = batch.to(device, non_blocking=(device.type == "cuda"))
            if alphas_t is not None:
                target_alpha = alphas_t[batch_idx]
                if not rays_on_gpu:
                    target_alpha = target_alpha.to(device, non_blocking=(device.type == "cuda"))
            if use_appearance and ray_img_ids_t is not None:
                batch_img_ids = ray_img_ids_t[batch_idx]
                if not rays_on_gpu:
                    batch_img_ids = batch_img_ids.to(device, non_blocking=(device.type == "cuda"))

            batch = torch.transpose(batch, 0, 1)
            batch_rays, target_s = batch[:2], batch[2]
            K_step = K
        else:
            img_i = int(np.random.choice(i_train))
            target = torch.as_tensor(images[img_i], dtype=torch.float32, device=device)
            K_step = Ks[img_i] if Ks is not None else K
            pose_c2w = poses_t[img_i, :3, :4]
            if refine_poses:
                pose_idx_t = torch.tensor([img_i], dtype=torch.long, device=device)
                pose_c2w = pose_refine(pose_c2w.unsqueeze(0), pose_idx_t)[0]
            rays_o, rays_d = get_rays(H, W, K_step, pose_c2w)

            coords = precrop_coords if (precrop_coords is not None and i < cfg.precrop_iters) else full_coords
            n_pick = min(int(cfg.N_rand), int(coords.shape[0]))
            sel_idx = torch.randint(0, int(coords.shape[0]), (n_pick,), device=device)
            sel = coords[sel_idx]
            batch_rays = torch.stack([rays_o[sel[:, 0], sel[:, 1]], rays_d[sel[:, 0], sel[:, 1]]], dim=0)
            target_s = target[sel[:, 0], sel[:, 1]]
            if alphas is not None:
                a_img = torch.as_tensor(alphas[img_i], dtype=torch.float32, device=device)
                if a_img.ndim == 2:
                    a_img = a_img[..., None]
                target_alpha = a_img[sel[:, 0], sel[:, 1]]
            if use_appearance:
                batch_img_ids = torch.full((n_pick,), img_i, dtype=torch.long, device=device)

        if use_appearance and batch_img_ids is not None:
            train_step_kwargs["appear_codes"] = appearance_embed(batch_img_ids.long())
        else:
            train_step_kwargs.pop("appear_codes", None)

        optimizer.zero_grad(set_to_none=True)
        with get_autocast_context(device, amp_enabled, amp_dtype):
            rgb, _, acc, extras = render(H, W, K_step, chunk=cfg.chunk, rays=batch_rays, **train_step_kwargs)

        fine_pred = rgb.float()
        target_f = target_s.float()
        img_loss = img2mse(fine_pred, target_f)
        has_coarse = "rgb0" in extras
        coarse_loss = img2mse(extras["rgb0"].float(), target_f) if has_coarse else None
        loss = img_loss + (coarse_loss if has_coarse else 0.0)

        # Conflict Rule 4: RGBA opacity mask supervision (only when white_bkgd=False)
        if target_alpha is not None and not cfg.white_bkgd and opacity_loss_weight > 0.0:
            alpha_gt = target_alpha.float().reshape(-1)
            op_loss = img2mse(acc.float().reshape(-1), alpha_gt)
            if "acc0" in extras:
                op_loss = op_loss + img2mse(extras["acc0"].float().reshape(-1), alpha_gt)
            loss = loss + opacity_loss_weight * op_loss

        # Mip-NeRF 360 1D interval distortion loss (gated after distortion_warmup_iters)
        if distortion_loss_weight > 0.0 and i > dist_warm and "dist_loss" in extras:
            dist_val = extras["dist_loss"]
            if torch.is_tensor(dist_val):
                dist_val = dist_val.float().mean()
            loss = loss + distortion_loss_weight * dist_val

        # NaN/Inf guard + gradient clipping without blocking non-telemetry GPU steps
        step_skipped = False
        if is_telemetry:
            if not bool(torch.isfinite(loss).item()):
                step_skipped = True
                history["skipped_nonfinite_steps"] = int(history.get("skipped_nonfinite_steps", 0)) + 1
                tqdm.write(f"[WARN] Iter {i:6d}: non-finite loss detected; skipping optimizer step.")

        if not step_skipped:
            if scaler is not None:
                scaler.scale(loss).backward()
                if grad_clip_norm > 0.0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(grad_vars, grad_clip_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if grad_clip_norm > 0.0:
                    torch.nn.utils.clip_grad_norm_(grad_vars, grad_clip_norm)
                optimizer.step()

        new_lrate = _compute_lr(global_step + 1)
        _apply_lr(new_lrate)

        history["completed_iterations"] = int(i)

        # Telemetry recording ONLY on telemetry steps (zero .item() / sync on other steps)
        if is_telemetry:
            step_ms = max(float(step_timer.stop()), 1e-3)
            if not step_skipped:
                with torch.no_grad():
                    rmse = img2rmse(fine_pred, target_f)
                    mae = img2mae(fine_pred, target_f)
                    psnr = mse2psnr(img_loss)
                loss_v = float(loss.item())
                fine_v = float(img_loss.item())
                coarse_v = float(coarse_loss.item()) if coarse_loss is not None else 0.0
                rmse_v = float(rmse.item())
                mae_v = float(mae.item())
                psnr_v = float(psnr.item())
                rays_per_sec = float(target_s.shape[0] / (step_ms / 1000.0))
                mem_gb = get_accelerator_memory_gb(device)

                history["steps"].append(int(i))
                history["loss"].append(loss_v)
                history["fine_mse"].append(fine_v)
                history["coarse_mse"].append(coarse_v)
                history["rmse"].append(rmse_v)
                history["mae"].append(mae_v)
                history["psnr"].append(psnr_v)
                history["lr"].append(float(new_lrate))
                history["step_ms"].append(float(step_ms))
                history["rays_per_sec"].append(rays_per_sec)
                if mem_gb is not None:
                    history["mem_gb"].append(float(mem_gb))
                history["warmup_mask"].append(bool(session_step_idx < session_warmup))
                history["warmup_steps"] = int(sum(1 for w in history["warmup_mask"] if w))

                if i % cfg.i_print == 0 or i == cfg.training_iterations:
                    mem_str = f" | Mem: {mem_gb:.2f} GB" if mem_gb is not None else ""
                    tqdm.write(
                        f"[TRAIN] Iter {i:6d} | Loss: {loss_v:.5f} | FineMSE: {fine_v:.5f} | "
                        f"PSNR: {psnr_v:.2f} dB | {step_ms:.1f} ms/it ({rays_per_sec:,.0f} rays/s){mem_str}"
                    )

        # Periodic occupancy grid update after warmup (after step_timer.stop() to avoid skewing step_ms)
        if use_occ_grid and i >= occ_warmup_iters and (i == occ_warmup_iters or i % occ_update_every == 0):
            _update_occ_grid_step(i)

        # Multi-view held-out validation (up to min(3, len(i_val)) evenly spaced views)
        should_stop = False
        if (i % val_every == 0 or i == cfg.training_iterations) and len(i_val) > 0:
            n_val_views = min(3, len(i_val))
            val_pos = np.linspace(0, len(i_val) - 1, n_val_views, dtype=int)
            val_indices = [int(i_val[p]) for p in dict.fromkeys(val_pos.tolist())]
            v_mses, v_psnrs, v_ssims, v_lpipss = [], [], [], []
            with torch.inference_mode():
                for val_idx in val_indices:
                    K_val = Ks[val_idx] if Ks is not None else K
                    with get_autocast_context(device, amp_enabled, amp_dtype):
                        val_rgb, _, _, _ = render(
                            H, W, K_val, chunk=cfg.chunk, c2w=poses_t[val_idx, :3, :4], **render_kwargs_test
                        )
                    val_pred = torch.clamp(val_rgb.float(), 0.0, 1.0)
                    val_gt = torch.as_tensor(np.clip(images[val_idx], 0.0, 1.0), dtype=torch.float32, device=device)
                    v_mse = float(img2mse(val_pred, val_gt).item())
                    v_psnr = float(mse2psnr(torch.tensor(v_mse)).item())
                    _s_raw = compute_ssim(val_pred, val_gt)
                    v_ssim = float(_s_raw.item()) if torch.is_tensor(_s_raw) else float(_s_raw)
                    _l_raw = compute_lpips_metric(val_pred, val_gt)
                    v_lpips = float(_l_raw.item()) if torch.is_tensor(_l_raw) else float(_l_raw)
                    v_mses.append(v_mse)
                    v_psnrs.append(v_psnr)
                    v_ssims.append(v_ssim)
                    v_lpipss.append(v_lpips)

            val_mse = float(np.mean(v_mses))
            val_psnr = float(np.mean(v_psnrs))
            val_ssim = float(np.mean(v_ssims))
            val_lpips = float(np.mean(v_lpipss))
            history["val_steps"].append(int(i))
            history["val_mse"].append(val_mse)
            history["val_psnr"].append(val_psnr)
            history["val_ssim"].append(val_ssim)
            history.setdefault("val_lpips", []).append(val_lpips)

            if best_val_psnr is None or val_psnr > best_val_psnr + min_delta:
                best_val_psnr = float(val_psnr)
                best_val_mse = float(val_mse)
                best_val_step = int(i)
                no_improve_checks = 0
                _save_best_checkpoint(exp_dir, best_val_step, best_val_psnr, best_val_mse, render_kwargs_train)
            else:
                no_improve_checks += 1

            history["best_val_step"] = best_val_step
            history["best_val_psnr"] = best_val_psnr
            history["best_val_mse"] = best_val_mse
            history["no_improve_checks"] = int(no_improve_checks)

            pat_str = (
                f" | No-improve: {no_improve_checks}/{patience} (best {best_val_psnr:.2f} dB @ {best_val_step})"
                if patience > 0
                else ""
            )
            tqdm.write(
                f"[VAL]   Iter {i:6d} | {len(val_indices)} view(s) {val_indices} | MSE: {val_mse:.5f} | "
                f"PSNR: {val_psnr:.2f} dB | SSIM: {val_ssim:.4f} | LPIPS: {val_lpips:.4f}{pat_str}"
            )

            if patience > 0 and no_improve_checks >= patience:
                should_stop = True

        if i % cfg.i_weights == 0:
            saved_p = _call_save_ckpt(global_step + 1, save_step_file=True)
            _save_benchmark_history(exp_dir, history)
            tqdm.write(f"Saved checkpoint: {saved_p}")

        global_step += 1
        if should_stop:
            history["early_stopped"] = True
            history["early_stop_step"] = int(i)
            tqdm.write(
                f"[EARLY STOP] Stopping at Iter {i}: no validation improvement for {no_improve_checks} "
                f"consecutive checks (Best Val PSNR {best_val_psnr:.2f} dB @ Iter {best_val_step})."
            )
            break

    history["total_time_s"] = float(prior_time_s + (time.perf_counter() - session_start_t))
    history["completed_iterations"] = int(global_step)
    _call_save_ckpt(global_step, save_step_file=False)
    _save_benchmark_history(exp_dir, history)

    export_step = global_step
    if history["early_stopped"] or restore_best_on_finish:
        restored = _restore_best_weights(exp_dir, render_kwargs_train)
        if restored is not None:
            export_step = restored[0]
            tqdm.write(f"Restored best validation weights from Iter {export_step} (Val PSNR {restored[1]:.2f} dB).")

    export_standalone_model(cfg, data, render_kwargs_test, export_step, os.path.join(exp_dir, f"{cfg.expname}_model.pt"))
    clear_accelerator_cache(device)
    return render_kwargs_train, render_kwargs_test, optimizer, history


def compute_benchmark_summary(history: dict) -> dict:
    step_ms = [float(x) for x in history.get("step_ms", [])]
    rps = [float(x) for x in history.get("rays_per_sec", [])]
    steps_list = history.get("steps", [])
    n_recorded = len(step_ms)
    total_steps = int(
        history.get("completed_iterations")
        or (steps_list[-1] if steps_list else n_recorded)
    )
    if n_recorded == 0:
        return {
            "steady_mean_ms": 0.0,
            "steady_median_ms": 0.0,
            "steady_p95_ms": 0.0,
            "steady_mean_rps": 0.0,
            "steady_peak_rps": 0.0,
            "cold_start_ms": 0.0,
            "overall_mean_ms": 0.0,
            "overall_p95_ms": 0.0,
            "overall_mean_rps": 0.0,
            "overall_peak_rps": 0.0,
            "total_steps": int(total_steps),
            "completed_iterations": int(total_steps),
            "recorded_steps": 0,
            "warmup_steps": 0,
            "steady_steps": 0,
            "total_time_s": float(history.get("total_time_s", 0.0)),
            "best_val_psnr": 0.0,
            "best_val_ssim": 0.0,
            "best_val_lpips": 0.0,
            "final_val_mse": 0.0,
            "best_val_step": 0,
            "early_stopped": False,
            "early_stop_step": 0,
        }

    raw_mask = history.get("warmup_mask")
    if isinstance(raw_mask, list) and len(raw_mask) == n_recorded:
        mask = [bool(w) for w in raw_mask]
    else:
        n_warm = max(0, int(history.get("warmup_steps", 0) or 0))
        mask = [idx < n_warm for idx in range(n_recorded)]

    warmup_ms = [v for v, is_w in zip(step_ms, mask) if is_w]
    steady_ms = [v for v, is_w in zip(step_ms, mask) if not is_w]
    steady_rps = [v for v, is_w in zip(rps, mask) if not is_w]

    if not steady_ms:
        steady_ms = list(step_ms)
        steady_rps = list(rps) if rps else [0.0]

    val_psnr = [float(x) for x in history.get("val_psnr", [])]
    val_ssim = [float(x) for x in history.get("val_ssim", [])]
    val_lpips = [float(x) for x in history.get("val_lpips", [])]
    val_mse = [float(x) for x in history.get("val_mse", [])]

    return {
        "steady_mean_ms": float(np.mean(steady_ms)),
        "steady_median_ms": float(np.median(steady_ms)),
        "steady_p95_ms": float(np.percentile(steady_ms, 95)),
        "steady_mean_rps": float(np.mean(steady_rps)) if steady_rps else 0.0,
        "steady_peak_rps": float(np.max(steady_rps)) if steady_rps else 0.0,
        "cold_start_ms": float(warmup_ms[0]) if warmup_ms else 0.0,
        "overall_mean_ms": float(np.mean(step_ms)),
        "overall_p95_ms": float(np.percentile(step_ms, 95)),
        "overall_mean_rps": float(np.mean(rps)) if rps else 0.0,
        "overall_peak_rps": float(np.max(rps)) if rps else 0.0,
        "total_steps": int(total_steps),
        "completed_iterations": int(total_steps),
        "recorded_steps": int(n_recorded),
        "warmup_steps": int(sum(1 for w in mask if w)),
        "steady_steps": int(sum(1 for w in mask if not w)),
        "total_time_s": float(history.get("total_time_s", 0.0)),
        "best_val_psnr": float(max(val_psnr)) if val_psnr else 0.0,
        "best_val_ssim": float(max(val_ssim)) if val_ssim else 0.0,
        "best_val_lpips": float(min(val_lpips)) if val_lpips else 0.0,
        "final_val_mse": float(val_mse[-1]) if val_mse else 0.0,
        "best_val_step": int(history["best_val_step"]) if history.get("best_val_step") is not None else 0,
        "early_stopped": bool(history.get("early_stopped", False)),
        "early_stop_step": int(history["early_stop_step"]) if history.get("early_stop_step") is not None else 0,
    }


def summarize_and_plot_benchmarks(
    history: dict,
    expname: str,
    show_plots: bool = True,
    save_path: str | None = None,
) -> None:
    steps = history.get("steps", [])
    if not steps:
        print("Training resumed at target step or RENDER_ONLY mode; no new iterations were recorded.")
        return

    summary = compute_benchmark_summary(history)
    mem_gb = history.get("mem_gb", [])
    peak_mem = float(np.max(mem_gb)) if mem_gb else None

    print(f"=== Training Session Benchmark Summary ({expname}) ===")
    print(f"Hardware / Precision : {history.get('accelerator_name', 'CPU')} ({history.get('backend', 'cpu')}) | {history.get('precision', 'FP32')}")
    print(
        f"Total Steps / Time   : {summary['total_steps']} iters "
        f"({summary['recorded_steps']} telemetry pts: warmup={summary['warmup_steps']}, steady={summary['steady_steps']}) | "
        f"{summary['total_time_s']:.2f} s"
    )
    print(
        f"Steady Latency       : mean={summary['steady_mean_ms']:.2f} ms | "
        f"p50={summary['steady_median_ms']:.2f} ms | p95={summary['steady_p95_ms']:.2f} ms | "
        f"cold_start={summary['cold_start_ms']:.2f} ms"
    )
    print(f"Overall Latency      : mean={summary['overall_mean_ms']:.2f} ms | p95={summary['overall_p95_ms']:.2f} ms")
    print(f"Steady Throughput    : mean={summary['steady_mean_rps']:,.0f} | peak={summary['steady_peak_rps']:,.0f} rays/s")
    if peak_mem is not None:
        print(f"Peak Device Memory   : {peak_mem:.3f} GB")
    print(f"Loss (start -> end)  : {history['loss'][0]:.5f} -> {history['loss'][-1]:.5f}")
    print(f"Final Fine / Coarse MSE : {history['fine_mse'][-1]:.5f} / {history['coarse_mse'][-1]:.5f}")
    print(f"Final RMSE / MAE     : {history['rmse'][-1]:.5f} / {history['mae'][-1]:.5f}")
    print(f"Final Train PSNR     : {history['psnr'][-1]:.2f} dB")
    if history.get("val_psnr"):
        best_step_str = f" @ step {summary['best_val_step']}" if summary["best_val_step"] > 0 else ""
        es_str = f" | Early stopped @ {summary['early_stop_step']}" if summary["early_stopped"] else ""
        lpips_str = f" | Best LPIPS {summary['best_val_lpips']:.4f}" if history.get("val_lpips") else ""
        print(
            f"Best Val PSNR / SSIM : {summary['best_val_psnr']:.2f} dB / {summary['best_val_ssim']:.4f}"
            f"{lpips_str}{best_step_str} (final MSE={summary['final_val_mse']:.5f}){es_str}"
        )
    else:
        print("Validation Metrics   : no validation steps recorded")

    fig, axes = plt.subplots(2, 3, figsize=(16, 8))

    axes[0, 0].semilogy(steps, history["loss"], label="Total Loss", alpha=0.85)
    axes[0, 0].semilogy(steps, history["fine_mse"], label="Fine MSE", alpha=0.85)
    if any(v > 0 for v in history.get("coarse_mse", [])):
        axes[0, 0].semilogy(steps, history["coarse_mse"], label="Coarse MSE", alpha=0.65)
    axes[0, 0].set_title("MSE Convergence (Log Scale)")
    axes[0, 0].set_xlabel("Iteration")
    axes[0, 0].set_ylabel("MSE")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(steps, history["psnr"], label="Train PSNR", alpha=0.8)
    if history.get("val_steps"):
        axes[0, 1].plot(history["val_steps"], history["val_psnr"], "o-", label="Val PSNR")
    if history.get("best_val_step"):
        axes[0, 1].axvline(history["best_val_step"], color="tab:green", linestyle=":", alpha=0.85, label="Best Val")
    axes[0, 1].set_title("PSNR (dB)")
    axes[0, 1].set_xlabel("Iteration")
    axes[0, 1].set_ylabel("PSNR (dB)")
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    axes[0, 2].plot(steps, history["rmse"], label="RMSE", alpha=0.85)
    axes[0, 2].plot(steps, history["mae"], label="MAE", alpha=0.85)
    axes[0, 2].set_title("Photometric Error (RMSE & MAE)")
    axes[0, 2].set_xlabel("Iteration")
    axes[0, 2].set_ylabel("Error")
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)

    if history.get("val_steps"):
        axes[1, 0].plot(history["val_steps"], history["val_ssim"], "s-", color="tab:green", label="Val SSIM")
        axes[1, 0].set_ylabel("SSIM")
    axes[1, 0].set_title("Validation SSIM & Learning Rate")
    axes[1, 0].set_xlabel("Iteration")
    ax_lr = axes[1, 0].twinx()
    ax_lr.plot(steps, history["lr"], "--", color="tab:orange", alpha=0.75, label="LR")
    ax_lr.set_ylabel("Learning Rate")
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].plot(steps, history["rays_per_sec"], color="tab:purple", alpha=0.85)
    axes[1, 1].set_title("Training Throughput (rays / sec)")
    axes[1, 1].set_xlabel("Iteration")
    axes[1, 1].set_ylabel("Rays / sec")
    axes[1, 1].grid(True, alpha=0.3)

    axes[1, 2].plot(steps, history["step_ms"], color="tab:red", alpha=0.8)
    axes[1, 2].set_title("Step Latency (ms / iteration)")
    axes[1, 2].set_xlabel("Iteration")
    axes[1, 2].set_ylabel("ms")
    axes[1, 2].grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        parent = os.path.dirname(os.path.abspath(save_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show_plots:
        plt.show()
    else:
        plt.close(fig)


def demonstrate_trained_dataset(
    cfg: NeRFConfig,
    data: dict,
    render_kwargs_test: dict,
    device: torch.device,
    rt_info: dict,
    num_views: int = 4,
    render_all_test: bool = False,
    save_test_dir: str | None = None,
    show_plots: bool = True,
    save_plot_path: str | None = None,
) -> dict:
    H, W, _ = data["hwf"]
    H, W = int(H), int(W)
    Ks = data.get("Ks")
    held_out = list(dict.fromkeys(list(data["i_test"]) + list(data["i_val"])))
    train_pool = list(data["i_train"])

    picked = []
    if render_all_test and len(data["i_test"]) > 0:
        for idx in data["i_test"]:
            picked.append((int(idx), "TEST"))
    else:
        n_test_pick = min(len(held_out), max(1, num_views - 1))
        if n_test_pick > 0:
            for k in np.linspace(0, len(held_out) - 1, n_test_pick, dtype=int):
                picked.append((int(held_out[k]), "TEST"))
        if train_pool and len(picked) < num_views:
            picked.append((int(train_pool[len(train_pool) // 2]), "TRAIN"))

    amp_enabled = bool(cfg.use_amp and rt_info.get("amp_enabled", False) and device.type in ("cuda", "xpu", "cpu"))
    rows, test_metrics, all_metrics, per_view_records = [], [], [], []

    if save_test_dir is not None:
        os.makedirs(save_test_dir, exist_ok=True)

    print(f"Evaluating {len(picked)} views ({W}x{H})...")
    with torch.inference_mode():
        for view_idx, split_tag in picked:
            c2w_t = torch.as_tensor(data["poses"][view_idx], dtype=torch.float32, device=device)
            K_view = Ks[view_idx] if Ks is not None else data["K"]
            with get_autocast_context(device, amp_enabled, rt_info.get("amp_dtype", torch.float32)):
                pred_rgb, pred_disp, _, _ = render(
                    H, W, K_view, chunk=cfg.chunk, c2w=c2w_t, **render_kwargs_test
                )
            pred_t = torch.clamp(pred_rgb.float(), 0.0, 1.0)
            gt_t = torch.as_tensor(np.clip(data["images"][view_idx], 0.0, 1.0), dtype=torch.float32, device=device)
            mse_val = float(img2mse(pred_t, gt_t).item())
            rmse_val = float(img2rmse(pred_t, gt_t).item())
            mae_val = float(img2mae(pred_t, gt_t).item())
            psnr_val = float(mse2psnr(torch.tensor(mse_val)).item())
            _s_raw = compute_ssim(pred_t, gt_t)
            ssim_val = float(_s_raw.item()) if torch.is_tensor(_s_raw) else float(_s_raw)
            _l_raw = compute_lpips_metric(pred_t, gt_t)
            lpips_val = float(_l_raw.item()) if torch.is_tensor(_l_raw) else float(_l_raw)

            pred_np = pred_t.cpu().numpy()
            gt_np = gt_t.cpu().numpy()
            disp_np = pred_disp.float().cpu().numpy()
            err_map = np.clip(np.abs(gt_np - pred_np).mean(axis=-1) * 3.0, 0.0, 1.0)

            if save_test_dir is not None and split_tag == "TEST":
                imageio.imwrite(os.path.join(save_test_dir, f"test_{view_idx:03d}_pred.png"), to8b(pred_np))

            rows.append((view_idx, split_tag, gt_np, pred_np, err_map, disp_np, mse_val, psnr_val, ssim_val, lpips_val))
            metric_tuple = (mse_val, rmse_val, mae_val, psnr_val, ssim_val, lpips_val)
            all_metrics.append(metric_tuple)
            per_view_records.append(
                {
                    "view_idx": int(view_idx),
                    "split": split_tag,
                    "mse": mse_val,
                    "rmse": rmse_val,
                    "mae": mae_val,
                    "psnr": psnr_val,
                    "ssim": ssim_val,
                    "lpips": lpips_val,
                }
            )
            print(
                f"  [{split_tag:5s}] View #{view_idx:03d} | MSE: {mse_val:.5f} | RMSE: {rmse_val:.5f} | "
                f"MAE: {mae_val:.5f} | PSNR: {psnr_val:.2f} dB | SSIM: {ssim_val:.4f} | LPIPS: {lpips_val:.4f}"
            )
            if split_tag == "TEST":
                test_metrics.append(metric_tuple)

    agg_pool = test_metrics if test_metrics else all_metrics
    if agg_pool:
        means = np.mean(np.array(agg_pool, dtype=np.float64), axis=0)
    else:
        means = np.zeros(6, dtype=np.float64)

    if test_metrics:
        print(
            f"Mean TEST Benchmark (n={len(test_metrics)}) -> MSE: {means[0]:.5f} | RMSE: {means[1]:.5f} | "
            f"MAE: {means[2]:.5f} | PSNR: {means[3]:.2f} dB | SSIM: {means[4]:.4f} | LPIPS: {means[5]:.4f}"
        )

    plot_rows = rows[: max(1, min(len(rows), max(4, int(num_views))))]
    if plot_rows:
        fig, axes = plt.subplots(len(plot_rows), 4, figsize=(15, 3.4 * len(plot_rows)), squeeze=False)
        for r, (view_idx, split_tag, gt_np, pred_np, err_map, disp_np, mse_val, psnr_val, ssim_val, lpips_val) in enumerate(plot_rows):
            axes[r, 0].imshow(gt_np)
            axes[r, 0].set_title(f"[{split_tag}] Ground Truth #{view_idx}")
            axes[r, 1].imshow(pred_np)
            axes[r, 1].set_title(f"Pred (PSNR {psnr_val:.2f} | SSIM {ssim_val:.3f} | LPIPS {lpips_val:.3f})")
            axes[r, 2].imshow(err_map, cmap="magma", vmin=0.0, vmax=1.0)
            axes[r, 2].set_title(f"Abs Error x3 (MSE {mse_val:.4f})")
            axes[r, 3].imshow(normalize_disparity_maps(disp_np), cmap="inferno", vmin=0.0, vmax=1.0)
            axes[r, 3].set_title("Predicted Disparity")
            for c in range(4):
                axes[r, c].axis("off")

        plt.tight_layout()
        if save_plot_path:
            parent = os.path.dirname(os.path.abspath(save_plot_path))
            if parent:
                os.makedirs(parent, exist_ok=True)
            fig.savefig(save_plot_path, dpi=150, bbox_inches="tight")
        if show_plots:
            plt.show()
        else:
            plt.close(fig)

    return {
        "mse": float(means[0]),
        "rmse": float(means[1]),
        "mae": float(means[2]),
        "psnr": float(means[3]),
        "ssim": float(means[4]),
        "lpips": float(means[5]),
        "num_test_views": int(len(test_metrics)),
        "per_view": per_view_records,
    }
