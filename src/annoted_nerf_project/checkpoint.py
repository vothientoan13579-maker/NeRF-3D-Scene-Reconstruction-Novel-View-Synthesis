"""Model factory, checkpoint hygiene (.tar), and legacy-compatible standalone .pt export/load."""

from __future__ import annotations

import os
import pickle
import random
import re

import numpy as np
import torch
import torch.nn as nn

from .config import NeRFConfig
from .models import (
    NeRF,
    OccupancyGrid,
    PoseResidualSE3,
    _unwrap_compiled,
    get_embedder,
    run_network,
)
from .runtime import detect_hardware


def _load_checkpoint_compat(ckpt_path: str, map_location: torch.device | str = "cpu"):
    try:
        return torch.load(ckpt_path, map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(ckpt_path, map_location=map_location)
    except (RuntimeError, pickle.UnpicklingError):
        return torch.load(ckpt_path, map_location=map_location, weights_only=False)


def create_nerf(cfg: NeRFConfig, device: torch.device, num_images: int | None = None):
    import random

    def _clean_sd(sd: dict | None) -> dict | None:
        if sd is None:
            return None
        return {(k[10:] if k.startswith("_orig_mod.") else k): v for k, v in sd.items()}

    pad_to = 16 if getattr(cfg, "pad_embed_to_16", True) else 1
    scene_contraction = bool(getattr(cfg, "scene_contraction", False))
    bound = 2.0 if scene_contraction else float(getattr(cfg, "hash_bound", 2.0))

    embed_fn, input_ch = get_embedder(cfg.multires, cfg.i_embed, pad_to=pad_to, bound=bound)
    view_i_embed = 0 if cfg.i_embed == 1 else cfg.i_embed
    embeddirs_fn, input_ch_views = (
        get_embedder(cfg.multires_views, view_i_embed, pad_to=pad_to, bound=bound) if cfg.use_viewdirs else (None, 0)
    )

    use_appear = bool(getattr(cfg, "use_appearance_embed", False))
    appear_dim = int(getattr(cfg, "appearance_dim", 16)) if use_appear else 0
    input_ch_appear = appear_dim if (use_appear and cfg.use_viewdirs and appear_dim > 0) else 0
    output_ch = 5 if cfg.N_importance > 0 else 4

    embed_fn = embed_fn.to(device)
    if isinstance(embeddirs_fn, nn.Module):
        embeddirs_fn = embeddirs_fn.to(device)

    model = NeRF(
        D=cfg.netdepth,
        W=cfg.netwidth,
        input_ch=input_ch,
        output_ch=output_ch,
        skips=cfg.skips,
        input_ch_views=input_ch_views,
        use_viewdirs=cfg.use_viewdirs,
        input_ch_appear=input_ch_appear,
    ).to(device)
    grad_vars = list(model.parameters())
    if isinstance(embed_fn, nn.Module):
        emb_params = list(embed_fn.parameters())
        if emb_params:
            grad_vars += emb_params

    model_fine = None
    if cfg.N_importance > 0:
        model_fine = NeRF(
            D=cfg.netdepth_fine,
            W=cfg.netwidth_fine,
            input_ch=input_ch,
            output_ch=output_ch,
            skips=cfg.skips,
            input_ch_views=input_ch_views,
            use_viewdirs=cfg.use_viewdirs,
            input_ch_appear=input_ch_appear,
        ).to(device)
        grad_vars += list(model_fine.parameters())

    resolved_n_imgs = int(num_images) if (num_images is not None and int(num_images) > 0) else int(getattr(cfg, "num_images", 0) or 0)
    if resolved_n_imgs <= 0:
        resolved_n_imgs = 256 if (use_appear or bool(getattr(cfg, "refine_poses", False))) else 1

    appearance_embed = None
    if use_appear and input_ch_appear > 0:
        appearance_embed = nn.Embedding(resolved_n_imgs, input_ch_appear).to(device)
        nn.init.zeros_(appearance_embed.weight)
        grad_vars += list(appearance_embed.parameters())

    pose_refine = None
    if bool(getattr(cfg, "refine_poses", False)):
        pose_refine = PoseResidualSE3(resolved_n_imgs).to(device)
        grad_vars += list(pose_refine.parameters())

    use_ndc = bool(cfg.dataset_type == "llff" and not cfg.no_ndc and not scene_contraction)
    occ_grid = None
    if bool(getattr(cfg, "use_occupancy_grid", False)) and not use_ndc:
        occ_res = int(getattr(cfg, "occ_resolution", 128))
        occ_bound = 2.0 if scene_contraction else float(getattr(cfg, "occ_bound", 1.5))
        occ_thre = float(getattr(cfg, "occ_thre", 1e-3))
        occ_grid = OccupancyGrid(
            resolution=occ_res,
            bound=occ_bound,
            density_thresh=occ_thre,
            contracted=scene_contraction,
        ).to(device)

    use_fused = bool(getattr(cfg, "use_fused_adam", True) and device.type == "cuda")
    if use_fused:
        try:
            optimizer = torch.optim.Adam(params=grad_vars, lr=cfg.lrate, betas=(0.9, 0.999), fused=True)
        except (TypeError, RuntimeError):
            optimizer = torch.optim.Adam(params=grad_vars, lr=cfg.lrate, betas=(0.9, 0.999))
    else:
        optimizer = torch.optim.Adam(params=grad_vars, lr=cfg.lrate, betas=(0.9, 0.999))

    start = 0
    resume_i_batch = 0

    exp_dir = os.path.join(cfg.basedir, cfg.expname)
    os.makedirs(exp_dir, exist_ok=True)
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

    if ckpts and not cfg.no_reload:
        ckpt_path = ckpts[-1]
        print("Reloading checkpoint:", ckpt_path)
        ckpt = _load_checkpoint_compat(ckpt_path, torch.device("cpu"))
        start = int(ckpt["global_step"])
        resume_i_batch = int(ckpt.get("i_batch", 0))
        model.load_state_dict(_clean_sd(ckpt["network_fn_state_dict"]))
        if model_fine is not None and ckpt.get("network_fine_state_dict") is not None:
            model_fine.load_state_dict(_clean_sd(ckpt["network_fine_state_dict"]))
        if isinstance(embed_fn, nn.Module) and ckpt.get("embed_fn_state_dict") is not None:
            if len(list(embed_fn.parameters())) > 0:
                embed_fn.load_state_dict(_clean_sd(ckpt["embed_fn_state_dict"]))
        if appearance_embed is not None and ckpt.get("appearance_embed_state_dict") is not None:
            appearance_embed.load_state_dict(_clean_sd(ckpt["appearance_embed_state_dict"]))
        if pose_refine is not None and ckpt.get("pose_refine_state_dict") is not None:
            pose_refine.load_state_dict(_clean_sd(ckpt["pose_refine_state_dict"]))
        if occ_grid is not None and ckpt.get("occ_grid_state_dict") is not None:
            occ_grid.load_state_dict(ckpt["occ_grid_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if getattr(device, "type", "cpu") != "cpu":
            for state in optimizer.state.values():
                for k, v in state.items():
                    if torch.is_tensor(v):
                        state[k] = v.to(device)
        rng_state = ckpt.get("rng_state")
        if isinstance(rng_state, dict):
            try:
                if rng_state.get("python") is not None:
                    random.setstate(rng_state["python"])
                if rng_state.get("numpy") is not None:
                    np.random.set_state(rng_state["numpy"])
                if rng_state.get("torch_cpu") is not None:
                    torch.set_rng_state(rng_state["torch_cpu"])
                if torch.cuda.is_available() and rng_state.get("torch_cuda") is not None:
                    torch.cuda.set_rng_state_all(rng_state["torch_cuda"])
            except Exception:
                pass

    setattr(optimizer, "_resume_i_batch", resume_i_batch)

    if bool(getattr(cfg, "use_compile", False)) and device.type == "cuda" and hasattr(torch, "compile"):
        try:
            model = torch.compile(model, mode="reduce-overhead")
            if model_fine is not None:
                model_fine = torch.compile(model_fine, mode="reduce-overhead")
        except Exception as exc:
            print(f"torch.compile disabled (falling back to eager mode): {exc}")

    def network_query_fn(inputs, viewdirs, network_fn, appear_codes=None, occ_mask=None):
        resolved_ac = appear_codes
        if appearance_embed is not None and resolved_ac is None and viewdirs is not None:
            mean_code = appearance_embed.weight.mean(dim=0, keepdim=True)
            resolved_ac = mean_code.expand(viewdirs.shape[0], -1)
        return run_network(
            inputs,
            viewdirs,
            network_fn,
            embed_fn=embed_fn,
            embeddirs_fn=embeddirs_fn,
            netchunk=cfg.netchunk,
            appear_codes=resolved_ac,
            scene_contraction=scene_contraction,
            occ_mask=occ_mask,
        )

    render_kwargs_train = {
        "network_query_fn": network_query_fn,
        "perturb": cfg.perturb,
        "N_importance": cfg.N_importance,
        "network_fine": model_fine,
        "N_samples": cfg.N_samples,
        "network_fn": model,
        "use_viewdirs": cfg.use_viewdirs,
        "white_bkgd": cfg.white_bkgd,
        "raw_noise_std": cfg.raw_noise_std,
        "ndc": use_ndc,
        "lindisp": cfg.lindisp,
        "scene_contraction": scene_contraction,
        "occ_grid": occ_grid,
        "occupancy_grid": occ_grid,
        "appearance_embed": appearance_embed,
        "pose_refine": pose_refine,
        "embed_fn": embed_fn,
    }
    render_kwargs_test = dict(render_kwargs_train)
    render_kwargs_test["perturb"] = 0.0
    render_kwargs_test["raw_noise_std"] = 0.0
    render_kwargs_test["disp_opacity_threshold"] = float(getattr(cfg, "disp_opacity_threshold", 0.0) or 0.0)
    return render_kwargs_train, render_kwargs_test, start, grad_vars, optimizer


def _save_checkpoint(
    exp_dir: str,
    step: int,
    render_kwargs_train: dict,
    optimizer,
    save_step_file: bool = True,
    history: dict | None = None,
    i_batch: int = 0,
    max_keep_ckpts: int = 3,
) -> str:
    import random
    import re

    del history  # Intentionally excluded from .tar payloads to prevent linear bloat
    os.makedirs(exp_dir, exist_ok=True)
    fn_net = _unwrap_compiled(render_kwargs_train["network_fn"])
    fine_net = _unwrap_compiled(render_kwargs_train.get("network_fine"))
    embed_fn = _unwrap_compiled(render_kwargs_train.get("embed_fn"))
    appear_emb = _unwrap_compiled(render_kwargs_train.get("appearance_embed"))
    pose_ref = _unwrap_compiled(render_kwargs_train.get("pose_refine"))
    occ_grid = render_kwargs_train.get("occupancy_grid")
    if occ_grid is None:
        occ_grid = render_kwargs_train.get("occ_grid")

    embed_sd = None
    if embed_fn is not None and len(list(embed_fn.parameters())) > 0:
        embed_sd = {k: v.detach().cpu() for k, v in embed_fn.state_dict().items()}

    payload = {
        "global_step": int(step),
        "i_batch": int(i_batch),
        "network_fn_state_dict": {k: v.detach().cpu() for k, v in fn_net.state_dict().items()},
        "network_fine_state_dict": (
            {k: v.detach().cpu() for k, v in fine_net.state_dict().items()} if fine_net is not None else None
        ),
        "embed_fn_state_dict": embed_sd,
        "appearance_embed_state_dict": (
            {k: v.detach().cpu() for k, v in appear_emb.state_dict().items()} if appear_emb is not None else None
        ),
        "pose_refine_state_dict": (
            {k: v.detach().cpu() for k, v in pose_ref.state_dict().items()} if pose_ref is not None else None
        ),
        "occ_grid_state_dict": (
            {k: v.detach().cpu() for k, v in occ_grid.state_dict().items()} if occ_grid is not None else None
        ),
        "optimizer_state_dict": optimizer.state_dict(),
        "rng_state": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
    }

    latest_path = os.path.join(exp_dir, "latest.tar")
    tmp_latest = latest_path + ".tmp"
    torch.save(payload, tmp_latest)
    os.replace(tmp_latest, latest_path)

    if save_step_file:
        step_path = os.path.join(exp_dir, f"{int(step):06d}.tar")
        torch.save(payload, step_path)
        keep_n = int(max_keep_ckpts)
        if keep_n > 0:
            step_files = [
                f for f in os.listdir(exp_dir) if re.fullmatch(r"\d+\.tar", f) is not None
            ]
            step_files.sort(key=lambda fn: (int(fn[:-4]), fn))
            for old_f in step_files[: max(0, len(step_files) - keep_n)]:
                try:
                    os.remove(os.path.join(exp_dir, old_f))
                except OSError:
                    pass
        return step_path
    return latest_path


def _save_best_checkpoint(exp_dir: str, step: int, best_val_psnr: float, best_val_mse: float, render_kwargs_train: dict) -> str:
    os.makedirs(exp_dir, exist_ok=True)
    best_path = os.path.join(exp_dir, "best.tar")
    fn_net = _unwrap_compiled(render_kwargs_train["network_fn"])
    fine_net = _unwrap_compiled(render_kwargs_train.get("network_fine"))
    embed_fn = _unwrap_compiled(render_kwargs_train.get("embed_fn"))
    appear_emb = _unwrap_compiled(render_kwargs_train.get("appearance_embed"))
    pose_ref = _unwrap_compiled(render_kwargs_train.get("pose_refine"))
    occ_grid = render_kwargs_train.get("occupancy_grid")
    if occ_grid is None:
        occ_grid = render_kwargs_train.get("occ_grid")

    embed_sd = None
    if embed_fn is not None and len(list(embed_fn.parameters())) > 0:
        embed_sd = {k: v.detach().cpu() for k, v in embed_fn.state_dict().items()}

    payload = {
        "global_step": int(step),
        "best_val_psnr": float(best_val_psnr),
        "best_val_mse": float(best_val_mse),
        "network_fn_state_dict": {k: v.detach().cpu() for k, v in fn_net.state_dict().items()},
        "network_fine_state_dict": (
            {k: v.detach().cpu() for k, v in fine_net.state_dict().items()} if fine_net is not None else None
        ),
        "embed_fn_state_dict": embed_sd,
        "appearance_embed_state_dict": (
            {k: v.detach().cpu() for k, v in appear_emb.state_dict().items()} if appear_emb is not None else None
        ),
        "pose_refine_state_dict": (
            {k: v.detach().cpu() for k, v in pose_ref.state_dict().items()} if pose_ref is not None else None
        ),
        "occ_grid_state_dict": (
            {k: v.detach().cpu() for k, v in occ_grid.state_dict().items()} if occ_grid is not None else None
        ),
    }
    tmp_best = best_path + ".tmp"
    torch.save(payload, tmp_best)
    os.replace(tmp_best, best_path)
    return best_path


def _restore_best_weights(exp_dir: str, render_kwargs_train: dict) -> tuple[int, float] | None:
    best_path = os.path.join(exp_dir, "best.tar")
    if not os.path.isfile(best_path):
        return None
    ckpt = _load_checkpoint_compat(best_path, torch.device("cpu"))
    clean = lambda sd: {(k[10:] if k.startswith("_orig_mod.") else k): v for k, v in sd.items()}

    _unwrap_compiled(render_kwargs_train["network_fn"]).load_state_dict(clean(ckpt["network_fn_state_dict"]))
    fine_net = _unwrap_compiled(render_kwargs_train.get("network_fine"))
    if fine_net is not None and ckpt.get("network_fine_state_dict") is not None:
        fine_net.load_state_dict(clean(ckpt["network_fine_state_dict"]))
    embed_fn = _unwrap_compiled(render_kwargs_train.get("embed_fn"))
    if embed_fn is not None and ckpt.get("embed_fn_state_dict") is not None and len(list(embed_fn.parameters())) > 0:
        embed_fn.load_state_dict(clean(ckpt["embed_fn_state_dict"]))
    appear_emb = _unwrap_compiled(render_kwargs_train.get("appearance_embed"))
    if appear_emb is not None and ckpt.get("appearance_embed_state_dict") is not None:
        appear_emb.load_state_dict(clean(ckpt["appearance_embed_state_dict"]))
    pose_ref = _unwrap_compiled(render_kwargs_train.get("pose_refine"))
    if pose_ref is not None and ckpt.get("pose_refine_state_dict") is not None:
        pose_ref.load_state_dict(clean(ckpt["pose_refine_state_dict"]))
    occ_grid = render_kwargs_train.get("occupancy_grid")
    if occ_grid is None:
        occ_grid = render_kwargs_train.get("occ_grid")
    if occ_grid is not None and ckpt.get("occ_grid_state_dict") is not None:
        occ_grid.load_state_dict(ckpt["occ_grid_state_dict"])

    return int(ckpt.get("global_step", 0)), float(ckpt.get("best_val_psnr", 0.0))


def export_standalone_model(
    cfg: NeRFConfig,
    data: dict,
    render_kwargs_test: dict,
    global_step: int,
    output_path: str | None = None,
) -> str:
    if output_path is None:
        output_path = os.path.join(cfg.basedir, cfg.expname, f"{cfg.expname}_model.pt")
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    fn_net = _unwrap_compiled(render_kwargs_test["network_fn"])
    fine_net = _unwrap_compiled(render_kwargs_test.get("network_fine"))
    embed_fn = _unwrap_compiled(render_kwargs_test.get("embed_fn"))
    appear_emb = _unwrap_compiled(render_kwargs_test.get("appearance_embed"))
    occ_grid = render_kwargs_test.get("occupancy_grid")
    if occ_grid is None:
        occ_grid = render_kwargs_test.get("occ_grid")

    fn_state = {k: v.detach().cpu() for k, v in fn_net.state_dict().items()}
    fine_state = {k: v.detach().cpu() for k, v in fine_net.state_dict().items()} if fine_net is not None else None
    embed_state = (
        {k: v.detach().cpu() for k, v in embed_fn.state_dict().items()}
        if (embed_fn is not None and len(list(embed_fn.parameters())) > 0)
        else None
    )
    appear_state = {k: v.detach().cpu() for k, v in appear_emb.state_dict().items()} if appear_emb is not None else None
    occ_state = {k: v.detach().cpu() for k, v in occ_grid.state_dict().items()} if occ_grid is not None else None

    H, W, focal = data["hwf"]
    is_360_scene = bool(data.get("is_360_scene", cfg.spherify))
    elevs = data.get("orbit_elevations_deg", [])
    default_elev_range = (
        0.5 * (max(elevs) - min(elevs))
        if len(elevs) > 1
        else (abs(float(elevs[0])) if len(elevs) == 1 else 0.0)
    )
    orbit_elev_range_deg = float(data.get("orbit_elev_range_deg", default_elev_range))
    orbit_yaw_range_deg = float(data.get("orbit_yaw_range_deg", 25.0))

    scene_contraction = bool(getattr(cfg, "scene_contraction", False))
    use_ndc = bool(cfg.dataset_type == "llff" and not cfg.no_ndc and not scene_contraction)
    pad_to = 16 if getattr(cfg, "pad_embed_to_16", True) else 1
    bound = 2.0 if scene_contraction else float(getattr(cfg, "hash_bound", 2.0))

    bundle = {
        "format_version": 2,
        "expname": str(cfg.expname),
        "global_step": int(global_step),
        "model_arch": {
            "dataset_type": str(cfg.dataset_type),
            "netdepth": int(cfg.netdepth),
            "netwidth": int(cfg.netwidth),
            "netdepth_fine": int(cfg.netdepth_fine),
            "netwidth_fine": int(cfg.netwidth_fine),
            "skips": [int(s) for s in cfg.skips],
            "use_viewdirs": bool(cfg.use_viewdirs),
            "i_embed": int(cfg.i_embed),
            "multires": int(cfg.multires),
            "multires_views": int(cfg.multires_views),
            "N_samples": int(cfg.N_samples),
            "N_importance": int(cfg.N_importance),
            "white_bkgd": bool(cfg.white_bkgd),
            "lindisp": bool(cfg.lindisp),
            "ndc": use_ndc,
            "is_360_scene": is_360_scene,
            "pad_to": pad_to,
            "scene_contraction": scene_contraction,
            "bound": bound,
            "use_appearance_embed": bool(appear_emb is not None),
            "appearance_dim": int(appear_emb.embedding_dim) if appear_emb is not None else 0,
            "num_appearance_images": int(appear_emb.num_embeddings) if appear_emb is not None else 0,
            "use_occupancy_grid": bool(occ_grid is not None),
            "occ_resolution": int(occ_grid.resolution) if occ_grid is not None else 128,
            "occ_bound": float(occ_grid.bound) if occ_grid is not None else bound,
            "disp_opacity_threshold": float(
                render_kwargs_test.get("disp_opacity_threshold", getattr(cfg, "disp_opacity_threshold", 0.0)) or 0.0
            ),
        },
        "scene": {
            "hwf": [int(H), int(W), float(focal)],
            "K": np.asarray(data["K"], dtype=np.float32).tolist(),
            "near": float(data["near"]),
            "far": float(data["far"]),
            "is_360_scene": is_360_scene,
            "orbit_elev_range_deg": orbit_elev_range_deg,
            "orbit_yaw_range_deg": orbit_yaw_range_deg,
            "render_poses": np.asarray(data["render_poses"], dtype=np.float32).tolist(),
            "orbit_grid_poses": (
                np.asarray(data["orbit_grid_poses"], dtype=np.float32).tolist()
                if "orbit_grid_poses" in data
                else None
            ),
            "orbit_elevations_deg": [float(x) for x in elevs],
        },
        "network_fn_state_dict": fn_state,
        "network_fine_state_dict": fine_state,
        "embed_fn_state_dict": embed_state,
        "appearance_embed_state_dict": appear_state,
        "occ_grid_state_dict": occ_state,
    }
    torch.save(bundle, output_path)
    size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"Exported standalone model ({size_mb:.2f} MB): {os.path.abspath(output_path)}")
    return output_path


def show_saved_model_files(exp_dir: str) -> None:
    abs_dir = os.path.abspath(exp_dir)
    print(f"Model directory: {abs_dir}")
    if not os.path.exists(abs_dir):
        return
    for root, _, files in os.walk(abs_dir):
        rel_root = os.path.relpath(root, abs_dir)
        for fname in sorted(files):
            fpath = os.path.join(root, fname)
            size_mb = os.path.getsize(fpath) / (1024 * 1024)
            label = fname if rel_root == "." else os.path.join(rel_root, fname)
            print(f"  - {label:40s} ({size_mb:6.2f} MB)")


def _load_pt_safe(path: str, map_location):
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=map_location)
    except (RuntimeError, pickle.UnpicklingError):
        return torch.load(path, map_location=map_location, weights_only=False)


def load_standalone_model(
    model_path: str,
    device: torch.device,
    chunk: int | None = None,
    netchunk: int | None = None,
    runtime_info: dict | None = None,
) -> dict:
    def _clean_sd(sd: dict | None) -> dict | None:
        if sd is None:
            return None
        return {(k[10:] if k.startswith("_orig_mod.") else k): v for k, v in sd.items()}

    bundle = _load_pt_safe(model_path, "cpu")
    arch = bundle["model_arch"]
    scene = bundle["scene"]

    fn_sd = _clean_sd(bundle["network_fn_state_dict"])
    fine_sd = _clean_sd(bundle.get("network_fine_state_dict"))
    embed_sd = _clean_sd(bundle.get("embed_fn_state_dict"))
    appear_sd = _clean_sd(bundle.get("appearance_embed_state_dict"))
    occ_sd = bundle.get("occ_grid_state_dict")

    i_embed = int(arch.get("i_embed", 0))
    multires = int(arch.get("multires", 10))
    multires_views = int(arch.get("multires_views", 4))
    use_viewdirs = bool(arch.get("use_viewdirs", True))
    scene_contraction = bool(arch.get("scene_contraction", False))
    bound = float(arch.get("bound", 2.0 if scene_contraction else 1.5))

    pts_w = fn_sd.get("pts_linears.0.weight") if isinstance(fn_sd, dict) else None
    pts_in_ch = int(pts_w.shape[1]) if pts_w is not None else None

    if "pad_to" in arch:
        pad_to = int(arch["pad_to"])
    else:
        pad_to = 16
    if pts_in_ch is not None:
        if i_embed == 0:
            unpadded_pts = 3 + 6 * multires
            if pts_in_ch == unpadded_pts:
                pad_to = 1
            elif pts_in_ch % 16 == 0:
                pad_to = 16
            else:
                pad_to = 1
        elif i_embed == 1:
            if pts_in_ch == 35:
                pad_to = 1
            elif pts_in_ch % 16 == 0:
                pad_to = 16
            else:
                pad_to = 1
        else:
            pad_to = 1

    embed_fn, input_ch = get_embedder(multires, i_embed, pad_to=pad_to, bound=bound)
    view_i_embed = 0 if i_embed == 1 else i_embed
    embeddirs_fn, input_ch_views = (
        get_embedder(multires_views, view_i_embed, pad_to=pad_to, bound=bound) if use_viewdirs else (None, 0)
    )
    if use_viewdirs and isinstance(fn_sd, dict) and "views_linears.0.weight" in fn_sd:
        views_in_w = int(fn_sd["views_linears.0.weight"].shape[1])
        unpadded_views = 3 + 6 * multires_views
        if views_in_w - int(arch["netwidth"]) == unpadded_views and int(arch.get("appearance_dim", 0)) == 0:
            embeddirs_fn, input_ch_views = get_embedder(multires_views, view_i_embed, pad_to=1, bound=bound)

    input_ch_appear = int(arch.get("appearance_dim", 0)) if arch.get("use_appearance_embed", False) else 0
    if input_ch_appear == 0 and use_viewdirs and isinstance(fn_sd, dict) and "views_linears.0.weight" in fn_sd:
        inferred = int(fn_sd["views_linears.0.weight"].shape[1]) - int(arch["netwidth"]) - input_ch_views
        if inferred > 0:
            input_ch_appear = inferred

    output_ch = 5 if int(arch.get("N_importance", 0)) > 0 else 4

    embed_fn = embed_fn.to(device)
    if embed_sd is not None and isinstance(embed_fn, nn.Module) and len(list(embed_fn.parameters())) > 0:
        embed_fn.load_state_dict(embed_sd)
    if isinstance(embeddirs_fn, nn.Module):
        embeddirs_fn = embeddirs_fn.to(device)

    appearance_embed = None
    if input_ch_appear > 0:
        n_app = int(arch.get("num_appearance_images", 1))
        if appear_sd is not None and "weight" in appear_sd:
            n_app = int(appear_sd["weight"].shape[0])
        appearance_embed = nn.Embedding(max(1, n_app), input_ch_appear).to(device)
        if appear_sd is not None:
            appearance_embed.load_state_dict(appear_sd)
        else:
            nn.init.zeros_(appearance_embed.weight)
        appearance_embed.eval()

    occ_grid = None
    if occ_sd is not None:
        occ_res = int(arch.get("occ_resolution", 128))
        occ_bound = float(arch.get("occ_bound", 2.0 if scene_contraction else 1.5))
        occ_thre = float(arch.get("occ_thre", 1e-3))
        occ_grid = OccupancyGrid(
            resolution=occ_res,
            bound=occ_bound,
            density_thresh=occ_thre,
            contracted=scene_contraction,
        ).to(device)
        occ_grid.load_state_dict(occ_sd)

    model = NeRF(
        D=int(arch["netdepth"]),
        W=int(arch["netwidth"]),
        input_ch=input_ch,
        output_ch=output_ch,
        skips=tuple(arch["skips"]),
        input_ch_views=input_ch_views,
        use_viewdirs=use_viewdirs,
        input_ch_appear=input_ch_appear,
    ).to(device)
    model.load_state_dict(fn_sd)
    model.eval()

    model_fine = None
    if int(arch.get("N_importance", 0)) > 0 and fine_sd is not None:
        model_fine = NeRF(
            D=int(arch["netdepth_fine"]),
            W=int(arch["netwidth_fine"]),
            input_ch=input_ch,
            output_ch=output_ch,
            skips=tuple(arch["skips"]),
            input_ch_views=input_ch_views,
            use_viewdirs=use_viewdirs,
            input_ch_appear=input_ch_appear,
        ).to(device)
        model_fine.load_state_dict(fine_sd)
        model_fine.eval()

    rt = runtime_info if isinstance(runtime_info, dict) else globals().get("runtime_info")
    if not isinstance(rt, dict) and (chunk is None or netchunk is None):
        rt = detect_hardware() if "detect_hardware" in globals() else {}
    default_chunk = rt.get("default_chunk", 8192) if isinstance(rt, dict) else 8192
    default_netchunk = rt.get("default_netchunk", 32768) if isinstance(rt, dict) else 32768
    resolved_chunk = chunk or default_chunk
    resolved_netchunk = netchunk or default_netchunk

    def network_query_fn(pts, vd, net, appear_codes=None, occ_mask=None):
        resolved_ac = appear_codes
        if appearance_embed is not None and resolved_ac is None and vd is not None:
            resolved_ac = appearance_embed.weight.mean(dim=0, keepdim=True).expand(vd.shape[0], -1)
        return run_network(
            pts,
            vd,
            net,
            embed_fn=embed_fn,
            embeddirs_fn=embeddirs_fn,
            netchunk=resolved_netchunk,
            appear_codes=resolved_ac,
            scene_contraction=scene_contraction,
            occ_mask=occ_mask,
        )

    render_kwargs = {
        "network_query_fn": network_query_fn,
        "perturb": 0.0,
        "N_importance": int(arch.get("N_importance", 0)),
        "network_fine": model_fine,
        "N_samples": int(arch["N_samples"]),
        "network_fn": model,
        "use_viewdirs": use_viewdirs,
        "white_bkgd": bool(arch.get("white_bkgd", False)),
        "raw_noise_std": 0.0,
        "ndc": bool(arch.get("ndc", False)) and not scene_contraction,
        "lindisp": bool(arch.get("lindisp", False)),
        "near": float(scene["near"]),
        "far": float(scene["far"]),
        "scene_contraction": scene_contraction,
        "occ_grid": occ_grid,
        "occupancy_grid": occ_grid,
        "appearance_embed": appearance_embed,
        "disp_opacity_threshold": float(arch.get("disp_opacity_threshold", 0.0) or 0.0),
    }

    is_360_scene = bool(scene.get("is_360_scene", arch.get("is_360_scene", not render_kwargs["ndc"])))
    return {
        "expname": bundle["expname"],
        "global_step": int(bundle["global_step"]),
        "hwf": list(scene["hwf"]),
        "K": np.array(scene["K"], dtype=np.float32),
        "is_360_scene": is_360_scene,
        "render_poses": np.array(scene["render_poses"], dtype=np.float32),
        "orbit_grid_poses": (
            np.array(scene["orbit_grid_poses"], dtype=np.float32)
            if scene.get("orbit_grid_poses") is not None
            else None
        ),
        "orbit_elevations_deg": scene.get("orbit_elevations_deg", []),
        "orbit_yaw_range_deg": float(scene.get("orbit_yaw_range_deg", 25.0)),
        "render_kwargs": render_kwargs,
        "chunk": resolved_chunk,
        "netchunk": resolved_netchunk,
    }
