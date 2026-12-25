"""High-level pipelines for dataset download, checkpoint download, training, and immediate checkpoint inference."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tarfile
import urllib.request
import zipfile

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm.auto import tqdm

from .checkpoint import (
    _load_checkpoint_compat,
    create_nerf,
    export_standalone_model,
    load_standalone_model,
    show_saved_model_files,
)
from .config import (
    NeRFConfig,
    load_nerf_txt_config,
    make_blender_config,
    make_demo_config,
    make_llff_config,
)
from .datasets import (
    build_spherical_orbit_poses,
    load_dataset,
    prepare_input_dataset,
)
from .discovery import find_blender_transforms
from .mesh import extract_mesh_from_model
from .metrics import to8b
from .models import _unwrap_compiled
from .rendering import normalize_disparity_maps, render, render_path
from .runtime import default_work_dir, detect_hardware, set_seed
from .training import (
    _init_training_history,
    demonstrate_trained_dataset,
    summarize_and_plot_benchmarks,
    train_nerf,
)
from .viewer import (
    build_interactive_360_html,
    display_interactive_360_viewer,
    export_render_videos,
)


DEFAULT_EXAMPLE_DATA_URL = (
    "http://cseweb.ucsd.edu/~viscomp/projects/LF/papers/ECCV20/nerf/nerf_example_data.zip"
)


def _is_url(value: str | os.PathLike) -> bool:
    text = os.fspath(value).strip().lower()
    return text.startswith("http://") or text.startswith("https://")


def download_url_file(
    url: str,
    dest_path: str | os.PathLike,
    *,
    overwrite: bool = False,
    chunk_size: int = 1024 * 1024,
) -> str:
    """Download an HTTP/HTTPS resource atomically with progress reporting."""
    dest = Path(dest_path).expanduser().resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not overwrite and dest.stat().st_size > 0:
        print(f"Using cached download: {dest}")
        return str(dest)

    tmp_path = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "annoted-nerf-project/2.1"})
    print(f"Downloading {url} -> {dest}")
    with urllib.request.urlopen(req, timeout=120) as resp:
        total = resp.headers.get("Content-Length")
        total_bytes = int(total) if total and total.isdigit() else None
        with tmp_path.open("wb") as fh, tqdm(
            total=total_bytes,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc=dest.name,
            leave=False,
        ) as pbar:
            while True:
                buf = resp.read(chunk_size)
                if not buf:
                    break
                fh.write(buf)
                pbar.update(len(buf))
    os.replace(tmp_path, dest)
    return str(dest)


def _extract_archive_safe(archive_path: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    name_low = archive_path.name.lower()
    if name_low.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            for member in zf.infolist():
                target = (out_dir / member.filename).resolve()
                if not str(target).startswith(str(out_dir.resolve())):
                    raise RuntimeError(f"Unsafe zip member path rejected: {member.filename}")
            zf.extractall(out_dir)
    elif name_low.endswith((".tar.gz", ".tgz", ".tar")):
        with tarfile.open(archive_path, "r:*") as tf:
            for member in tf.getmembers():
                target = (out_dir / member.name).resolve()
                if not str(target).startswith(str(out_dir.resolve())):
                    raise RuntimeError(f"Unsafe tar member path rejected: {member.name}")
            tf.extractall(out_dir)


def download_dataset_archive(
    out_dir: str | os.PathLike = "./data",
    url: str | None = None,
    *,
    filename: str | None = None,
    overwrite: bool = False,
) -> str:
    """Download and extract a NeRF dataset archive (defaults to official example `lego` + `fern`)."""
    target_url = url or DEFAULT_EXAMPLE_DATA_URL
    out_root = Path(out_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    inferred_name = filename or os.path.basename(target_url.split("?", 1)[0]) or "nerf_dataset.zip"
    archive_path = Path(download_url_file(target_url, out_root / inferred_name, overwrite=overwrite))
    if archive_path.name.lower().endswith((".zip", ".tar.gz", ".tgz", ".tar")):
        print(f"Extracting {archive_path.name} -> {out_root}")
        _extract_archive_safe(archive_path, out_root)
    return str(out_root)


def download_checkpoint(
    url: str,
    out_path: str | os.PathLike | None = None,
    *,
    out_dir: str | os.PathLike = "./checkpoints",
    overwrite: bool = False,
) -> str:
    """Download a pre-trained `.pt`/`.tar` checkpoint (or archive containing one) and return its path."""
    if out_path is not None:
        dest = Path(out_path).expanduser().resolve()
    else:
        fname = os.path.basename(url.split("?", 1)[0]) or "nerf_model.pt"
        dest = Path(out_dir).expanduser().resolve() / fname

    downloaded = Path(download_url_file(url, dest, overwrite=overwrite))
    if downloaded.name.lower().endswith((".zip", ".tar.gz", ".tgz")):
        extract_dir = downloaded.parent / downloaded.stem.replace(".tar", "")
        _extract_archive_safe(downloaded, extract_dir)
        pts = sorted(extract_dir.rglob("*_model.pt")) or sorted(extract_dir.rglob("*.pt"))
        tars = sorted(extract_dir.rglob("best.tar")) or sorted(extract_dir.rglob("*.tar"))
        candidates = pts or tars
        if not candidates:
            raise FileNotFoundError(
                f"Extracted archive {downloaded} contained no .pt or .tar checkpoint files."
            )
        return str(candidates[0])
    return str(downloaded)


def _save_dataset_preview_grid(data: dict, save_path: str | os.PathLike, show_plots: bool = False) -> str | None:
    train_ids = list(data.get("i_train", []))[:4]
    if not train_ids:
        return None
    fig, axes = plt.subplots(1, len(train_ids), figsize=(3.2 * len(train_ids), 3), squeeze=False)
    for ax, idx in zip(axes[0], train_ids):
        ax.imshow(np.clip(data["images"][idx], 0.0, 1.0))
        ax.set_title(f"Train View #{idx}")
        ax.axis("off")
    plt.tight_layout()
    out_p = os.fspath(save_path)
    os.makedirs(os.path.dirname(os.path.abspath(out_p)), exist_ok=True)
    fig.savefig(out_p, dpi=150, bbox_inches="tight")
    if show_plots:
        plt.show()
    else:
        plt.close(fig)
    return out_p


def render_orbit_and_viewer(
    *,
    expname: str,
    render_out_dir: str,
    hwf: list | tuple,
    K: np.ndarray,
    render_poses: np.ndarray,
    orbit_grid_poses: np.ndarray | None,
    orbit_elevations_deg: list | tuple | None,
    is_360_scene: bool,
    orbit_yaw_range_deg: float,
    chunk: int,
    render_kwargs_test: dict,
    device: torch.device,
    rt_info: dict,
    orbit_render_factor: int = 2,
    render_factor: int = 0,
    video_num_frames: int = 120,
    video_fps: int = 30,
    use_amp: bool = True,
    render_video: bool = True,
    render_viewer: bool = True,
    show_plots: bool = False,
    show_inline_viewer: bool = False,
) -> dict:
    """Render 2D orbit grid HTML viewer and decoupled 30 FPS center-ring RGB/disparity MP4s."""
    os.makedirs(render_out_dir, exist_ok=True)
    amp_render = bool(use_amp and rt_info.get("amp_enabled", False))
    amp_dtype = rt_info.get("amp_dtype", torch.float32)

    grid_poses = orbit_grid_poses
    elevs = list(orbit_elevations_deg) if orbit_elevations_deg else []
    if grid_poses is None or len(grid_poses) == 0:
        elev_offsets = tuple(elevs) if elevs else (-20.0, -10.0, 0.0, 10.0, 20.0)
        grid_poses, elevs = build_spherical_orbit_poses(
            np.asarray(render_poses, dtype=np.float32)[:, :3, :4],
            num_azimuths=24,
            elevation_offsets_deg=elev_offsets,
            is_360=bool(is_360_scene),
            yaw_range_deg=float(orbit_yaw_range_deg),
        )

    grid_rows, grid_cols = grid_poses.shape[:2]
    mid_row = grid_rows // 2
    orbit_rf = int(orbit_render_factor or 0)
    video_rf = int(render_factor or 0)
    n_video = max(1, int(video_num_frames or 120))
    fps = max(1, int(video_fps or 30))

    viewer_html_path = None
    orbit_preview_png = None
    rgbs_grid = None
    disps_grid = None

    if render_viewer:
        flat_grid_poses = np.asarray(grid_poses, dtype=np.float32).reshape(-1, 3, 4)
        print(f"Rendering {grid_rows}x{grid_cols} interactive orbit grid (render_factor={orbit_rf})...")
        novel_rgbs_flat, novel_disps_flat = render_path(
            flat_grid_poses,
            hwf,
            K,
            chunk,
            render_kwargs_test,
            render_factor=orbit_rf,
            device=device,
            amp_enabled=amp_render,
            amp_dtype=amp_dtype,
        )
        rgbs_grid = novel_rgbs_flat.reshape(grid_rows, grid_cols, *novel_rgbs_flat.shape[1:])
        disps_grid = novel_disps_flat.reshape(grid_rows, grid_cols, *novel_disps_flat.shape[1:])
        disps_norm_grid = normalize_disparity_maps(disps_grid)
        heat_grid = np.stack(
            [
                np.uint8(plt.cm.inferno(d)[:, :, :3] * 255)
                for d in disps_norm_grid.reshape(-1, *disps_grid.shape[2:])
            ],
            axis=0,
        ).reshape(grid_rows, grid_cols, *disps_grid.shape[2:], 3)

        viewer_title = f"{expname} ({'360°' if is_360_scene else 'Forward'} 2D Orbit)"
        viewer_html_path = os.path.join(render_out_dir, f"{expname}_360_viewer.html")
        build_interactive_360_html(
            to8b(rgbs_grid),
            viewer_html_path,
            disp_grid=heat_grid,
            elevation_angles_deg=elevs,
            title=viewer_title,
            is_360=bool(is_360_scene),
            yaw_range_deg=float(orbit_yaw_range_deg),
            pingpong=not bool(is_360_scene),
        )
        print("Saved interactive 2D HTML viewer:", viewer_html_path)
        if show_inline_viewer:
            display_interactive_360_viewer(viewer_html_path)

        orbit_preview_png = os.path.join(render_out_dir, f"{expname}_orbit_preview.png")
        cols_pick = np.linspace(0, grid_cols - 1, min(5, grid_cols), dtype=int)
        fig, axes = plt.subplots(1, len(cols_pick), figsize=(3 * len(cols_pick), 3), squeeze=False)
        for ax, col_idx in zip(axes[0], cols_pick):
            ax.imshow(np.clip(rgbs_grid[mid_row, col_idx], 0.0, 1.0))
            ax.set_title(f"Orbit Col {col_idx}")
            ax.axis("off")
        plt.tight_layout()
        fig.savefig(orbit_preview_png, dpi=150, bbox_inches="tight")
        if show_plots:
            plt.show()
        else:
            plt.close(fig)

    video_out = None
    if render_video:
        if rgbs_grid is not None and n_video == grid_cols and video_rf == orbit_rf:
            video_rgbs, video_disps = rgbs_grid[mid_row], disps_grid[mid_row]
        else:
            rposes_arr = np.asarray(render_poses, dtype=np.float32)[:, :3, :4]
            if len(rposes_arr) == n_video and not is_360_scene:
                ring_poses = rposes_arr
            else:
                ring_grid, _ = build_spherical_orbit_poses(
                    rposes_arr,
                    num_azimuths=n_video,
                    elevation_offsets_deg=(0.0,),
                    is_360=bool(is_360_scene),
                    yaw_range_deg=float(orbit_yaw_range_deg),
                )
                ring_poses = ring_grid[0, :, :3, :4]
            print(
                f"Rendering smooth {len(ring_poses)}-frame @ {fps} fps center-ring video "
                f"(render_factor={video_rf})..."
            )
            video_rgbs, video_disps = render_path(
                ring_poses,
                hwf,
                K,
                chunk,
                render_kwargs_test,
                render_factor=video_rf,
                device=device,
                amp_enabled=amp_render,
                amp_dtype=amp_dtype,
            )
        video_out = export_render_videos(
            video_rgbs, video_disps, render_out_dir, prefix=expname, fps=fps
        )
        print("Saved center-ring videos:", video_out["rgb"], "|", video_out["disp_heatmap"])

    return {
        "viewer_html": viewer_html_path,
        "orbit_preview_png": orbit_preview_png,
        "video_out": video_out,
    }


def _build_config_from_inputs(
    *,
    rt_info: dict,
    work_dir: str,
    input_path: str | None = None,
    video_path: str | None = None,
    config_file: str | None = None,
    scene_name: str | None = None,
    factor: int = 4,
    is_360: str | bool = "auto",
    force_extract_video: bool = False,
    video_fallback_fps: float = 3.0,
    auto_run_colmap: bool = True,
    colmap_matcher: str = "auto",
    iterations: int | None = None,
    n_rand: int | None = None,
    n_importance: int | None = None,
    raw_noise_std: float | None = None,
    orbit_render_factor: int | None = None,
    render_factor: int | None = None,
    video_num_frames: int | None = None,
    video_fps: int | None = None,
    render_only: bool = False,
    render_test: bool = False,
    extract_mesh: bool = False,
    ft_path: str | None = None,
    no_reload: bool = False,
    i_embed: int | None = None,
    use_occupancy_grid: bool | None = None,
    scene_contraction: bool | None = None,
    use_appearance_embed: bool | None = None,
    refine_poses: bool | None = None,
    early_stop_patience: int | None = None,
    premultiply_alpha: bool | None = None,
    balance_fg_bg_rays: bool | None = None,
    fg_alpha_threshold: float | None = None,
    bad_bg_img_ids=None,
    disp_opacity_threshold: float | None = None,
) -> tuple[NeRFConfig, str]:
    logs_dir = os.path.join(work_dir, "logs")
    if config_file is not None:
        cfg = load_nerf_txt_config(config_file, rt_info=rt_info, as_dataclass=True)
        if not cfg.basedir:
            cfg.basedir = logs_dir
        detected_case = f"Config file ({config_file})"
        if input_path is not None or video_path is not None:
            src_root = input_path if input_path is not None else os.path.dirname(os.path.abspath(video_path))
            prepared_dir, detected_case = prepare_input_dataset(
                src_root,
                scene_name=scene_name or cfg.expname,
                video_path=video_path,
                factor=factor if factor is not None else cfg.factor,
                force_extract_video=force_extract_video,
                fallback_fps=video_fallback_fps,
                auto_run_colmap=auto_run_colmap,
                colmap_matcher=colmap_matcher,
                work_dir=work_dir,
            )
            cfg.datadir = prepared_dir
    elif input_path is not None or video_path is not None:
        src_root = input_path if input_path is not None else os.path.dirname(os.path.abspath(video_path))
        prepared_dir, detected_case = prepare_input_dataset(
            src_root,
            scene_name=scene_name,
            video_path=video_path,
            factor=factor,
            force_extract_video=force_extract_video,
            fallback_fps=video_fallback_fps,
            auto_run_colmap=auto_run_colmap,
            colmap_matcher=colmap_matcher,
            work_dir=work_dir,
        )
        if find_blender_transforms(prepared_dir) is not None:
            cfg = make_blender_config(
                prepared_dir,
                expname=scene_name or Path(prepared_dir).name,
                training_iterations=iterations,
                rt_info=rt_info,
                basedir=logs_dir,
            )
            if "LINEMOD" in detected_case:
                cfg.dataset_type = "LINEMOD"
        else:
            cfg = make_llff_config(
                prepared_dir,
                expname=scene_name or Path(prepared_dir).name,
                factor=factor,
                training_iterations=iterations,
                spherify=is_360,
                rt_info=rt_info,
                basedir=logs_dir,
            )
    else:
        detected_case = "Synthetic Verification Demo"
        cfg = make_demo_config(
            training_iterations=iterations,
            rt_info=rt_info,
            expname=scene_name or "synthetic_demo",
            basedir=logs_dir,
            datadir=os.path.join(work_dir, "data/synthetic_demo"),
        )

    if scene_name is not None:
        cfg.expname = str(scene_name)
    if iterations is not None:
        cfg.training_iterations = int(iterations)
    if n_rand is not None:
        cfg.N_rand = int(n_rand)
    if n_importance is not None:
        cfg.N_importance = int(n_importance)
    if raw_noise_std is not None:
        cfg.raw_noise_std = float(raw_noise_std)
    if orbit_render_factor is not None:
        cfg.orbit_render_factor = int(orbit_render_factor)
    if render_factor is not None:
        cfg.render_factor = int(render_factor)
    if video_num_frames is not None:
        cfg.video_num_frames = int(video_num_frames)
    if video_fps is not None:
        cfg.video_fps = int(video_fps)
    if ft_path is not None:
        cfg.ft_path = str(ft_path)
    if no_reload:
        cfg.no_reload = True
    if i_embed is not None:
        cfg.i_embed = int(i_embed)
    if use_occupancy_grid is not None:
        cfg.use_occupancy_grid = bool(use_occupancy_grid)
    if scene_contraction is not None:
        cfg.scene_contraction = bool(scene_contraction)
        if cfg.scene_contraction:
            cfg.no_ndc = True
    if use_appearance_embed is not None:
        cfg.use_appearance_embed = bool(use_appearance_embed)
    if refine_poses is not None:
        cfg.refine_poses = bool(refine_poses)
        if cfg.refine_poses:
            cfg.use_batching = False
    if early_stop_patience is not None:
        cfg.early_stop_patience = int(early_stop_patience)
    if premultiply_alpha is not None:
        cfg.premultiply_alpha = bool(premultiply_alpha)
    if balance_fg_bg_rays is not None:
        cfg.balance_fg_bg_rays = bool(balance_fg_bg_rays)
    if fg_alpha_threshold is not None:
        cfg.fg_alpha_threshold = float(fg_alpha_threshold)
    if bad_bg_img_ids is not None:
        from .config import _parse_int_id_list

        cfg.bad_bg_img_ids = _parse_int_id_list(bad_bg_img_ids)
    if disp_opacity_threshold is not None:
        cfg.disp_opacity_threshold = float(disp_opacity_threshold)

    cfg.render_only = bool(render_only)
    cfg.render_test = bool(render_test)
    cfg.run_extract_mesh = bool(extract_mesh)
    return cfg, detected_case


def _reload_tar_for_eval(
    cfg: NeRFConfig,
    data: dict,
    device: torch.device,
    tar_path: str | None = None,
) -> tuple[dict, dict, int]:
    exp_dir = os.path.join(cfg.basedir, cfg.expname)
    ckpt_target = tar_path or os.path.join(exp_dir, "best.tar")
    if not os.path.isfile(ckpt_target):
        ckpt_target = os.path.join(exp_dir, "latest.tar")

    # Temporarily disable create_nerf's optimizer reload if loading best.tar (which intentionally omits optimizer state)
    orig_ft = cfg.ft_path
    orig_no_reload = cfg.no_reload
    is_best_like = os.path.isfile(ckpt_target) and "optimizer_state_dict" not in _load_checkpoint_compat(
        ckpt_target, torch.device("cpu")
    )
    if is_best_like:
        cfg.no_reload = True
        cfg.ft_path = None
    elif os.path.isfile(ckpt_target):
        cfg.ft_path = ckpt_target
        cfg.no_reload = False

    try:
        rk_train, rk_test, step, _, _ = create_nerf(cfg, device, num_images=len(data["poses"]))
    finally:
        cfg.ft_path = orig_ft
        cfg.no_reload = orig_no_reload

    rk_train.update({"near": float(data["near"]), "far": float(data["far"])})
    rk_test.update({"near": float(data["near"]), "far": float(data["far"])})

    if is_best_like and os.path.isfile(ckpt_target):
        ckpt = _load_checkpoint_compat(ckpt_target, torch.device("cpu"))
        clean = lambda sd: {(k[10:] if k.startswith("_orig_mod.") else k): v for k, v in sd.items()}
        _unwrap_compiled(rk_train["network_fn"]).load_state_dict(clean(ckpt["network_fn_state_dict"]))
        fine_net = _unwrap_compiled(rk_train.get("network_fine"))
        if fine_net is not None and ckpt.get("network_fine_state_dict") is not None:
            fine_net.load_state_dict(clean(ckpt["network_fine_state_dict"]))
        embed_fn = _unwrap_compiled(rk_train.get("embed_fn"))
        if embed_fn is not None and ckpt.get("embed_fn_state_dict") is not None and len(list(embed_fn.parameters())) > 0:
            embed_fn.load_state_dict(clean(ckpt["embed_fn_state_dict"]))
        appear_emb = _unwrap_compiled(rk_train.get("appearance_embed"))
        if appear_emb is not None and ckpt.get("appearance_embed_state_dict") is not None:
            appear_emb.load_state_dict(clean(ckpt["appearance_embed_state_dict"]))
        pose_ref = _unwrap_compiled(rk_train.get("pose_refine"))
        if pose_ref is not None and ckpt.get("pose_refine_state_dict") is not None:
            pose_ref.load_state_dict(clean(ckpt["pose_refine_state_dict"]))
        occ_grid = rk_train.get("occupancy_grid")
        if occ_grid is not None and ckpt.get("occ_grid_state_dict") is not None:
            occ_grid.load_state_dict(ckpt["occ_grid_state_dict"])
        step = int(ckpt.get("global_step", 0))

    return rk_train, rk_test, int(step)


def run_training_pipeline(
    *,
    input_path: str | None = None,
    video_path: str | None = None,
    config_file: str | None = None,
    scene_name: str | None = None,
    work_dir: str | None = None,
    factor: int = 4,
    is_360: str | bool = "auto",
    force_extract_video: bool = False,
    video_fallback_fps: float = 3.0,
    auto_run_colmap: bool = True,
    colmap_matcher: str = "auto",
    iterations: int | None = None,
    n_rand: int | None = None,
    n_importance: int | None = None,
    raw_noise_std: float | None = None,
    orbit_elevations_deg=None,
    orbit_azimuths: int | None = None,
    orbit_yaw_range_deg: float = 25.0,
    orbit_render_factor: int = 2,
    render_factor: int | None = None,
    video_num_frames: int = 120,
    video_fps: int = 30,
    render_only: bool = False,
    render_test: bool = False,
    extract_mesh: bool = False,
    mesh_res: int | None = None,
    ft_path: str | None = None,
    no_reload: bool = False,
    i_embed: int | None = None,
    use_occupancy_grid: bool | None = None,
    scene_contraction: bool | None = None,
    use_appearance_embed: bool | None = None,
    refine_poses: bool | None = None,
    early_stop_patience: int | None = None,
    premultiply_alpha: bool | None = None,
    balance_fg_bg_rays: bool | None = None,
    fg_alpha_threshold: float | None = None,
    bad_bg_img_ids=None,
    disp_opacity_threshold: float | None = None,
    skip_video: bool = False,
    skip_viewer: bool = False,
    show_plots: bool = False,
    seed: int = 0,
) -> dict:
    """Run full dataset preparation, training (or render-only reload), evaluation, viewer/MP4 export, and optional 3D mesh extraction."""
    resolved_work_dir = os.path.abspath(os.path.expanduser(work_dir or default_work_dir()))
    os.makedirs(resolved_work_dir, exist_ok=True)
    set_seed(seed)
    rt_info = detect_hardware()
    device = rt_info["device"]
    print(
        f"Runtime: {rt_info['backend']} ({rt_info['accelerator_name']}) | "
        f"AMP={rt_info['amp_dtype']} (enabled={rt_info['amp_enabled']}) | "
        f"WORK_DIR={resolved_work_dir}"
    )

    cfg, detected_case = _build_config_from_inputs(
        rt_info=rt_info,
        work_dir=resolved_work_dir,
        input_path=input_path,
        video_path=video_path,
        config_file=config_file,
        scene_name=scene_name,
        factor=factor,
        is_360=is_360,
        force_extract_video=force_extract_video,
        video_fallback_fps=video_fallback_fps,
        auto_run_colmap=auto_run_colmap,
        colmap_matcher=colmap_matcher,
        iterations=iterations,
        n_rand=n_rand,
        n_importance=n_importance,
        raw_noise_std=raw_noise_std,
        orbit_render_factor=orbit_render_factor,
        render_factor=render_factor,
        video_num_frames=video_num_frames,
        video_fps=video_fps,
        render_only=render_only,
        render_test=render_test,
        extract_mesh=extract_mesh,
        ft_path=ft_path,
        no_reload=no_reload,
        i_embed=i_embed,
        use_occupancy_grid=use_occupancy_grid,
        scene_contraction=scene_contraction,
        use_appearance_embed=use_appearance_embed,
        refine_poses=refine_poses,
        early_stop_patience=early_stop_patience,
        premultiply_alpha=premultiply_alpha,
        balance_fg_bg_rays=balance_fg_bg_rays,
        fg_alpha_threshold=fg_alpha_threshold,
        bad_bg_img_ids=bad_bg_img_ids,
        disp_opacity_threshold=disp_opacity_threshold,
    )

    data = load_dataset(
        cfg,
        orbit_elevations_deg=orbit_elevations_deg,
        orbit_azimuths=orbit_azimuths,
        orbit_yaw_range_deg=orbit_yaw_range_deg,
        runtime_info=rt_info,
    )
    print(
        f"Source: {detected_case} | Scene: {cfg.expname} ({cfg.dataset_type}) | "
        f"Images: {data['images'].shape} | Orbit grid: {data['orbit_grid_poses'].shape[:2]} | "
        f"is_360={data['is_360_scene']} | near/far=({data['near']:.2f}, {data['far']:.2f}) | "
        f"train/val/test={len(data['i_train'])}/{len(data['i_val'])}/{len(data['i_test'])}"
    )

    exp_dir = os.path.join(cfg.basedir, cfg.expname)
    render_out_dir = os.path.join(exp_dir, "renders")
    os.makedirs(render_out_dir, exist_ok=True)
    _save_dataset_preview_grid(data, os.path.join(render_out_dir, "dataset_preview.png"), show_plots=show_plots)

    model_pt_path = os.path.join(exp_dir, f"{cfg.expname}_model.pt")
    if cfg.render_only:
        if ft_path is None and os.path.isfile(model_pt_path):
            loaded = load_standalone_model(
                model_pt_path, device, chunk=cfg.chunk, netchunk=cfg.netchunk, runtime_info=rt_info
            )
            render_kwargs_test = loaded["render_kwargs"]
            if disp_opacity_threshold is not None:
                render_kwargs_test["disp_opacity_threshold"] = float(cfg.disp_opacity_threshold)
            print(f"[RENDER_ONLY] Loaded standalone model (step {loaded['global_step']}): {model_pt_path}")
        else:
            _, render_kwargs_test, ro_step = _reload_tar_for_eval(cfg, data, device, tar_path=ft_path)
            print(f"[RENDER_ONLY] Loaded checkpoint (step {ro_step}) from {exp_dir}")
            if not os.path.isfile(model_pt_path):
                export_standalone_model(cfg, data, render_kwargs_test, ro_step, output_path=model_pt_path)
        hist_path = os.path.join(exp_dir, "benchmark_history.json")
        if os.path.isfile(hist_path):
            with open(hist_path, "r", encoding="utf-8") as fh:
                history = json.load(fh)
        else:
            history = _init_training_history(cfg, rt_info, False, torch.float32)
    else:
        _, render_kwargs_test, _, history = train_nerf(cfg, data, device, rt_info)

    summarize_and_plot_benchmarks(
        history,
        cfg.expname,
        show_plots=show_plots,
        save_path=os.path.join(render_out_dir, "benchmark_curves.png"),
    )

    save_test_dir = os.path.join(render_out_dir, "testset") if cfg.render_test else None
    eval_summary = demonstrate_trained_dataset(
        cfg,
        data,
        render_kwargs_test,
        device,
        rt_info,
        num_views=4,
        render_all_test=bool(cfg.render_test),
        save_test_dir=save_test_dir,
        show_plots=show_plots,
        save_plot_path=os.path.join(render_out_dir, "eval_grid.png"),
    )

    orbit_artifacts = render_orbit_and_viewer(
        expname=cfg.expname,
        render_out_dir=render_out_dir,
        hwf=data["hwf"],
        K=data["K"],
        render_poses=data["render_poses"],
        orbit_grid_poses=data["orbit_grid_poses"],
        orbit_elevations_deg=data["orbit_elevations_deg"],
        is_360_scene=bool(data.get("is_360_scene", cfg.spherify)),
        orbit_yaw_range_deg=float(data.get("orbit_yaw_range_deg", orbit_yaw_range_deg)),
        chunk=cfg.chunk,
        render_kwargs_test=render_kwargs_test,
        device=device,
        rt_info=rt_info,
        orbit_render_factor=int(cfg.orbit_render_factor),
        render_factor=int(cfg.render_factor),
        video_num_frames=int(cfg.video_num_frames),
        video_fps=int(cfg.video_fps),
        use_amp=bool(cfg.use_amp),
        render_video=not skip_video,
        render_viewer=not skip_viewer,
        show_plots=show_plots,
    )

    mesh_result = None
    if cfg.run_extract_mesh:
        target_for_mesh = model_pt_path if os.path.isfile(model_pt_path) else render_kwargs_test
        resolved_n = int(mesh_res) if mesh_res is not None else (256 if getattr(device, "type", "cpu") == "cuda" else 128)
        mesh_result = extract_mesh_from_model(
            target_for_mesh,
            out_dir=os.path.join(exp_dir, "mesh"),
            expname=cfg.expname,
            device=device,
            N=resolved_n,
            bound="auto",
            auto_crop=True,
            prune_floaters=True,
            auto_threshold=True,
            max_triangles=200000,
            bake_colors=True,
            render_turntable=True,
            n_frames=60,
            fps=30,
            show_plots=show_plots,
        )

    show_saved_model_files(exp_dir)
    return {
        "exp_dir": exp_dir,
        "model_pt": model_pt_path if os.path.isfile(model_pt_path) else None,
        "history": history,
        "eval_summary": eval_summary,
        "orbit_artifacts": orbit_artifacts,
        "mesh_result": mesh_result,
    }


def run_checkpoint_inference(
    checkpoint: str,
    *,
    out_dir: str | None = None,
    work_dir: str | None = None,
    input_path: str | None = None,
    config_file: str | None = None,
    factor: int = 4,
    is_360: str | bool = "auto",
    chunk: int | None = None,
    netchunk: int | None = None,
    render_factor: int = 0,
    orbit_render_factor: int = 2,
    video_num_frames: int = 120,
    video_fps: int = 30,
    extract_mesh: bool = False,
    mesh_res: int | None = None,
    render_test: bool = False,
    disp_opacity_threshold: float | None = None,
    skip_video: bool = False,
    skip_viewer: bool = False,
    show_plots: bool = False,
) -> dict:
    """Load a trained `*_model.pt` (local path or URL) or `.tar` checkpoint and immediately generate renders, videos, 360 HTML viewer, and optional 3D mesh."""
    resolved_work_dir = os.path.abspath(os.path.expanduser(work_dir or default_work_dir()))
    rt_info = detect_hardware()
    device = rt_info["device"]
    print(
        f"Runtime: {rt_info['backend']} ({rt_info['accelerator_name']}) | "
        f"AMP={rt_info['amp_dtype']} (enabled={rt_info['amp_enabled']})"
    )

    if _is_url(checkpoint):
        ckpt_path = download_checkpoint(
            checkpoint,
            out_dir=os.path.join(resolved_work_dir, "checkpoints"),
        )
    else:
        ckpt_path = os.path.abspath(os.path.expanduser(checkpoint))
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Checkpoint file not found: {ckpt_path}")

    if ckpt_path.lower().endswith(".tar"):
        if input_path is None and config_file is None:
            raise ValueError(
                "Raw `.tar` checkpoints (best.tar / latest.tar) do not bundle camera intrinsics/poses. "
                "Either pass a standalone `*_model.pt` checkpoint for zero-dataset inference, or pass "
                "`--input <dataset_dir>` / `--config <config.txt>` alongside the `.tar` file."
            )
        return run_training_pipeline(
            input_path=input_path,
            config_file=config_file,
            work_dir=resolved_work_dir,
            factor=factor,
            is_360=is_360,
            orbit_render_factor=orbit_render_factor,
            render_factor=render_factor,
            video_num_frames=video_num_frames,
            video_fps=video_fps,
            render_only=True,
            render_test=render_test,
            extract_mesh=extract_mesh,
            mesh_res=mesh_res,
            ft_path=ckpt_path,
            disp_opacity_threshold=disp_opacity_threshold,
            skip_video=skip_video,
            skip_viewer=skip_viewer,
            show_plots=show_plots,
        )

    standalone = load_standalone_model(
        ckpt_path,
        device,
        chunk=chunk,
        netchunk=netchunk,
        runtime_info=rt_info,
    )
    expname = str(standalone["expname"])
    resolved_out_dir = os.path.abspath(
        os.path.expanduser(out_dir or os.path.join(os.path.dirname(ckpt_path), f"{expname}_outputs"))
    )
    render_out_dir = os.path.join(resolved_out_dir, "renders")
    os.makedirs(render_out_dir, exist_ok=True)

    H, W, focal = standalone["hwf"]
    rk = standalone["render_kwargs"]
    if disp_opacity_threshold is not None:
        rk["disp_opacity_threshold"] = float(disp_opacity_threshold)
    print(
        f"Loaded standalone model '{expname}' (step={standalone['global_step']}, "
        f"{int(W)}x{int(H)}, focal={float(focal):.1f}, is_360={standalone['is_360_scene']})"
    )

    # Immediate single-frame verification render
    rf = max(0, int(render_factor))
    H_r = max(1, int(H) // (2 ** rf)) if rf > 0 else int(H)
    W_r = max(1, int(W) // (2 ** rf)) if rf > 0 else int(W)
    K_r = standalone["K"].copy()
    if rf > 0:
        scale = 1.0 / float(2 ** rf)
        K_r[0, 0] *= scale
        K_r[1, 1] *= scale
        K_r[0, 2] *= scale
        K_r[1, 2] *= scale
    pose0 = torch.as_tensor(standalone["render_poses"][0], dtype=torch.float32, device=device)
    with torch.inference_mode():
        rgb0, disp0, _, _ = render(
            H_r, W_r, K_r, chunk=standalone["chunk"], c2w=pose0, **rk
        )
    preview_png = os.path.join(render_out_dir, f"{expname}_preview.png")
    imageio.imwrite(preview_png, to8b(rgb0.float().cpu().numpy()))
    print("Saved immediate verification preview:", preview_png)

    orbit_artifacts = render_orbit_and_viewer(
        expname=expname,
        render_out_dir=render_out_dir,
        hwf=standalone["hwf"],
        K=standalone["K"],
        render_poses=standalone["render_poses"],
        orbit_grid_poses=standalone.get("orbit_grid_poses"),
        orbit_elevations_deg=standalone.get("orbit_elevations_deg"),
        is_360_scene=bool(standalone["is_360_scene"]),
        orbit_yaw_range_deg=float(standalone.get("orbit_yaw_range_deg", 25.0)),
        chunk=standalone["chunk"],
        render_kwargs_test=rk,
        device=device,
        rt_info=rt_info,
        orbit_render_factor=int(orbit_render_factor),
        render_factor=int(render_factor),
        video_num_frames=int(video_num_frames),
        video_fps=int(video_fps),
        use_amp=bool(rt_info.get("amp_enabled", False)),
        render_video=not skip_video,
        render_viewer=not skip_viewer,
        show_plots=show_plots,
    )

    eval_summary = None
    if input_path is not None:
        cfg_eval, _ = _build_config_from_inputs(
            rt_info=rt_info,
            work_dir=resolved_work_dir,
            input_path=input_path,
            scene_name=expname,
            factor=factor,
            is_360=is_360,
            render_only=True,
            render_test=render_test,
        )
        cfg_eval.chunk = int(standalone["chunk"])
        cfg_eval.netchunk = int(standalone["netchunk"])
        data_eval = load_dataset(cfg_eval, runtime_info=rt_info)
        eval_summary = demonstrate_trained_dataset(
            cfg_eval,
            data_eval,
            rk,
            device,
            rt_info,
            num_views=4,
            render_all_test=bool(render_test),
            save_test_dir=os.path.join(render_out_dir, "testset") if render_test else None,
            show_plots=show_plots,
            save_plot_path=os.path.join(render_out_dir, "eval_grid.png"),
        )

    mesh_result = None
    if extract_mesh:
        resolved_n = int(mesh_res) if mesh_res is not None else (256 if getattr(device, "type", "cpu") == "cuda" else 128)
        mesh_result = extract_mesh_from_model(
            ckpt_path,
            out_dir=os.path.join(resolved_out_dir, "mesh"),
            expname=expname,
            device=device,
            N=resolved_n,
            bound="auto",
            auto_crop=True,
            prune_floaters=True,
            auto_threshold=True,
            max_triangles=200000,
            bake_colors=True,
            render_turntable=True,
            n_frames=60,
            fps=30,
            show_plots=show_plots,
        )

    show_saved_model_files(resolved_out_dir)
    return {
        "checkpoint_path": ckpt_path,
        "out_dir": resolved_out_dir,
        "preview_png": preview_png,
        "orbit_artifacts": orbit_artifacts,
        "eval_summary": eval_summary,
        "mesh_result": mesh_result,
    }
