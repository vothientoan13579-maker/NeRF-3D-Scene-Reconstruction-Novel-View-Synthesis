"""Command-line interface for Annoted NeRF Project."""

from __future__ import annotations

import argparse
import importlib.util
import platform
import shutil
import sys

import torch

from .mesh import extract_mesh_from_model
from .pipeline import (
    DEFAULT_EXAMPLE_DATA_URL,
    download_checkpoint,
    download_dataset_archive,
    run_checkpoint_inference,
    run_training_pipeline,
)
from .runtime import default_work_dir, detect_hardware


def _parse_is_360(raw: str) -> str | bool:
    low = str(raw).strip().lower()
    if low == "auto":
        return "auto"
    if low in ("true", "1", "yes", "on"):
        return True
    if low in ("false", "0", "no", "off"):
        return False
    raise argparse.ArgumentTypeError(f"Expected auto|true|false for --is-360, got {raw!r}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="annoted-nerf",
        description="Annoted NeRF Project: Universal Hardware NeRF training, inference, 360 HTML viewer, and 3D mesh CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. info
    sub.add_parser("info", help="Check Python, PyTorch, CUDA/MPS/CPU accelerator tier, COLMAP, and pyrender status.")

    # 2. download-data
    p_dl_data = sub.add_parser(
        "download-data",
        help="Download and extract a dataset archive (defaults to official example lego + fern).",
    )
    p_dl_data.add_argument("--out-dir", default="./data", help="Destination directory for downloaded dataset.")
    p_dl_data.add_argument(
        "--url",
        default=DEFAULT_EXAMPLE_DATA_URL,
        help="Archive URL (.zip/.tar.gz). Defaults to official UCSD nerf_example_data.zip.",
    )
    p_dl_data.add_argument("--overwrite", action="store_true", help="Re-download archive even if cached locally.")

    # 3. download-checkpoint
    p_dl_ckpt = sub.add_parser(
        "download-checkpoint",
        help="Download a pre-trained standalone *_model.pt (or .tar / .zip) checkpoint from a URL.",
    )
    p_dl_ckpt.add_argument("--url", required=True, help="Direct HTTP(S) URL to a .pt, .tar, or .zip checkpoint.")
    p_dl_ckpt.add_argument("--out", default=None, help="Exact destination file path (optional).")
    p_dl_ckpt.add_argument("--out-dir", default="./checkpoints", help="Directory when --out is omitted.")
    p_dl_ckpt.add_argument("--overwrite", action="store_true", help="Re-download even if file exists.")

    # 4. train
    p_train = sub.add_parser(
        "train",
        help="Prepare input (LLFF/COLMAP/Blender/raw photos/video/demo), train NeRF, and export renders + viewer + optional mesh.",
    )
    p_train.add_argument("--input", dest="input_path", default=None, help="Path to dataset folder (omit for synthetic demo).")
    p_train.add_argument("--video", dest="video_path", default=None, help="Path to raw input video (.mp4/.mov).")
    p_train.add_argument("--config", dest="config_file", default=None, help="Optional .txt config file path.")
    p_train.add_argument("--scene-name", default=None, help="Experiment / output folder name.")
    p_train.add_argument("--work-dir", default=default_work_dir(), help="Workspace root for logs and staged data.")
    p_train.add_argument("--factor", type=int, default=4, help="Image downsampling factor for LLFF/COLMAP scenes.")
    p_train.add_argument("--is-360", type=_parse_is_360, default="auto", help="Scene geometry mode: auto | true | false.")
    p_train.add_argument("--iterations", type=int, default=None, help="Override training iterations.")
    p_train.add_argument("--n-rand", type=int, default=None, help="Override rays per training step.")
    p_train.add_argument("--n-importance", type=int, default=None, help="Override fine importance samples.")
    p_train.add_argument("--raw-noise-std", type=float, default=None, help="Override density regularization noise.")
    p_train.add_argument("--force-extract-video", action="store_true", help="Force re-extracting frames from --video.")
    p_train.add_argument("--video-fallback-fps", type=float, default=3.0, help="FPS when extracting unposed video.")
    p_train.add_argument("--no-auto-colmap", action="store_true", help="Disable automatic COLMAP execution.")
    p_train.add_argument(
        "--colmap-matcher",
        default="auto",
        choices=("auto", "exhaustive_matcher", "sequential_matcher", "vocab_tree_matcher"),
        help="COLMAP feature matcher selection.",
    )
    p_train.add_argument("--i-embed", type=int, choices=(-1, 0, 1), default=None, help="0=Fourier, 1=HashEmbedder, -1=Identity.")
    p_train.add_argument("--use-occupancy-grid", action="store_true", default=None, help="Enable 128^3 empty-space OccupancyGrid.")
    p_train.add_argument("--scene-contraction", action="store_true", default=None, help="Enable Mip-NeRF 360 spatial contraction.")
    p_train.add_argument("--use-appearance-embed", action="store_true", default=None, help="Enable per-image appearance codes.")
    p_train.add_argument("--refine-poses", action="store_true", default=None, help="Enable SE(3) camera pose refinement.")
    p_train.add_argument("--early-stop-patience", type=int, default=None, help="Validation checks before early stop (0 disables).")
    p_train.add_argument("--premultiply-alpha", action="store_true", default=None, help="Premultiply RGBA training RGBs by alpha (images *= alphas) when white_bkgd=False.")
    p_train.add_argument("--balance-fg-bg-rays", action="store_true", default=None, help="Sample a 50/50 split of foreground and background rays using RGBA alphas.")
    p_train.add_argument("--fg-alpha-threshold", type=float, default=None, help="Alpha cutoff distinguishing foreground from background rays (default: 0.5).")
    p_train.add_argument("--bad-bg-img-ids", default=None, help="Comma-separated image IDs/ranges (e.g. '17-38') whose background rays are excluded during balanced sampling.")
    p_train.add_argument("--disp-opacity-threshold", type=float, default=None, help="Zero out test disparity where accumulated ray opacity <= threshold (e.g. 0.5).")
    p_train.add_argument("--ft-path", default=None, help="Explicit .tar checkpoint path to resume or render from.")
    p_train.add_argument("--no-reload", action="store_true", help="Ignore existing checkpoints and train from step 0.")
    p_train.add_argument("--render-only", action="store_true", help="Skip training and reload saved checkpoint for evaluation/renders.")
    p_train.add_argument("--render-test", action="store_true", help="Evaluate all held-out test views and save testset/*.png.")
    p_train.add_argument("--extract-mesh", action="store_true", help="Extract colored 3D mesh (.glb/.ply/.obj/.dae + turntable MP4).")
    p_train.add_argument("--mesh-res", type=int, default=None, help="Marching Cubes resolution N (default: 256 CUDA / 128 otherwise).")
    p_train.add_argument("--orbit-factor", type=int, default=2, help="Downsample factor for interactive 2D orbit grid.")
    p_train.add_argument("--render-factor", type=int, default=None, help="Downsample factor for smooth MP4 renders.")
    p_train.add_argument("--video-frames", type=int, default=120, help="Frame count for center-ring MP4.")
    p_train.add_argument("--video-fps", type=int, default=30, help="FPS for center-ring MP4.")
    p_train.add_argument("--skip-video", action="store_true", help="Skip center-ring MP4 rendering.")
    p_train.add_argument("--skip-viewer", action="store_true", help="Skip 2D orbit HTML viewer rendering.")
    p_train.add_argument("--show-plots", action="store_true", help="Display Matplotlib figures interactively instead of only saving PNGs.")
    p_train.add_argument("--seed", type=int, default=0, help="Random seed.")

    # 5. infer (immediate output from downloaded checkpoint!)
    p_infer = sub.add_parser(
        "infer",
        help="Load a trained *_model.pt (local path or URL) or .tar checkpoint and immediately generate renders, videos, 360 HTML viewer, and optional 3D mesh.",
    )
    p_infer.add_argument("--checkpoint", required=True, help="Local path or http(s):// URL to *_model.pt (or .tar with --input).")
    p_infer.add_argument("--out-dir", default=None, help="Output directory (defaults beside checkpoint).")
    p_infer.add_argument("--work-dir", default=default_work_dir(), help="Workspace root when downloading checkpoints or evaluating .tar.")
    p_infer.add_argument("--input", dest="input_path", default=None, help="Optional dataset path (required for .tar checkpoints or test metrics).")
    p_infer.add_argument("--config", dest="config_file", default=None, help="Optional .txt config path when loading .tar checkpoints.")
    p_infer.add_argument("--factor", type=int, default=4, help="Dataset factor when --input is passed.")
    p_infer.add_argument("--is-360", type=_parse_is_360, default="auto", help="Geometry mode when --input is passed.")
    p_infer.add_argument("--chunk", type=int, default=None, help="Ray batch chunk size override.")
    p_infer.add_argument("--netchunk", type=int, default=None, help="Point MLP chunk size override.")
    p_infer.add_argument("--render-factor", type=int, default=0, help="Downsample factor for preview & MP4 video (e.g. 2 for fast preview).")
    p_infer.add_argument("--orbit-factor", type=int, default=2, help="Downsample factor for interactive 2D orbit grid.")
    p_infer.add_argument("--video-frames", type=int, default=120, help="Center-ring MP4 frame count.")
    p_infer.add_argument("--video-fps", type=int, default=30, help="Center-ring MP4 FPS.")
    p_infer.add_argument("--render-test", action="store_true", help="Evaluate full test split when --input is provided.")
    p_infer.add_argument("--extract-mesh", action="store_true", help="Also extract colored 3D mesh (.glb/.ply/.obj/.dae + turntable MP4).")
    p_infer.add_argument("--mesh-res", type=int, default=None, help="Marching Cubes resolution N.")
    p_infer.add_argument("--disp-opacity-threshold", type=float, default=None, help="Zero out disparity where accumulated ray opacity <= threshold (e.g. 0.5).")
    p_infer.add_argument("--skip-video", action="store_true", help="Skip center-ring MP4 export.")
    p_infer.add_argument("--skip-viewer", action="store_true", help="Skip interactive 2D HTML viewer export.")
    p_infer.add_argument("--show-plots", action="store_true", help="Display Matplotlib figures interactively.")

    # 6. extract-mesh
    p_mesh = sub.add_parser(
        "extract-mesh",
        help="Extract colored 3D mesh (.glb/.ply/.obj/.dae) and turntable MP4 directly from a *_model.pt checkpoint.",
    )
    p_mesh.add_argument("--checkpoint", required=True, help="Path (or URL) to standalone *_model.pt checkpoint.")
    p_mesh.add_argument("--out-dir", default=None, help="Mesh output directory (defaults to <ckpt_dir>/mesh).")
    p_mesh.add_argument("--expname", default=None, help="Output filename prefix.")
    p_mesh.add_argument("--N", type=int, default=128, help="Marching Cubes grid resolution.")
    p_mesh.add_argument("--max-triangles", type=int, default=200000, help="Target max triangle count after 2D decimation.")
    p_mesh.add_argument("--no-auto-crop", action="store_true", help="Disable automatic foreground bounding box crop.")
    p_mesh.add_argument("--no-prune-floaters", action="store_true", help="Keep disconnected floating mesh islands.")
    p_mesh.add_argument("--no-bake-colors", action="store_true", help="Skip inward-ray vertex color baking.")
    p_mesh.add_argument("--no-turntable", action="store_true", help="Skip 3D turntable MP4 rendering.")
    p_mesh.add_argument("--turntable-frames", type=int, default=60, help="Turntable MP4 frame count.")
    p_mesh.add_argument("--fps", type=int, default=30, help="Turntable MP4 FPS.")
    p_mesh.add_argument("--show-plots", action="store_true", help="Show sigma histogram and mesh render preview.")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "info":
        rt = detect_hardware()
        print(f"Python       : {platform.python_version()} ({sys.executable})")
        print(f"Platform     : {platform.platform()}")
        print(f"PyTorch      : {torch.__version__}")
        print(f"Accelerator  : {rt['backend']} ({rt['accelerator_name']})")
        print(f"AMP          : {rt['amp_dtype']} (enabled={rt['amp_enabled']})")
        print(f"Defaults     : chunk={rt['default_chunk']}, netchunk={rt['default_netchunk']}, iters={rt['default_iters']}")
        print(f"COLMAP CLI   : {shutil.which('colmap') or 'not found on PATH'}")
        print(f"pyrender EGL : {'installed' if importlib.util.find_spec('pyrender') else 'not installed (CPU software fallback)'}")
        return 0

    if args.command == "download-data":
        out = download_dataset_archive(args.out_dir, url=args.url, overwrite=args.overwrite)
        print(f"Dataset ready under: {out}")
        return 0

    if args.command == "download-checkpoint":
        out = download_checkpoint(
            args.url, out_path=args.out, out_dir=args.out_dir, overwrite=args.overwrite
        )
        print(f"Checkpoint ready at: {out}")
        return 0

    if args.command == "train":
        run_training_pipeline(
            input_path=args.input_path,
            video_path=args.video_path,
            config_file=args.config_file,
            scene_name=args.scene_name,
            work_dir=args.work_dir,
            factor=args.factor,
            is_360=args.is_360,
            force_extract_video=args.force_extract_video,
            video_fallback_fps=args.video_fallback_fps,
            auto_run_colmap=not args.no_auto_colmap,
            colmap_matcher=args.colmap_matcher,
            iterations=args.iterations,
            n_rand=args.n_rand,
            n_importance=args.n_importance,
            raw_noise_std=args.raw_noise_std,
            orbit_render_factor=args.orbit_factor,
            render_factor=args.render_factor,
            video_num_frames=args.video_frames,
            video_fps=args.video_fps,
            render_only=args.render_only,
            render_test=args.render_test,
            extract_mesh=args.extract_mesh,
            mesh_res=args.mesh_res,
            ft_path=args.ft_path,
            no_reload=args.no_reload,
            i_embed=args.i_embed,
            use_occupancy_grid=args.use_occupancy_grid,
            scene_contraction=args.scene_contraction,
            use_appearance_embed=args.use_appearance_embed,
            refine_poses=args.refine_poses,
            early_stop_patience=args.early_stop_patience,
            premultiply_alpha=args.premultiply_alpha,
            balance_fg_bg_rays=args.balance_fg_bg_rays,
            fg_alpha_threshold=args.fg_alpha_threshold,
            bad_bg_img_ids=args.bad_bg_img_ids,
            disp_opacity_threshold=args.disp_opacity_threshold,
            skip_video=args.skip_video,
            skip_viewer=args.skip_viewer,
            show_plots=args.show_plots,
            seed=args.seed,
        )
        return 0

    if args.command == "infer":
        run_checkpoint_inference(
            args.checkpoint,
            out_dir=args.out_dir,
            work_dir=args.work_dir,
            input_path=args.input_path,
            config_file=args.config_file,
            factor=args.factor,
            is_360=args.is_360,
            chunk=args.chunk,
            netchunk=args.netchunk,
            render_factor=args.render_factor,
            orbit_render_factor=args.orbit_factor,
            video_num_frames=args.video_frames,
            video_fps=args.video_fps,
            extract_mesh=args.extract_mesh,
            mesh_res=args.mesh_res,
            render_test=args.render_test,
            disp_opacity_threshold=args.disp_opacity_threshold,
            skip_video=args.skip_video,
            skip_viewer=args.skip_viewer,
            show_plots=args.show_plots,
        )
        return 0

    if args.command == "extract-mesh":
        rt = detect_hardware()
        ckpt = args.checkpoint
        if ckpt.strip().lower().startswith(("http://", "https://")):
            ckpt = download_checkpoint(ckpt)
        extract_mesh_from_model(
            ckpt,
            out_dir=args.out_dir,
            expname=args.expname,
            device=rt["device"],
            N=args.N,
            max_triangles=args.max_triangles,
            auto_crop=not args.no_auto_crop,
            prune_floaters=not args.no_prune_floaters,
            bake_colors=not args.no_bake_colors,
            render_turntable=not args.no_turntable,
            n_frames=args.turntable_frames,
            fps=args.fps,
            show_plots=args.show_plots,
        )
        return 0

    parser.print_help()
    return 1
