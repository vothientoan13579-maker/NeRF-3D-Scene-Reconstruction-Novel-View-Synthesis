"""Annoted NeRF Project: Universal Hardware & General-Dataset NeRF Package."""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

from .checkpoint import create_nerf, export_standalone_model, load_standalone_model
from .config import (
    NeRFConfig,
    load_nerf_txt_config,
    make_blender_config,
    make_demo_config,
    make_llff_config,
    write_nerf_txt_config,
)
from .datasets import (
    detect_scene_geometry_mode,
    download_example_data,
    generate_synthetic_scene,
    load_blender_data,
    load_dataset,
    load_llff_data,
    prepare_input_dataset,
)
from .mesh import extract_mesh_from_model
from .pipeline import (
    download_checkpoint,
    download_dataset_archive,
    run_checkpoint_inference,
    run_training_pipeline,
)
from .rendering import render, render_path
from .runtime import StepTimer, default_work_dir, detect_hardware, set_seed
from .training import demonstrate_trained_dataset, summarize_and_plot_benchmarks, train_nerf
from .viewer import build_interactive_360_html, export_render_videos

__all__ = [
    "NeRFConfig",
    "StepTimer",
    "build_interactive_360_html",
    "create_nerf",
    "default_work_dir",
    "demonstrate_trained_dataset",
    "detect_hardware",
    "detect_scene_geometry_mode",
    "download_checkpoint",
    "download_dataset_archive",
    "download_example_data",
    "export_render_videos",
    "export_standalone_model",
    "extract_mesh_from_model",
    "generate_synthetic_scene",
    "load_blender_data",
    "load_dataset",
    "load_llff_data",
    "load_nerf_txt_config",
    "load_standalone_model",
    "make_blender_config",
    "make_demo_config",
    "make_llff_config",
    "prepare_input_dataset",
    "render",
    "render_path",
    "run_checkpoint_inference",
    "run_training_pipeline",
    "set_seed",
    "summarize_and_plot_benchmarks",
    "train_nerf",
    "write_nerf_txt_config",
]
