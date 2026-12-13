"""Headless COLMAP Structure-from-Motion execution and pose generation."""

from __future__ import annotations

import os
import shutil
import subprocess

import torch

from .colmap import convert_sparse_to_poses_bounds
from .discovery import find_sparse_dir
from .media import minify_images_python


def _colmap_help_text(subcommand: str = "feature_extractor") -> str:
    if shutil.which("colmap") is None:
        return ""
    cmd = ["colmap", subcommand, "-h"] if subcommand else ["colmap", "-h"]
    try:
        return subprocess.check_output(cmd, stderr=subprocess.STDOUT, text=True, timeout=10)
    except Exception:
        return ""


def run_colmap(
    basedir: str,
    match_type: str | None = "auto",
    is_video: bool = False,
    camera_model: str = "SIMPLE_RADIAL",
) -> str:
    """Execute headless COLMAP feature extraction, adaptive matching, and sparse mapping."""
    if shutil.which("colmap") is None:
        raise RuntimeError(
            "COLMAP binary ('colmap') not found on PATH. Install COLMAP or provide precomputed sparse/ or poses_bounds.npy."
        )

    img_dir = os.path.join(basedir, "images")
    if not os.path.isdir(img_dir):
        raise FileNotFoundError(f"Expected images directory for COLMAP: {img_dir}")

    num_imgs = 0
    for _, _, fnames in os.walk(img_dir):
        for fname in fnames:
            if not fname.startswith(".") and fname.lower().endswith((".jpg", ".jpeg", ".png")):
                num_imgs += 1
    if num_imgs < 2:
        raise ValueError(f"COLMAP requires at least 2 images in {img_dir}, found {num_imgs}.")

    if match_type in (None, "", "auto"):
        resolved_matcher = "sequential_matcher" if (is_video or num_imgs > 150) else "exhaustive_matcher"
    else:
        resolved_matcher = str(match_type)

    db_path = os.path.join(basedir, "database.db")
    logfile_name = os.path.join(basedir, "colmap_output.txt")
    headless_no_display = (not os.environ.get("DISPLAY")) or (not torch.cuda.is_available())

    feat_help = _colmap_help_text("feature_extractor")
    feature_extractor_args = [
        "colmap",
        "feature_extractor",
        "--database_path",
        db_path,
        "--image_path",
        img_dir,
        "--ImageReader.single_camera",
        "1",
        "--ImageReader.camera_model",
        str(camera_model),
    ]
    if headless_no_display:
        if "FeatureExtraction.use_gpu" in feat_help:
            feature_extractor_args.extend(["--FeatureExtraction.use_gpu", "0"])
        elif "SiftExtraction.use_gpu" in feat_help or not feat_help:
            feature_extractor_args.extend(["--SiftExtraction.use_gpu", "0"])

    match_help = _colmap_help_text(resolved_matcher)
    matcher_args = [
        "colmap",
        resolved_matcher,
        "--database_path",
        db_path,
    ]
    if headless_no_display:
        if "FeatureMatching.use_gpu" in match_help:
            matcher_args.extend(["--FeatureMatching.use_gpu", "0"])
        elif "SiftMatching.use_gpu" in match_help or not match_help:
            matcher_args.extend(["--SiftMatching.use_gpu", "0"])

    sparse_root = os.path.join(basedir, "sparse")
    os.makedirs(sparse_root, exist_ok=True)
    mapper_args = [
        "colmap",
        "mapper",
        "--database_path",
        db_path,
        "--image_path",
        img_dir,
        "--output_path",
        sparse_root,
    ]

    print(f"Running COLMAP on {num_imgs} images using '{resolved_matcher}'...")
    with open(logfile_name, "w", encoding="utf-8") as logfile:
        feat_out = subprocess.check_output(feature_extractor_args, stderr=subprocess.STDOUT, text=True)
        logfile.write(feat_out)
        match_out = subprocess.check_output(matcher_args, stderr=subprocess.STDOUT, text=True)
        logfile.write(match_out)
        map_out = subprocess.check_output(mapper_args, stderr=subprocess.STDOUT, text=True)
        logfile.write(map_out)

    resolved_sparse = find_sparse_dir(basedir) or os.path.join(sparse_root, "0")
    print(f"Finished COLMAP reconstruction -> {resolved_sparse} (log: {logfile_name})")
    return resolved_sparse


def gen_poses(
    basedir: str,
    match_type: str | None = "auto",
    factors: list[int] | tuple[int, ...] | None = None,
    is_video: bool = False,
) -> bool:
    """Run COLMAP if needed and convert `sparse/` into `poses_bounds.npy`, `colmap_meta.json`, and downsampled images."""
    sparse_dir = find_sparse_dir(basedir)
    if sparse_dir is None:
        run_colmap(basedir, match_type=match_type, is_video=is_video)
        sparse_dir = find_sparse_dir(basedir)
    if sparse_dir is None:
        raise RuntimeError(f"COLMAP failed to produce a valid sparse reconstruction under {basedir}/sparse")

    convert_sparse_to_poses_bounds(sparse_dir, os.path.join(basedir, "poses_bounds.npy"))
    if factors is not None:
        for f in factors:
            if f is not None and int(f) > 1:
                minify_images_python(basedir, factor=int(f))
    return True
