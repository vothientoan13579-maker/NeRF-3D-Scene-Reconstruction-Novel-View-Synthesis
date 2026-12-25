"""Input staging, auto scene-geometry detection, and multi-format dataset loaders."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess

import cv2
import numpy as np
import torch

from .colmap import (
    _build_colmap_meta_dict,
    _load_colmap_meta,
    _read_colmap_sparse,
    convert_sparse_to_poses_bounds,
)
from .config import NeRFConfig
from .discovery import (
    _VALID_IMG_EXTS,
    find_blender_transforms,
    find_image_files,
    find_poses_file,
    find_sparse_dir,
    find_video_file,
)
from .media import (
    extract_video_frames,
    load_image_calibration_aware,
    minify_images_python,
    undistort_image_with_meta,
)
from .runtime import default_work_dir
from .sfm import gen_poses


def _resolve_registered_image_paths(imgdir: str, registered_names: list[str], allow_ext_swap: bool = False) -> list[str]:
    rel_map = {}
    rel_stem_map = {}
    base_map = {}
    base_stem_map = {}
    for root, _, fnames in os.walk(imgdir):
        for fname in sorted(fnames):
            if fname.startswith(".") or not fname.lower().endswith(_VALID_IMG_EXTS):
                continue
            abs_p = os.path.join(root, fname)
            rel_p = os.path.relpath(abs_p, imgdir).replace("\\", "/")
            rel_stem = os.path.splitext(rel_p)[0]
            base_stem = os.path.splitext(fname)[0]
            rel_map[rel_p] = abs_p
            rel_stem_map.setdefault(rel_stem, abs_p)
            base_map.setdefault(fname, []).append(abs_p)
            base_stem_map.setdefault(base_stem, []).append(abs_p)

    resolved = []
    for reg_name in registered_names:
        norm_rel = reg_name.replace("\\", "/").lstrip("./")
        norm_stem = os.path.splitext(norm_rel)[0]
        base = os.path.basename(norm_rel)
        base_stem = os.path.splitext(base)[0]
        hit = rel_map.get(norm_rel)
        if hit is None and allow_ext_swap:
            hit = rel_stem_map.get(norm_stem)
        if hit is None and len(base_map.get(base, [])) == 1:
            hit = base_map[base][0]
        if hit is None and allow_ext_swap and len(base_stem_map.get(base_stem, [])) == 1:
            hit = base_stem_map[base_stem][0]
        if hit is None:
            raise FileNotFoundError(f"Registered image '{reg_name}' not found in {imgdir}")
        resolved.append(hit)
    return resolved


def prepare_input_dataset(
    input_path: str,
    scene_name: str | None = None,
    video_path: str | None = None,
    factor: int = 4,
    force_extract_video: bool = False,
    fallback_fps: float = 3.0,
    auto_run_colmap: bool | None = None,
    colmap_matcher: str | None = None,
    work_dir: str | None = None,
) -> tuple[str, str]:
    src = os.path.abspath(input_path)
    if not os.path.exists(src):
        raise FileNotFoundError(f"Input path does not exist: {src}")

    blender_tf_direct = find_blender_transforms(src)
    if blender_tf_direct is not None:
        blender_root = os.path.dirname(os.path.abspath(blender_tf_direct))
        try:
            with open(blender_tf_direct, "r", encoding="utf-8") as fp:
                tf_meta = json.load(fp)
            is_linemod = bool(
                "camera_angle_x" not in tf_meta
                and tf_meta.get("frames")
                and "intrinsic_matrix" in tf_meta["frames"][0]
            )
        except Exception:
            is_linemod = False
        ds_label = "LINEMOD (transforms_train.json)" if is_linemod else "Blender Synthetic (transforms_train.json)"
        print(f"Detected {ds_label} -> {blender_root}")
        return blender_root, ds_label

    if os.path.isfile(src):
        video_path = video_path or src
        src = os.path.dirname(src)

    _fallback_wd = default_work_dir() if "default_work_dir" in globals() else os.path.expanduser("~/annoted_nerf_results")
    work_dir = str(work_dir or globals().get("WORK_DIR") or _fallback_wd)
    auto_colmap = bool(globals().get("AUTO_RUN_COLMAP", True)) if auto_run_colmap is None else bool(auto_run_colmap)
    matcher = (colmap_matcher if colmap_matcher is not None else globals().get("COLMAP_MATCHER", "auto")) or "auto"

    resolved_name = scene_name or Path(src).name or "custom_scene"
    poses_src = find_poses_file(src)
    sparse_src = find_sparse_dir(src)
    if video_path is None:
        video_path = find_video_file(src)
    img_dir_src, img_files_src = find_image_files(src)

    writable_src = os.access(src, os.W_OK)

    if poses_src is None and sparse_src is None:
        if not img_files_src and video_path is None:
            raise ValueError(
                f"Input '{src}' contains neither images/video nor poses_bounds.npy, sparse/, or transforms_train.json."
            )
        if not auto_colmap:
            raise ValueError(
                f"Input '{src}' must contain poses_bounds.npy or a COLMAP sparse/ folder (or set AUTO_RUN_COLMAP=True)."
            )

        is_unposed_video = bool(video_path is not None and (force_extract_video or not img_files_src))
        needs_stage = (
            (not writable_src)
            or is_unposed_video
            or (img_dir_src is not None and img_dir_src != os.path.join(src, "images"))
        )
        out_dir = os.path.join(work_dir, "prepared_scenes", resolved_name) if needs_stage else src
        os.makedirs(out_dir, exist_ok=True)
        out_images_dir = os.path.join(out_dir, "images")

        if is_unposed_video:
            extract_video_frames(video_path, out_images_dir, target_count=None, fallback_fps=fallback_fps)
        elif needs_stage:
            os.makedirs(out_images_dir, exist_ok=True)
            for fpath in img_files_src:
                rel_p = os.path.relpath(fpath, img_dir_src) if img_dir_src is not None else os.path.basename(fpath)
                dst_p = os.path.join(out_images_dir, rel_p)
                if os.path.abspath(fpath) != os.path.abspath(dst_p):
                    os.makedirs(os.path.dirname(dst_p), exist_ok=True)
                    shutil.copy2(fpath, dst_p)

        gen_poses(
            out_dir,
            match_type=matcher,
            factors=([int(factor)] if factor and factor > 1 else None),
            is_video=is_unposed_video,
        )
        pose_count = int(np.load(os.path.join(out_dir, "poses_bounds.npy")).shape[0])
        detected_case = f"Case 4 ({'raw video' if is_unposed_video else 'raw images'} + auto COLMAP)"
        print(f"Prepared {detected_case} -> {out_dir} (poses={pose_count})")
        return out_dir, detected_case

    if not img_files_src and video_path is None:
        raise ValueError(f"Input '{src}' has poses/sparse data but neither images nor a video file was found.")

    needs_stage = (not writable_src) or (img_dir_src is not None and img_dir_src != os.path.join(src, "images"))
    out_dir = os.path.join(work_dir, "prepared_scenes", resolved_name) if needs_stage else src
    os.makedirs(out_dir, exist_ok=True)

    target_poses_path = os.path.join(out_dir, "poses_bounds.npy")
    if poses_src is not None:
        if os.path.abspath(poses_src) != os.path.abspath(target_poses_path):
            shutil.copy2(poses_src, target_poses_path)
        pose_count = int(np.load(target_poses_path).shape[0])
        case_base = "images + poses_bounds.npy"
        src_meta = os.path.join(src, "colmap_meta.json")
        out_meta = os.path.join(out_dir, "colmap_meta.json")
        if os.path.isfile(src_meta) and os.path.abspath(src_meta) != os.path.abspath(out_meta):
            shutil.copy2(src_meta, out_meta)
        elif sparse_src is not None and not os.path.isfile(out_meta):
            camdata, imdata, _ = _read_colmap_sparse(sparse_src, include_points=False)
            if len(imdata) > 0:
                with open(out_meta, "w", encoding="utf-8") as f:
                    json.dump(_build_colmap_meta_dict(camdata, imdata), f, indent=2)
    else:
        _, imdata, _ = _read_colmap_sparse(sparse_src, include_points=False)
        pose_count = int(len(imdata))
        if pose_count == 0:
            raise ValueError(f"No registered images found in COLMAP sparse directory: {sparse_src}")
        case_base = "images + sparse/"

    out_images_dir = os.path.join(out_dir, "images")
    existing_out_imgs = []
    if os.path.isdir(out_images_dir):
        for root, _, fnames in os.walk(out_images_dir):
            for fname in sorted(fnames):
                if not fname.startswith(".") and fname.lower().endswith(_VALID_IMG_EXTS):
                    existing_out_imgs.append(os.path.join(root, fname))

    video_extracted = False
    extracted_paths = []
    if video_path is not None and (force_extract_video or (not img_files_src and not existing_out_imgs)):
        detected_case = f"Case 3 (video + {'poses_bounds.npy' if poses_src else 'sparse/'})"
        extracted_paths = extract_video_frames(
            video_path, out_images_dir, target_count=pose_count, fallback_fps=fallback_fps
        )
        video_extracted = True
    else:
        detected_case = f"Case 1 ({case_base})" if poses_src is not None else f"Case 2 ({case_base})"
        if needs_stage and not existing_out_imgs:
            os.makedirs(out_images_dir, exist_ok=True)
            for fpath in img_files_src:
                rel_p = os.path.relpath(fpath, img_dir_src) if img_dir_src is not None else os.path.basename(fpath)
                dst_p = os.path.join(out_images_dir, rel_p)
                os.makedirs(os.path.dirname(dst_p), exist_ok=True)
                shutil.copy2(fpath, dst_p)

    if not os.path.isfile(target_poses_path) and sparse_src is not None:
        convert_sparse_to_poses_bounds(sparse_src, target_poses_path)

    out_meta = os.path.join(out_dir, "colmap_meta.json")
    if video_extracted and sparse_src is not None and os.path.isfile(out_meta):
        with open(out_meta, "r", encoding="utf-8") as f:
            meta = json.load(f)
        reg_names = meta.get("registered_names", [])
        names_match = False
        if reg_names:
            try:
                _resolve_registered_image_paths(out_images_dir, reg_names, allow_ext_swap=False)
                names_match = True
            except FileNotFoundError:
                names_match = False
        if not names_match:
            extracted_rel = sorted(
                (os.path.relpath(p, out_images_dir).replace("\\", "/") for p in extracted_paths),
                key=lambda n: (len(os.path.splitext(n)[0]), n),
            )
            if len(extracted_rel) < len(reg_names):
                raise ValueError(
                    f"Extracted {len(extracted_rel)} video frames, fewer than {len(reg_names)} registered COLMAP poses."
                )
            if reg_names:
                meta["registered_names"] = extracted_rel[: len(reg_names)]
                with open(out_meta, "w", encoding="utf-8") as f:
                    json.dump(meta, f, indent=2)

    if factor and factor > 1:
        scaled_dir = os.path.join(out_dir, f"images_{int(factor)}")
        if video_extracted and os.path.isdir(scaled_dir):
            shutil.rmtree(scaled_dir)
        if not os.path.isdir(scaled_dir):
            minify_images_python(out_dir, factor=factor)

    print(f"Prepared {detected_case} -> {out_dir} (poses={pose_count})")
    return out_dir, detected_case


def normalize(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x)
    norm = float(np.linalg.norm(arr))
    return arr / max(norm, 1e-8)


def viewmatrix(z: np.ndarray, up: np.ndarray, pos: np.ndarray) -> np.ndarray:
    vec2 = normalize(z)
    vec0 = normalize(np.cross(up, vec2))
    vec1 = normalize(np.cross(vec2, vec0))
    return np.stack([vec0, vec1, vec2, pos], 1)


def poses_avg(poses: np.ndarray) -> np.ndarray:
    center = poses[:, :3, 3].mean(0)
    vec2 = normalize(poses[:, :3, 2].sum(0))
    up = poses[:, :3, 1].sum(0)
    vm = viewmatrix(vec2, up, center)
    if poses.shape[-1] > 4:
        hwf = poses[0, :3, 4:5]
        return np.concatenate([vm, hwf], 1)
    return vm


def recenter_poses(poses: np.ndarray) -> np.ndarray:
    poses_ = poses + 0
    bottom = np.reshape([0, 0, 0, 1.0], [1, 4])
    c2w = np.concatenate([poses_avg(poses)[:3, :4], bottom], -2)
    poses_44 = np.concatenate([poses[:, :3, :4], np.tile(bottom[None], [poses.shape[0], 1, 1])], -2)
    poses_[:, :3, :4] = (np.linalg.inv(c2w) @ poses_44)[:, :3, :4]
    return poses_


def render_path_spiral(
    c2w: np.ndarray,
    up: np.ndarray,
    rads: np.ndarray,
    focal: float,
    zdelta: float = 0.0,
    zrate: float = 0.5,
    rots: int | None = None,
    N: int | None = None,
) -> list[np.ndarray]:
    if rots is not None and N is None:
        actual_N = int(rots)
        actual_rots = int(round(float(zrate)))
        actual_zrate = float(zdelta)
    else:
        actual_zrate = float(zrate)
        actual_rots = 2 if rots is None else int(rots)
        actual_N = 120 if N is None else int(N)
    render_poses = []
    rads_arr = np.array(list(rads) + [1.0], dtype=np.float64)
    has_hwf = c2w.shape[1] >= 5
    hwf = c2w[:, 4:5] if has_hwf else None
    for theta in np.linspace(0.0, 2.0 * np.pi * actual_rots, actual_N + 1)[:-1]:
        c = np.dot(
            c2w[:3, :4],
            np.array([np.cos(theta), -np.sin(theta), -np.sin(theta * actual_zrate), 1.0]) * rads_arr,
        )
        z = normalize(c - np.dot(c2w[:3, :4], np.array([0.0, 0.0, -focal, 1.0])))
        vm = viewmatrix(z, up, c)
        render_poses.append(np.concatenate([vm, hwf], 1) if has_hwf else vm)
    return render_poses


def render_path_spiral_xz(
    c2w: np.ndarray,
    up: np.ndarray,
    rads: np.ndarray,
    focal: float,
    zdelta: float = 0.0,
    zrate: float = 0.5,
    rots: int | None = None,
    N: int | None = None,
) -> list[np.ndarray]:
    _ = (focal, zrate)
    if rots is not None and N is None:
        actual_N = int(rots)
        actual_rots = int(round(float(zrate)))
        actual_zdelta = float(zdelta)
    else:
        actual_zdelta = float(zdelta)
        actual_rots = 2 if rots is None else int(rots)
        actual_N = 120 if N is None else int(N)
    render_poses = []
    rads_xz = np.array([rads[0], 1.0, rads[2] if len(rads) > 2 else rads[0]], dtype=np.float64)
    has_hwf = c2w.shape[1] >= 5
    hwf = c2w[:, 4:5] if has_hwf else None
    for theta in np.linspace(0.0, 2.0 * np.pi * actual_rots, actual_N, endpoint=False):
        cam_x = rads_xz[0] * np.cos(theta)
        cam_z = rads_xz[2] * np.sin(theta)
        cam_y = actual_zdelta * theta / (2.0 * np.pi)
        camorigin = np.array([cam_x, cam_y, cam_z], dtype=np.float64)
        z = normalize(-camorigin) if np.linalg.norm(camorigin) > 1e-8 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
        vec0_raw = np.cross(up, z)
        if np.linalg.norm(vec0_raw) < 1e-8:
            vec0_raw = np.cross(np.array([1.0, 0.0, 0.0], dtype=np.float64), z)
        vec0 = normalize(vec0_raw)
        vec1 = normalize(np.cross(z, vec0))
        c2w_new = np.stack([vec0, vec1, z, camorigin], axis=1)
        render_poses.append(np.concatenate([c2w_new, hwf], axis=1) if has_hwf else c2w_new)
    return render_poses


def modify_to_x_rotation(poses_or_tensor):
    """Replace each pose's 3x3 rotation block with an evenly spaced Y-axis turntable rotation."""
    num_matrices = int(poses_or_tensor.shape[0])
    if isinstance(poses_or_tensor, torch.Tensor):
        modified = poses_or_tensor.clone()
        dev, dtype = poses_or_tensor.device, poses_or_tensor.dtype
        for i in range(num_matrices):
            theta = torch.tensor(i * (2.0 * torch.pi / max(1, num_matrices)), device=dev, dtype=dtype)
            c, s = torch.cos(theta), torch.sin(theta)
            z0 = torch.zeros_like(c)
            R_y = torch.stack(
                [
                    torch.stack([c, z0, s]),
                    torch.tensor([0.0, 1.0, 0.0], device=dev, dtype=dtype),
                    torch.stack([-s, z0, c]),
                ]
            )
            modified[i, :3, :3] = R_y
        return modified

    modified_np = np.array(poses_or_tensor, copy=True)
    for i in range(num_matrices):
        theta = float(i) * (2.0 * np.pi / max(1, num_matrices))
        c, s = float(np.cos(theta)), float(np.sin(theta))
        modified_np[i, :3, :3] = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=modified_np.dtype)
    return modified_np


def spherify_poses(poses: np.ndarray, bds: np.ndarray, num_render_views: int = 120):
    p34_to_44 = lambda p: np.concatenate(
        [p, np.tile(np.reshape(np.eye(4)[-1, :], [1, 1, 4]), [p.shape[0], 1, 1])], 1
    )
    rays_d, rays_o = poses[:, :3, 2:3], poses[:, :3, 3:4]
    A_i = np.eye(3) - rays_d * np.transpose(rays_d, [0, 2, 1])
    b_i = -A_i @ rays_o
    center = np.squeeze(-np.linalg.pinv((np.transpose(A_i, [0, 2, 1]) @ A_i).mean(0)) @ b_i.mean(0))

    vec0 = normalize((poses[:, :3, 3] - center).mean(0))
    vec1 = normalize(np.cross([0.1, 0.2, 0.3], vec0))
    vec2 = normalize(np.cross(vec0, vec1))
    c2w = np.stack([vec1, vec2, vec0, center], 1)

    poses_reset = np.linalg.inv(p34_to_44(c2w[None])) @ p34_to_44(poses[:, :3, :4])
    rad = float(np.sqrt(np.mean(np.sum(np.square(poses_reset[:, :3, 3]), -1))))
    sc = 1.0 / max(rad, 1e-8)
    poses_reset[:, :3, 3] *= sc
    bds = bds * sc
    rad *= sc

    zh = float(np.mean(poses_reset[:, :3, 3], 0)[2])
    radcircle = float(np.sqrt(max(rad ** 2 - zh ** 2, 1e-8)))
    new_poses = []
    for th in np.linspace(0.0, 2.0 * np.pi, max(4, int(num_render_views)), endpoint=False):
        camorigin = np.array([radcircle * np.cos(th), radcircle * np.sin(th), zh])
        vec2_c = normalize(camorigin)
        vec0_c = normalize(np.cross(vec2_c, np.array([0.0, 0.0, -1.0])))
        vec1_c = normalize(np.cross(vec2_c, vec0_c))
        new_poses.append(np.stack([vec0_c, vec1_c, vec2_c, camorigin], 1))

    new_poses = np.stack(new_poses, 0)
    hwf_col = poses[0, :3, -1:]
    new_poses = np.concatenate([new_poses, np.broadcast_to(hwf_col, new_poses[:, :3, -1:].shape)], -1)
    poses_reset = np.concatenate([poses_reset[:, :3, :4], np.broadcast_to(hwf_col, poses_reset[:, :3, -1:].shape)], -1)
    return poses_reset, new_poses, bds


def build_spherical_orbit_poses(
    reference_poses: np.ndarray,
    num_azimuths: int = 24,
    elevation_offsets_deg=(-20.0, -10.0, 0.0, 10.0, 20.0),
    is_360: bool = True,
    yaw_range_deg: float = 25.0,
) -> tuple[np.ndarray, list[float]]:
    n_az = int(num_azimuths)
    if n_az < 1:
        raise ValueError(f"num_azimuths must be >= 1, got {num_azimuths}.")
    if len(elevation_offsets_deg) < 1:
        raise ValueError("elevation_offsets_deg must contain at least one elevation offset.")

    arr = np.asarray(reference_poses, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[0] < 1 or arr.shape[1] < 3 or arr.shape[2] < 4:
        raise ValueError(f"reference_poses must have shape (N, >=3, >=4) with N >= 1, got {arr.shape}.")
    poses = arr[:, :3, :4]

    origins = poses[:, :3, 3]
    z_axes = np.array([normalize(z) for z in poses[:, :3, 2]], dtype=np.float64)
    y_axes = np.array([normalize(y) for y in poses[:, :3, 1]], dtype=np.float64)

    mean_origin = origins.mean(axis=0)
    z_sum = z_axes.sum(axis=0)
    has_mean_forward = float(np.linalg.norm(z_sum)) > 1e-6
    mean_forward = normalize(-z_sum) if has_mean_forward else None

    A = np.eye(3, dtype=np.float64)[None] - z_axes[:, :, None] * z_axes[:, None, :]
    rhs = -np.einsum("nij,nj->ni", A, origins)
    A_mean = A.mean(axis=0)
    if np.linalg.cond(A_mean) < 1e6:
        center = -np.linalg.lstsq(A_mean, rhs.mean(axis=0), rcond=None)[0]
        if not is_360 and mean_forward is not None:
            depth = float(np.dot(center - mean_origin, mean_forward))
            if depth <= 1e-3:
                spread = float(np.mean(np.linalg.norm(origins - mean_origin[None], axis=-1)))
                center = mean_origin + max(1.0, spread * 2.0) * mean_forward
    elif not is_360 and mean_forward is not None:
        spread = float(np.mean(np.linalg.norm(origins - mean_origin[None], axis=-1)))
        center = mean_origin + max(1.0, spread * 2.0) * mean_forward
    else:
        center = mean_origin - z_axes.mean(axis=0)

    up_sum = y_axes.sum(axis=0)
    world_up = normalize(up_sum) if np.linalg.norm(up_sum) > 1e-6 else np.array([0.0, 0.0, 1.0], dtype=np.float64)

    rel_origins = origins - center[None]
    radius = max(float(np.mean(np.linalg.norm(rel_origins, axis=-1))), 1e-4)

    if is_360:
        ref_vec = rel_origins[0]
    else:
        ref_vec = mean_origin - center
        if float(np.linalg.norm(ref_vec)) < 1e-6 and mean_forward is not None:
            ref_vec = -mean_forward

    horiz0 = ref_vec - np.dot(ref_vec, world_up) * world_up
    if float(np.linalg.norm(horiz0)) < 1e-6 and not is_360 and mean_forward is not None:
        horiz0 = (-mean_forward) - np.dot(-mean_forward, world_up) * world_up
    if float(np.linalg.norm(horiz0)) < 1e-6:
        trial = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(float(np.dot(trial, world_up))) > 0.9:
            trial = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        horiz0 = trial - np.dot(trial, world_up) * world_up
    e1 = normalize(horiz0)
    e2 = normalize(np.cross(world_up, e1))

    sin_base = float(np.clip(np.mean(np.dot(rel_origins, world_up)) / radius, -0.95, 0.95))
    base_elev_deg = float(np.degrees(np.arcsin(sin_base)))

    if is_360:
        thetas = np.linspace(0.0, 2.0 * np.pi, n_az, endpoint=False)
    elif n_az == 1:
        thetas = np.array([0.0], dtype=np.float64)
    else:
        yaw_lim = abs(float(yaw_range_deg))
        thetas = np.deg2rad(np.linspace(-yaw_lim, yaw_lim, n_az, endpoint=True))

    grid_rows, actual_elevs = [], []
    for offset_deg in elevation_offsets_deg:
        clamped_deg = float(np.clip(base_elev_deg + float(offset_deg), -78.0, 78.0))
        actual_elevs.append(clamped_deg)
        phi = np.radians(clamped_deg)
        cos_phi, sin_phi = float(np.cos(phi)), float(np.sin(phi))
        row_poses = []
        for theta in thetas:
            r_vec = radius * (cos_phi * np.cos(theta) * e1 + cos_phi * np.sin(theta) * e2 + sin_phi * world_up)
            cam_pos = center + r_vec
            z_c = normalize(r_vec)
            x_raw = np.cross(world_up, z_c)
            if np.linalg.norm(x_raw) < 1e-6:
                x_raw = e2
            x_c = normalize(x_raw)
            y_c = normalize(np.cross(z_c, x_c))
            row_poses.append(np.stack([x_c, y_c, z_c, cam_pos], axis=1))
        grid_rows.append(np.stack(row_poses, axis=0))

    return np.stack(grid_rows, axis=0).astype(np.float32), actual_elevs


def _load_llff_raw(
    basedir: str,
    factor: int | None = None,
    white_bkgd: bool = False,
    undistort_images: bool = False,
    return_alphas: bool = True,
):
    poses_arr = np.load(os.path.join(basedir, "poses_bounds.npy"))
    poses = poses_arr[:, :-2].reshape([-1, 3, 5]).transpose([1, 2, 0]).astype(np.float64)
    bds = poses_arr[:, -2:].transpose([1, 0]).astype(np.float64)

    if factor is not None and factor > 1:
        sfx = f"_{int(factor)}"
        minify_images_python(basedir, factor=int(factor))
    else:
        sfx = ""
        factor = 1

    imgdir = os.path.join(basedir, "images" + sfx)
    if not os.path.exists(imgdir):
        raise FileNotFoundError(f"Expected image directory does not exist: {imgdir}")

    meta = _load_colmap_meta(basedir)
    if meta is not None:
        reg_names = meta["registered_names"]
        if poses.shape[-1] != len(reg_names):
            raise ValueError(
                f"Mismatch between registered COLMAP poses ({len(reg_names)}) and poses_bounds ({poses.shape[-1]})."
            )
        imgfiles = _resolve_registered_image_paths(imgdir, reg_names, allow_ext_swap=(factor > 1))
    else:
        img_entries = []
        for root, _, fnames in os.walk(imgdir):
            for fname in sorted(fnames):
                if not fname.startswith(".") and fname.lower().endswith(_VALID_IMG_EXTS):
                    abs_p = os.path.join(root, fname)
                    rel_p = os.path.relpath(abs_p, imgdir).replace("\\", "/")
                    img_entries.append((rel_p, abs_p))
        img_entries.sort(key=lambda item: item[0])
        imgfiles = [item[1] for item in img_entries]
        if poses.shape[-1] != len(imgfiles):
            raise ValueError(f"Mismatch between images ({len(imgfiles)}) and poses ({poses.shape[-1]}).")

    img_list = []
    alpha_list = []
    K_list = []
    has_any_alpha = False
    for i, fpath in enumerate(imgfiles):
        if meta is not None:
            calib_w, calib_h = float(meta["calib_sizes"][i][0]), float(meta["calib_sizes"][i][1])
            fx0, fy0, cx0, cy0 = [float(v) for v in meta["intrinsics"][i]]
        else:
            calib_h = float(poses[0, 4, i])
            calib_w = float(poses[1, 4, i])
            fx0 = fy0 = float(poses[2, 4, i])
            cx0, cy0 = 0.5 * calib_w, 0.5 * calib_h

        img_i, alpha_i = load_image_calibration_aware(
            fpath, calib_size=(calib_w, calib_h), white_bkgd=white_bkgd, return_alpha=True
        )
        if alpha_i is not None:
            has_any_alpha = True

        actual_h, actual_w = img_i.shape[:2]
        sx = float(actual_w) / max(calib_w, 1e-8)
        sy = float(actual_h) / max(calib_h, 1e-8)
        K_i = np.array(
            [
                [fx0 * sx, 0.0, cx0 * sx],
                [0.0, fy0 * sy, cy0 * sy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )

        if undistort_images and meta is not None:
            models_meta = meta.get("models", [])
            dists_meta = meta.get("dist_params", [])
            cam_meta_i = {
                "model": models_meta[i] if i < len(models_meta) else "",
                "dist_params": dists_meta[i] if i < len(dists_meta) else [],
                "width": actual_w,
                "height": actual_h,
            }
            if alpha_i is not None:
                rgba_i = np.concatenate([img_i, alpha_i], axis=-1)
                rgba_u, K_i = undistort_image_with_meta(rgba_i, K_i, cam_meta_i)
                img_i = rgba_u[..., :3]
                alpha_i = rgba_u[..., 3:4]
            else:
                img_i, K_i = undistort_image_with_meta(img_i, K_i, cam_meta_i)

        poses[0, 4, i] = float(actual_h)
        poses[1, 4, i] = float(actual_w)
        poses[2, 4, i] = float(K_i[0, 0])
        img_list.append(img_i)
        alpha_list.append(alpha_i)
        K_list.append(K_i)

    imgs = np.stack(img_list, axis=-1).astype(np.float32)
    Ks = np.stack(K_list, axis=0).astype(np.float32)
    if has_any_alpha:
        filled_alphas = [
            a if a is not None else np.ones((img_list[idx].shape[0], img_list[idx].shape[1], 1), dtype=np.float32)
            for idx, a in enumerate(alpha_list)
        ]
        alphas = np.stack(filled_alphas, axis=-1).astype(np.float32)
    else:
        alphas = None

    if return_alphas:
        return poses, bds, imgs, Ks, alphas
    return poses, bds, imgs, Ks


def detect_scene_geometry_mode(poses: np.ndarray, bds: np.ndarray | None = None) -> dict:
    """Classify OpenGL-RUB LLFF camera geometry into '360_orbit', 'wide_arc_world', or 'forward_ndc'."""
    _ = bds
    p = np.asarray(poses, dtype=np.float64)
    if p.ndim != 3 or p.shape[0] == 0:
        return {
            "mode": "forward_ndc",
            "is_360": False,
            "spherify": False,
            "no_ndc": False,
            "lindisp": False,
            "recommended_yaw_range_deg": 25.0,
            "span_deg": 0.0,
            "max_gap_deg": 360.0,
        }

    n_cams = int(p.shape[0])
    ro = p[:, :3, 3]
    raw_fwds = -p[:, :3, 2]
    fwds = raw_fwds / np.maximum(np.linalg.norm(raw_fwds, axis=-1, keepdims=True), 1e-8)
    min_pair_cos = float(np.min(fwds @ fwds.T)) if n_cams >= 2 else 1.0

    A_i = np.eye(3, dtype=np.float64)[None] - fwds[:, :, None] * fwds[:, None, :]
    b_i = -A_i @ ro[:, :, None]
    center = np.squeeze(-np.linalg.pinv(A_i.mean(axis=0)) @ b_i.mean(axis=0)).reshape(3)

    ro_mean = ro.mean(axis=0, keepdims=True)
    ro_centered = ro - ro_mean
    if n_cams >= 3 and float(np.linalg.norm(ro_centered)) > 1e-8:
        _, _, vt = np.linalg.svd(ro_centered, full_matrices=False)
        if vt.shape[0] < 2:
            vt = np.eye(3, dtype=np.float64)
    else:
        vt = np.eye(3, dtype=np.float64)

    proj_2d = (ro - center[None, :]) @ vt[:2].T
    if n_cams >= 2 and float(np.linalg.norm(proj_2d)) > 1e-8:
        az = np.sort(np.degrees(np.arctan2(proj_2d[:, 1], proj_2d[:, 0])) % 360.0)
        gaps = np.diff(np.concatenate([az, [az[0] + 360.0]]))
        max_gap_deg = float(np.max(gaps))
    else:
        max_gap_deg = 360.0
    span_deg = float(np.clip(360.0 - max_gap_deg, 0.0, 360.0))

    med_rad = float(np.median(np.linalg.norm(ro_centered, axis=-1)))
    c_off_ratio = float(np.linalg.norm(center - ro_mean[0])) / max(med_rad, 1e-6)

    rp = recenter_poses(p[:, :3, :4].copy())
    oz_min = float(rp[:, 2, 3].min())
    if p.shape[2] >= 5 and float(p[0, 2, 4]) > 1e-6:
        h_img, w_img, f_img = float(p[0, 0, 4]), float(p[0, 1, 4]), float(p[0, 2, 4])
        hx, hy = 0.5 * w_img / f_img, 0.5 * h_img / f_img
    else:
        hx, hy = 0.5, 0.5
    corners = np.array(
        [[-hx, -hy, -1.0], [hx, -hy, -1.0], [-hx, hy, -1.0], [hx, hy, -1.0]],
        dtype=np.float64,
    )
    rd_w = corners[None, :, :] @ rp[:, :3, :3].transpose(0, 2, 1)
    corner_dz_max = float(np.max(rd_w[..., 2]))

    if n_cams >= 4 and max_gap_deg < 75.0 and min_pair_cos < 0.0 and c_off_ratio < 2.0:
        return {
            "mode": "360_orbit",
            "is_360": True,
            "spherify": True,
            "no_ndc": True,
            "lindisp": True,
            "recommended_yaw_range_deg": 180.0,
            "span_deg": span_deg,
            "max_gap_deg": max_gap_deg,
        }
    if oz_min < -0.95 or corner_dz_max >= -0.02 or min_pair_cos < 0.35:
        return {
            "mode": "wide_arc_world",
            "is_360": False,
            "spherify": False,
            "no_ndc": True,
            "lindisp": True,
            "recommended_yaw_range_deg": float(np.clip(0.35 * span_deg, 25.0, 65.0)),
            "span_deg": span_deg,
            "max_gap_deg": max_gap_deg,
        }
    return {
        "mode": "forward_ndc",
        "is_360": False,
        "spherify": False,
        "no_ndc": False,
        "lindisp": False,
        "recommended_yaw_range_deg": 25.0,
        "span_deg": span_deg,
        "max_gap_deg": max_gap_deg,
    }


def load_llff_data(
    basedir: str,
    factor: int = 4,
    recenter: bool = True,
    bd_factor: float | None = 0.75,
    spherify: bool | str = True,
    path_zflat: bool = False,
    white_bkgd: bool = False,
    undistort_images: bool = False,
    num_render_views: int = 120,
    return_intrinsics: bool = False,
    return_xz: bool = False,
    return_alphas: bool = False,
    auto_geometry: bool = False,
    return_geometry: bool = False,
):
    if isinstance(spherify, str) and spherify.strip().lower() == "auto":
        auto_geometry = True
        spherify_flag = False
    else:
        spherify_flag = bool(spherify)

    poses, bds, imgs, Ks, alphas_raw = _load_llff_raw(
        basedir,
        factor=factor,
        white_bkgd=white_bkgd,
        undistort_images=undistort_images,
        return_alphas=True,
    )
    poses = np.concatenate([poses[:, 1:2, :], -poses[:, 0:1, :], poses[:, 2:, :]], 1)
    poses = np.moveaxis(poses, -1, 0).astype(np.float32)
    images = np.moveaxis(imgs, -1, 0).astype(np.float32)
    bds = np.moveaxis(bds, -1, 0).astype(np.float32)
    alphas = np.moveaxis(alphas_raw, -1, 0).astype(np.float32) if alphas_raw is not None else None

    sc = 1.0 if bd_factor is None else 1.0 / (max(float(bds.min()), 1e-6) * float(bd_factor))
    poses[:, :3, 3] *= sc
    bds *= sc

    geom_info = None
    if auto_geometry or return_geometry:
        geom_info = detect_scene_geometry_mode(poses, bds)
        if auto_geometry:
            spherify_flag = bool(geom_info["spherify"])

    if recenter:
        poses = recenter_poses(poses)

    render_poses_xz = None
    n_views = max(4, int(num_render_views))
    if spherify_flag:
        poses, render_poses, bds = spherify_poses(poses, bds, num_render_views=n_views)
    else:
        c2w = poses_avg(poses)
        up = normalize(poses[:, :3, 1].sum(0))
        close_depth, inf_depth = max(float(bds.min()) * 0.9, 1e-4), max(float(bds.max()) * 5.0, 1e-3)
        dt = 0.75
        focal = 1.0 / ((1.0 - dt) / close_depth + dt / inf_depth)
        zdelta = close_depth * 0.2
        rads = np.percentile(np.abs(poses[:, :3, 3]), 90, 0).copy()
        c2w_path = c2w.copy()
        n_rots = 2
        if path_zflat:
            zloc = -close_depth * 0.1
            c2w_path[:3, 3] = c2w_path[:3, 3] + zloc * c2w_path[:3, 2]
            rads[2] = 0.0
            n_rots = 1
            n_views = max(4, n_views // 2)
        render_poses = render_path_spiral(
            c2w_path, up, rads, focal, zdelta=zdelta, zrate=0.5, rots=n_rots, N=n_views
        )
        render_poses_xz = np.array(
            render_path_spiral_xz(c2w_path, up, rads, focal, zdelta=zdelta, zrate=0.5, rots=n_rots, N=n_views),
            dtype=np.float32,
        )

    render_poses = np.array(render_poses, dtype=np.float32)
    dists = np.sum(np.square(poses_avg(poses)[:3, 3] - poses[:, :3, 3]), -1)
    i_test = int(np.argmin(dists))

    out = [images, poses, bds, render_poses]
    if return_xz:
        out.append(render_poses_xz)
    out.append(i_test)
    if return_intrinsics:
        out.append(Ks)
    if return_alphas:
        out.append(alphas)
    if return_geometry:
        out.append(geom_info)
    return tuple(out)


def pose_spherical(theta: float, phi: float, radius: float) -> torch.Tensor:
    phi_rad = float(phi) / 180.0 * np.pi
    th_rad = float(theta) / 180.0 * np.pi
    trans_t = torch.tensor(
        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, float(radius)], [0.0, 0.0, 0.0, 1.0]],
        dtype=torch.float32,
    )
    rot_phi = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, float(np.cos(phi_rad)), -float(np.sin(phi_rad)), 0.0],
            [0.0, float(np.sin(phi_rad)), float(np.cos(phi_rad)), 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
    )
    rot_theta = torch.tensor(
        [
            [float(np.cos(th_rad)), 0.0, -float(np.sin(th_rad)), 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [float(np.sin(th_rad)), 0.0, float(np.cos(th_rad)), 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
    )
    flip_axes = torch.tensor(
        [[-1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        dtype=torch.float32,
    )
    return flip_axes @ (rot_theta @ (rot_phi @ trans_t))


def load_blender_data(
    basedir: str,
    half_res: bool = False,
    testskip: int = 1,
    white_bkgd: bool = False,
    num_render_views: int = 40,
):
    splits = ["train", "val", "test"]
    metas = {}
    for s in splits:
        tf_path = os.path.join(basedir, f"transforms_{s}.json")
        if os.path.isfile(tf_path):
            with open(tf_path, "r", encoding="utf-8") as fp:
                metas[s] = json.load(fp)
    if "train" not in metas:
        raise FileNotFoundError(f"Missing transforms_train.json in Blender dataset directory: {basedir}")
    for s in ("val", "test"):
        if s not in metas:
            metas[s] = metas["train"]

    all_imgs = []
    all_alphas = []
    all_poses = []
    has_any_alpha = False
    counts = [0]
    for s in splits:
        meta = metas[s]
        imgs = []
        alphas_split = []
        poses = []
        skip = 1 if (s == "train" or testskip == 0) else max(1, int(testskip))

        for frame in meta["frames"][::skip]:
            fpath = str(frame["file_path"])
            if not os.path.splitext(fpath)[1]:
                fpath = fpath + ".png"
            fname = fpath if os.path.isfile(fpath) else os.path.join(basedir, fpath)
            rgb_i, alpha_i = load_image_calibration_aware(
                fname, calib_size=None, white_bkgd=white_bkgd, return_alpha=True
            )
            if alpha_i is not None:
                has_any_alpha = True
            imgs.append(rgb_i)
            alphas_split.append(alpha_i)
            poses.append(np.array(frame["transform_matrix"], dtype=np.float32))

        imgs_np = np.stack(imgs, axis=0).astype(np.float32)
        poses_np = np.stack(poses, axis=0).astype(np.float32)
        counts.append(counts[-1] + imgs_np.shape[0])
        all_imgs.append(imgs_np)
        all_alphas.extend(alphas_split)
        all_poses.append(poses_np)

    i_split = [np.arange(counts[i], counts[i + 1]) for i in range(3)]
    images = np.concatenate(all_imgs, axis=0)
    poses = np.concatenate(all_poses, axis=0)

    if has_any_alpha:
        H0, W0 = images.shape[1:3]
        alphas = np.stack(
            [a if a is not None else np.ones((H0, W0, 1), dtype=np.float32) for a in all_alphas],
            axis=0,
        ).astype(np.float32)
    else:
        alphas = None

    H, W = int(images.shape[1]), int(images.shape[2])
    camera_angle_x = float(metas["train"]["camera_angle_x"])
    focal = float(0.5 * W / np.tan(0.5 * camera_angle_x))

    n_render = max(4, int(num_render_views))
    render_poses = np.stack(
        [pose_spherical(float(angle), -30.0, 4.0).cpu().numpy() for angle in np.linspace(-180.0, 180.0, n_render + 1)[:-1]],
        axis=0,
    ).astype(np.float32)

    if half_res:
        H = max(1, H // 2)
        W = max(1, W // 2)
        focal = focal / 2.0
        images = np.stack(
            [cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA) for im in images],
            axis=0,
        ).astype(np.float32)
        if alphas is not None:
            alphas = np.stack(
                [cv2.resize(a[..., 0], (W, H), interpolation=cv2.INTER_AREA)[..., None] for a in alphas],
                axis=0,
            ).astype(np.float32)

    return images, poses, render_poses, [H, W, focal], i_split, alphas


def load_LINEMOD_data(
    basedir: str,
    half_res: bool = False,
    testskip: int = 1,
    white_bkgd: bool = False,
    return_alphas: bool = False,
):
    splits = ["train", "val", "test"]
    metas = {}
    for s in splits:
        with open(os.path.join(basedir, f"transforms_{s}.json"), "r", encoding="utf-8") as fp:
            metas[s] = json.load(fp)

    all_imgs = []
    all_alphas = []
    all_poses = []
    has_any_alpha = False
    counts = [0]
    for s in splits:
        meta = metas[s]
        imgs = []
        alphas_split = []
        poses = []
        skip = 1 if (s == "train" or testskip == 0) else max(1, int(testskip))

        for frame in meta["frames"][::skip]:
            fname = str(frame["file_path"])
            if not os.path.splitext(fname)[1] and not os.path.isfile(fname):
                cand_png = fname + ".png"
                if os.path.isfile(os.path.join(basedir, cand_png)):
                    fname = cand_png
            if not os.path.exists(fname):
                fname = os.path.join(basedir, fname)
            rgb_i, alpha_i = load_image_calibration_aware(
                fname, calib_size=None, white_bkgd=white_bkgd, return_alpha=True
            )
            if alpha_i is not None:
                has_any_alpha = True
            imgs.append(rgb_i)
            alphas_split.append(alpha_i)
            poses.append(np.array(frame["transform_matrix"], dtype=np.float32))

        imgs_np = np.stack(imgs, axis=0).astype(np.float32)
        poses_np = np.stack(poses, axis=0).astype(np.float32)
        counts.append(counts[-1] + imgs_np.shape[0])
        all_imgs.append(imgs_np)
        all_alphas.extend(alphas_split)
        all_poses.append(poses_np)

    i_split = [np.arange(counts[i], counts[i + 1]) for i in range(3)]
    images = np.concatenate(all_imgs, axis=0)
    poses = np.concatenate(all_poses, axis=0)

    if has_any_alpha:
        H0, W0 = images.shape[1:3]
        alphas = np.stack(
            [a if a is not None else np.ones((H0, W0, 1), dtype=np.float32) for a in all_alphas],
            axis=0,
        ).astype(np.float32)
    else:
        alphas = None

    H, W = int(images.shape[1]), int(images.shape[2])
    K = np.array(metas["train"]["frames"][0]["intrinsic_matrix"], dtype=np.float32)[:3, :3]
    focal = float(K[0, 0])

    render_poses = np.stack(
        [pose_spherical(float(angle), -30.0, 4.0).cpu().numpy() for angle in np.linspace(-180.0, 180.0, 40 + 1)[:-1]],
        axis=0,
    ).astype(np.float32)

    if half_res:
        H = max(1, H // 2)
        W = max(1, W // 2)
        focal = focal / 2.0
        K = K.copy()
        K[0, :] *= 0.5
        K[1, :] *= 0.5
        images = np.stack(
            [cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA) for im in images],
            axis=0,
        ).astype(np.float32)
        if alphas is not None:
            alphas = np.stack(
                [cv2.resize(a[..., 0], (W, H), interpolation=cv2.INTER_AREA)[..., None] for a in alphas],
                axis=0,
            ).astype(np.float32)

    near = float(np.floor(min(metas["train"].get("near", 0.5), metas["test"].get("near", 0.5))))
    far = float(np.ceil(max(metas["train"].get("far", 6.0), metas["test"].get("far", 6.0))))
    if return_alphas:
        return images, poses, render_poses, [H, W, focal], K, i_split, near, far, alphas
    return images, poses, render_poses, [H, W, focal], K, i_split, near, far


def load_dv_data(scene: str = "cube", basedir: str = "/data/deepvoxels", testskip: int = 8):
    def _parse_intrinsics(filepath: str, trgt_sidelength: int, invert_y: bool = False):
        with open(filepath, "r", encoding="utf-8") as fh:
            f_val, cx, cy = list(map(float, fh.readline().split()))[:3]
            grid_barycenter = np.array(list(map(float, fh.readline().split())), dtype=np.float32)
            near_plane = float(fh.readline())
            scale = float(fh.readline())
            height, width = map(float, fh.readline().split())
            try:
                world2cam_poses = int(fh.readline())
            except ValueError:
                world2cam_poses = None
        world2cam_poses = bool(False if world2cam_poses is None else world2cam_poses)
        cx = cx / width * trgt_sidelength
        cy = cy / height * trgt_sidelength
        f_scaled = trgt_sidelength / height * f_val
        fx = f_scaled
        fy = -f_scaled if invert_y else f_scaled
        full_intrinsic = np.array(
            [[fx, 0.0, cx, 0.0], [0.0, fy, cy, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
        return full_intrinsic, grid_barycenter, scale, near_plane, world2cam_poses

    def _load_pose(filename: str) -> np.ndarray:
        with open(filename, "r", encoding="utf-8") as fh:
            nums = fh.read().split()
        return np.array([float(x) for x in nums], dtype=np.float32).reshape([4, 4])

    def _dir2poses(posedir: str) -> np.ndarray:
        poses_arr = np.stack(
            [_load_pose(os.path.join(posedir, f)) for f in sorted(os.listdir(posedir)) if f.endswith("txt")],
            axis=0,
        )
        transf = np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1.0]], dtype=np.float32)
        return (poses_arr @ transf)[:, :3, :4].astype(np.float32)

    H, W = 512, 512
    skip = max(1, int(testskip))
    deepvoxels_base = os.path.join(basedir, "train", scene)
    full_intrinsic, _, _, _, _ = _parse_intrinsics(os.path.join(deepvoxels_base, "intrinsics.txt"), H)
    focal = float(full_intrinsic[0, 0])

    poses = _dir2poses(os.path.join(deepvoxels_base, "pose"))
    testposes = _dir2poses(os.path.join(basedir, "test", scene, "pose"))[::skip]
    valposes = _dir2poses(os.path.join(basedir, "validation", scene, "pose"))[::skip]

    train_rgb_dir = os.path.join(deepvoxels_base, "rgb")
    train_files = [f for f in sorted(os.listdir(train_rgb_dir)) if f.endswith("png")]
    imgs = np.stack([load_image_calibration_aware(os.path.join(train_rgb_dir, f)) for f in train_files], 0)

    test_rgb_dir = os.path.join(basedir, "test", scene, "rgb")
    test_files = [f for f in sorted(os.listdir(test_rgb_dir)) if f.endswith("png")][::skip]
    testimgs = np.stack([load_image_calibration_aware(os.path.join(test_rgb_dir, f)) for f in test_files], 0)

    val_rgb_dir = os.path.join(basedir, "validation", scene, "rgb")
    val_files = [f for f in sorted(os.listdir(val_rgb_dir)) if f.endswith("png")][::skip]
    valimgs = np.stack([load_image_calibration_aware(os.path.join(val_rgb_dir, f)) for f in val_files], 0)

    all_imgs = [imgs, valimgs, testimgs]
    counts = np.cumsum([0] + [x.shape[0] for x in all_imgs])
    i_split = [np.arange(counts[i], counts[i + 1]) for i in range(3)]

    merged_imgs = np.concatenate(all_imgs, axis=0).astype(np.float32)
    merged_poses = np.concatenate([poses, valposes, testposes], axis=0).astype(np.float32)
    return merged_imgs, merged_poses, testposes, [H, W, focal], i_split


def download_example_data(data_dir: str = "./data", url: str | None = None) -> str:
    """Download and extract upstream example `lego` and `fern` datasets (or custom zip URL)."""
    import urllib.request as _urlreq
    import zipfile as _zipfile

    os.makedirs(data_dir, exist_ok=True)
    target_url = url or "http://cseweb.ucsd.edu/~viscomp/projects/LF/papers/ECCV20/nerf/nerf_example_data.zip"
    fname = os.path.basename(target_url.split("?", 1)[0]) or "nerf_example_data.zip"
    if not fname.lower().endswith(".zip"):
        fname = "nerf_example_data.zip"
    zip_path = os.path.join(data_dir, fname)
    if not os.path.exists(zip_path):
        if shutil.which("wget") is not None:
            subprocess.check_call(["wget", "-O", zip_path, target_url])
        else:
            _urlreq.urlretrieve(target_url, zip_path)
    with _zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(data_dir)
    return data_dir


def _look_at_c2w(cam_pos: np.ndarray) -> np.ndarray:
    forward = normalize(-cam_pos)
    right = np.cross(forward, np.array([0.0, 0.0, 1.0], dtype=np.float32))
    if np.linalg.norm(right) < 1e-6:
        right = np.cross(forward, np.array([0.0, 1.0, 0.0], dtype=np.float32))
    right = normalize(right)
    up = np.cross(right, forward)
    c2w = np.eye(4, dtype=np.float32)
    c2w[:3, :4] = np.stack([right, up, -forward, cam_pos], axis=1)
    return c2w


def generate_synthetic_scene(
    num_views: int = 32,
    H: int = 64,
    W: int = 64,
    focal: float = 64.0,
    radius: float = 3.2,
    white_bkgd: bool = True,
    return_alphas: bool = False,
):
    rng = np.random.RandomState(0)
    spheres = [
        (np.array([-0.45, 0.0, 0.15], dtype=np.float32), 0.55, np.array([0.92, 0.25, 0.22], dtype=np.float32)),
        (np.array([0.50, 0.10, -0.10], dtype=np.float32), 0.42, np.array([0.18, 0.55, 0.90], dtype=np.float32)),
    ]
    light_dir = normalize(np.array([0.5, 0.4, 0.8], dtype=np.float32))
    ii, jj = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32), indexing="xy")
    dirs_cam = np.stack([(ii - 0.5 * W) / focal, -(jj - 0.5 * H) / focal, -np.ones_like(ii)], -1)
    bg_val = 1.0 if white_bkgd else 0.0

    def _raycast(c2w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rd = dirs_cam @ c2w[:3, :3].T
        rd = rd / np.linalg.norm(rd, axis=-1, keepdims=True)
        ro = np.broadcast_to(c2w[:3, 3], rd.shape)
        img = np.full((H, W, 3), bg_val, dtype=np.float32)
        best_t = np.full((H, W), np.inf, dtype=np.float32)
        for center, r_sph, color in spheres:
            oc = ro - center
            b = np.sum(oc * rd, axis=-1)
            disc = b * b - (np.sum(oc * oc, axis=-1) - r_sph * r_sph)
            t = np.where(disc > 0.0, -b - np.sqrt(np.maximum(disc, 0.0)), np.inf)
            closer = (t > 0.0) & (t < best_t)
            if np.any(closer):
                best_t = np.where(closer, t, best_t)
                t_safe = np.where(closer, t, 0.0)
                normals = (ro + t_safe[..., None] * rd - center) / r_sph
                diff = np.clip(np.sum(normals * light_dir, axis=-1), 0.0, 1.0)
                img = np.where(closer[..., None], np.clip(color * (0.30 + 0.70 * diff[..., None]), 0.0, 1.0), img)
        alpha = (best_t < np.inf).astype(np.float32)[..., None]
        return img, alpha

    thetas = np.linspace(0.0, 2.0 * np.pi, num_views, endpoint=False)
    phis = rng.uniform(0.25, 1.15, size=num_views)
    poses = np.stack(
        [
            _look_at_c2w(radius * np.array([np.sin(p) * np.cos(t), np.sin(p) * np.sin(t), np.cos(p)], dtype=np.float32))
            for t, p in zip(thetas, phis)
        ],
        axis=0,
    )
    rendered = [_raycast(p) for p in poses]
    imgs = np.stack([r[0] for r in rendered], axis=0).astype(np.float32)
    alphas = np.stack([r[1] for r in rendered], axis=0).astype(np.float32)
    render_poses = np.stack(
        [
            _look_at_c2w(
                radius * np.array([np.sin(0.95) * np.cos(t), np.sin(0.95) * np.sin(t), np.cos(0.95)], dtype=np.float32)
            )
            for t in np.linspace(0.0, 2.0 * np.pi, 40, endpoint=False)
        ],
        axis=0,
    )
    idx = np.arange(num_views)
    if return_alphas:
        return imgs, poses, render_poses, [H, W, focal], [idx[8:], idx[4:8], idx[:4]], 1.5, 5.0, alphas
    return imgs, poses, render_poses, [H, W, focal], [idx[8:], idx[4:8], idx[:4]], 1.5, 5.0


def load_dataset(
    cfg: NeRFConfig,
    orbit_elevations_deg=None,
    orbit_azimuths: int | None = None,
    orbit_yaw_range_deg: float = 25.0,
    runtime_info: dict | None = None,
) -> dict:
    ds_type = str(getattr(cfg, "dataset_type", "llff"))
    white_bkgd = bool(getattr(cfg, "white_bkgd", False))
    half_res = bool(getattr(cfg, "half_res", False))
    testskip = int(getattr(cfg, "testskip", 8))
    dv_shape = str(getattr(cfg, "shape", "greek"))
    undistort_images = bool(getattr(cfg, "undistort_images", False))
    path_zflat = bool(getattr(cfg, "path_zflat", False))
    use_xz_spiral = bool(getattr(cfg, "use_xz_spiral", False))
    video_num_frames = int(getattr(cfg, "video_num_frames", 120) or 120)
    scene_contraction = bool(getattr(cfg, "scene_contraction", False))
    raw_sph = getattr(cfg, "spherify", False)
    auto_geom = bool(getattr(cfg, "auto_scene_geometry", False)) or (
        isinstance(raw_sph, str) and raw_sph.strip().lower() == "auto"
    )
    no_ndc = bool(getattr(cfg, "no_ndc", True)) or scene_contraction

    render_poses_xz = None
    scene_geometry_mode = "360_orbit"
    if ds_type == "synthetic_demo":
        images, poses, render_poses, hwf, i_split, near, far, alphas = generate_synthetic_scene(
            white_bkgd=white_bkgd, return_alphas=True
        )
        i_train, i_val, i_test = i_split
        H, W, focal = int(hwf[0]), int(hwf[1]), float(hwf[2])
        K = np.array([[focal, 0.0, 0.5 * W], [0.0, focal, 0.5 * H], [0.0, 0.0, 1.0]], dtype=np.float32)
        Ks = np.broadcast_to(K[None], (images.shape[0], 3, 3)).astype(np.float32).copy()
        is_360_scene = True
    elif ds_type == "llff":
        images, poses, bds, render_poses, render_poses_xz, i_test_single, Ks, alphas, geom_info = load_llff_data(
            cfg.datadir,
            factor=cfg.factor,
            recenter=True,
            bd_factor=0.75,
            spherify=cfg.spherify,
            path_zflat=path_zflat,
            white_bkgd=white_bkgd,
            undistort_images=undistort_images,
            num_render_views=video_num_frames,
            return_intrinsics=True,
            return_xz=True,
            return_alphas=True,
            auto_geometry=auto_geom,
            return_geometry=True,
        )
        scene_geometry_mode = str(geom_info["mode"])
        if auto_geom:
            cfg.spherify = bool(geom_info["spherify"])
            cfg.no_ndc = bool(geom_info["no_ndc"] or scene_contraction)
            cfg.lindisp = bool(geom_info["lindisp"])
            no_ndc = bool(cfg.no_ndc) or scene_contraction
            is_360_scene = bool(geom_info["is_360"])
            if geom_info["mode"] == "wide_arc_world":
                orbit_yaw_range_deg = max(
                    float(orbit_yaw_range_deg), float(geom_info["recommended_yaw_range_deg"])
                )
            print(
                f"[AUTO-GEOMETRY] mode={geom_info['mode']} span={geom_info['span_deg']:.1f}deg "
                f"spherify={cfg.spherify} no_ndc={cfg.no_ndc} lindisp={cfg.lindisp}"
            )
        else:
            is_360_scene = bool(cfg.spherify)
        if use_xz_spiral and render_poses_xz is not None:
            render_poses = render_poses_xz
        hwf = poses[0, :3, -1]
        H, W, focal = int(hwf[0]), int(hwf[1]), float(hwf[2])
        K = Ks.mean(axis=0).astype(np.float32)
        poses = poses[:, :3, :4]
        i_test = np.arange(images.shape[0])[:: cfg.llffhold] if cfg.llffhold > 0 else np.array([i_test_single])
        i_val = i_test
        i_train = np.array([i for i in range(int(images.shape[0])) if i not in set(i_test.tolist())])
        near = float(np.min(bds) * 0.9) if no_ndc else 0.0
        far = float(np.max(bds) * 1.0) if no_ndc else 1.0
    elif ds_type == "blender":
        images, poses, render_poses, hwf, i_split, alphas = load_blender_data(
            cfg.datadir,
            half_res=half_res,
            testskip=testskip,
            white_bkgd=white_bkgd,
            num_render_views=video_num_frames,
        )
        i_train, i_val, i_test = i_split
        H, W, focal = int(hwf[0]), int(hwf[1]), float(hwf[2])
        K = np.array([[focal, 0.0, 0.5 * W], [0.0, focal, 0.5 * H], [0.0, 0.0, 1.0]], dtype=np.float32)
        Ks = np.broadcast_to(K[None], (images.shape[0], 3, 3)).astype(np.float32).copy()
        near, far = 2.0, 6.0
        is_360_scene = True
    elif ds_type.lower() == "linemod":
        images, poses, render_poses, hwf, K_raw, i_split, near, far, alphas = load_LINEMOD_data(
            cfg.datadir,
            half_res=half_res,
            testskip=testskip,
            white_bkgd=white_bkgd,
            return_alphas=True,
        )
        i_train, i_val, i_test = i_split
        H, W, focal = int(hwf[0]), int(hwf[1]), float(hwf[2])
        K = np.asarray(K_raw, dtype=np.float32)[:3, :3]
        Ks = np.broadcast_to(K[None], (images.shape[0], 3, 3)).astype(np.float32).copy()
        is_360_scene = True
    elif ds_type == "deepvoxels":
        images, poses, render_poses, hwf, i_split = load_dv_data(
            scene=dv_shape,
            basedir=cfg.datadir,
            testskip=testskip,
        )
        i_train, i_val, i_test = i_split
        H, W, focal = int(hwf[0]), int(hwf[1]), float(hwf[2])
        K = np.array([[focal, 0.0, 0.5 * W], [0.0, focal, 0.5 * H], [0.0, 0.0, 1.0]], dtype=np.float32)
        Ks = np.broadcast_to(K[None], (images.shape[0], 3, 3)).astype(np.float32).copy()
        hemi_R = float(np.mean(np.linalg.norm(poses[:, :3, -1], axis=-1)))
        near, far = max(0.05, hemi_R - 1.0), hemi_R + 1.0
        alphas = None
        is_360_scene = True
    else:
        raise ValueError(f"Unsupported dataset_type: {ds_type}")

    _rt_info = runtime_info if isinstance(runtime_info, dict) else (globals().get("runtime_info") or {})
    elev_offsets = (
        tuple(float(x) for x in orbit_elevations_deg)
        if orbit_elevations_deg is not None
        else tuple(float(x) for x in _rt_info.get("default_orbit_elevations", (-20.0, -10.0, 0.0, 10.0, 20.0)))
    )
    n_az = int(orbit_azimuths) if orbit_azimuths is not None else int(_rt_info.get("default_orbit_azimuths", 24))
    render_poses_34 = np.asarray(render_poses)[:, :3, :4].astype(np.float32)
    render_poses_xz_34 = (
        np.asarray(render_poses_xz)[:, :3, :4].astype(np.float32) if render_poses_xz is not None else None
    )
    orbit_grid_poses, orbit_elevations = build_spherical_orbit_poses(
        render_poses_34,
        num_azimuths=n_az,
        elevation_offsets_deg=elev_offsets,
        is_360=is_360_scene,
        yaw_range_deg=orbit_yaw_range_deg,
    )
    orbit_elev_range_deg = (
        float(max(abs(float(x)) for x in elev_offsets))
        if len(elev_offsets) > 1
        else (abs(float(elev_offsets[0])) if len(elev_offsets) == 1 else 0.0)
    )
    images_out = images.astype(np.float32)
    alphas_out = alphas.astype(np.float32) if alphas is not None else None
    if bool(getattr(cfg, "premultiply_alpha", False)) and alphas_out is not None and not white_bkgd:
        a = alphas_out if alphas_out.ndim == 4 else alphas_out[..., None]
        images_out = (images_out * a).astype(np.float32, copy=False)

    return {
        "images": images_out,
        "alphas": alphas_out,
        "poses": np.asarray(poses)[:, :3, :4].astype(np.float32),
        "render_poses": render_poses_34,
        "render_poses_xz": render_poses_xz_34,
        "orbit_grid_poses": orbit_grid_poses,
        "orbit_elevations_deg": orbit_elevations,
        "is_360_scene": is_360_scene,
        "scene_geometry_mode": scene_geometry_mode,
        "orbit_elev_range_deg": orbit_elev_range_deg,
        "orbit_yaw_range_deg": float(orbit_yaw_range_deg),
        "hwf": [H, W, focal],
        "K": K.astype(np.float32),
        "Ks": Ks.astype(np.float32),
        "i_train": np.asarray(i_train),
        "i_val": np.asarray(i_val),
        "i_test": np.asarray(i_test),
        "near": float(near),
        "far": float(far),
    }
