"""Image/video loading, EXIF/distortion handling, and image downsampling."""

from __future__ import annotations

import os
import shutil

import cv2
import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageOps
from tqdm.auto import tqdm

from .colmap import _load_colmap_meta
from .discovery import _VALID_IMG_EXTS, find_poses_file


def _should_exif_transpose(
    raw_w: int,
    raw_h: int,
    ori_tag: int,
    calib_size: tuple[float | int, float | int] | None,
) -> bool:
    if ori_tag not in (5, 6, 7, 8) or calib_size is None:
        return False
    cw, ch = float(calib_size[0]), float(calib_size[1])
    if cw <= 0.0 or ch <= 0.0:
        return False
    cw_i, ch_i = int(round(cw)), int(round(ch))
    trans_w, trans_h = raw_h, raw_w
    if (raw_w, raw_h) == (cw_i, ch_i):
        return False
    if (trans_w, trans_h) == (cw_i, ch_i):
        return True
    target_ratio = cw / ch
    raw_ratio = float(raw_w) / max(float(raw_h), 1e-8)
    trans_ratio = float(trans_w) / max(float(trans_h), 1e-8)
    raw_err = abs(raw_ratio - target_ratio) / max(target_ratio, 1e-8)
    trans_err = abs(trans_ratio - target_ratio) / max(target_ratio, 1e-8)
    return trans_err < raw_err


def undistort_image_with_meta(
    img: np.ndarray,
    K_i: np.ndarray,
    cam_meta: dict | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Undistort `SIMPLE_RADIAL`/`RADIAL`/`OPENCV` images and return `(undistorted_img, adjusted_K)`."""
    K_out = np.asarray(K_i, dtype=np.float32).copy()
    if cam_meta is None or not isinstance(cam_meta, dict):
        return img, K_out

    model = str(cam_meta.get("model", "")).upper().strip()
    if model in ("", "PINHOLE", "SIMPLE_PINHOLE"):
        return img, K_out

    if cam_meta.get("dist_params") is not None:
        raw_dist = [float(x) for x in cam_meta["dist_params"]]
    elif cam_meta.get("dist_coeffs") is not None:
        raw_dist = [float(x) for x in cam_meta["dist_coeffs"]]
    elif cam_meta.get("params") is not None:
        p = [float(x) for x in cam_meta["params"]]
        if model in ("SIMPLE_RADIAL", "RADIAL", "SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE"):
            raw_dist = p[3:]
        elif len(p) >= 4:
            raw_dist = p[4:]
        else:
            raw_dist = []
    else:
        raw_dist = []

    if not raw_dist or all(abs(v) < 1e-12 for v in raw_dist):
        return img, K_out

    H_img, W_img = int(img.shape[0]), int(img.shape[1])
    K_f64 = np.asarray(K_i, dtype=np.float64)
    was_1ch_3d = img.ndim == 3 and img.shape[2] == 1
    src_arr = img[..., 0] if was_1ch_3d else img

    if model == "SIMPLE_RADIAL":
        dist_coeffs = np.array([raw_dist[0], 0.0, 0.0, 0.0], dtype=np.float64)
    elif model == "RADIAL":
        k2 = raw_dist[1] if len(raw_dist) > 1 else 0.0
        dist_coeffs = np.array([raw_dist[0], k2, 0.0, 0.0], dtype=np.float64)
    elif model == "OPENCV":
        dist_coeffs = np.array((raw_dist + [0.0, 0.0, 0.0, 0.0])[:4], dtype=np.float64)
    elif model == "FULL_OPENCV":
        dist_coeffs = np.array((raw_dist + [0.0] * 8)[:8], dtype=np.float64)
    elif model in ("OPENCV_FISHEYE", "SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE"):
        try:
            fish_d = np.array((raw_dist + [0.0] * 4)[:4], dtype=np.float64).reshape(4, 1)
            new_K_f64 = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
                K_f64, fish_d, (W_img, H_img), np.eye(3, dtype=np.float64), balance=0.0
            )
            if not np.all(np.isfinite(new_K_f64)) or new_K_f64[0, 0] <= 1e-3 or new_K_f64[1, 1] <= 1e-3:
                new_K_f64 = K_f64.copy()
            try:
                f_map1, f_map2 = cv2.fisheye.initUndistortRectifyMap(
                    K_f64, fish_d, np.eye(3, dtype=np.float64), new_K_f64, (W_img, H_img), cv2.CV_32FC1
                )
                undist = cv2.remap(
                    src_arr, f_map1, f_map2, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT
                )
            except Exception:
                undist = cv2.fisheye.undistortImage(src_arr, K_f64, fish_d, Knew=new_K_f64)
            if was_1ch_3d and undist.ndim == 2:
                undist = undist[..., None]
            if np.issubdtype(img.dtype, np.floating):
                undist = np.clip(undist, 0.0, 1.0).astype(img.dtype, copy=False)
            return undist, new_K_f64.astype(np.float32)
        except Exception:
            return img, K_out
    else:
        return img, K_out

    new_K_f64, _ = cv2.getOptimalNewCameraMatrix(
        K_f64, dist_coeffs, (W_img, H_img), alpha=0.0, newImgSize=(W_img, H_img)
    )
    if not np.all(np.isfinite(new_K_f64)) or new_K_f64[0, 0] <= 1e-3 or new_K_f64[1, 1] <= 1e-3:
        new_K_f64 = K_f64.copy()
    map1, map2 = cv2.initUndistortRectifyMap(
        K_f64, dist_coeffs, None, new_K_f64, (W_img, H_img), cv2.CV_32FC1
    )
    undist = cv2.remap(
        src_arr, map1, map2, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT
    )
    if was_1ch_3d and undist.ndim == 2:
        undist = undist[..., None]
    if np.issubdtype(img.dtype, np.floating):
        undist = np.clip(undist, 0.0, 1.0).astype(img.dtype, copy=False)
    return undist, new_K_f64.astype(np.float32)


def load_image_calibration_aware(
    path: str,
    calib_size: tuple[float | int, float | int] | None = None,
    white_bkgd: bool = False,
    return_alpha: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray | None]:
    with Image.open(path) as im:
        raw_w, raw_h = im.size
        ori_tag = int(im.getexif().get(274, 1)) if hasattr(im, "getexif") else 1
        if _should_exif_transpose(raw_w, raw_h, ori_tag, calib_size):
            im = ImageOps.exif_transpose(im)
        has_alpha = im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info)
        if has_alpha:
            rgba = np.asarray(im.convert("RGBA"), dtype=np.float32) / 255.0
            rgb = rgba[..., :3]
            alpha = rgba[..., 3:4].copy()
            if white_bkgd:
                rgb = (rgb * alpha + (1.0 - alpha)).astype(np.float32)
            else:
                rgb = rgb.copy()
        else:
            rgb = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
            alpha = None
    if return_alpha:
        return rgb, alpha
    return rgb


def count_video_frames(video_path: str, return_fps: bool = False) -> int | tuple[int, float]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video file: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    total = 0
    while cap.grab():
        total += 1
    cap.release()
    if return_fps:
        return total, fps
    return total


def extract_video_frames(
    video_path: str,
    output_images_dir: str,
    target_count: int | None = None,
    fallback_fps: float = 3.0,
) -> list[str]:
    total_frames, video_fps = count_video_frames(video_path, return_fps=True)
    if total_frames == 0:
        raise ValueError(f"Video contains zero readable frames: {video_path}")

    if target_count is not None:
        if total_frames < target_count:
            raise ValueError(f"Video has {total_frames} frames, fewer than required {target_count} camera poses.")
        chosen_indices = set(np.linspace(0, total_frames - 1, int(target_count), dtype=int).tolist())
    else:
        step = max(1, int(round((video_fps if video_fps > 0 else 30.0) / max(fallback_fps, 0.1))))
        chosen_indices = set(range(0, total_frames, step))

    shutil.rmtree(output_images_dir, ignore_errors=True)
    os.makedirs(output_images_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    auto_prop = getattr(cv2, "CAP_PROP_ORIENTATION_AUTO", None)
    if auto_prop is not None and hasattr(cap, "set"):
        try:
            cap.set(auto_prop, 0.0)
        except Exception:
            pass
    meta_prop = getattr(cv2, "CAP_PROP_ORIENTATION_META", None)
    ori_deg = int(round(float(cap.get(meta_prop) or 0.0))) % 360 if meta_prop is not None else 0

    saved_paths = []
    frame_idx = 0
    saved_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx in chosen_indices:
            if ori_deg == 90:
                frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
            elif ori_deg == 180:
                frame = cv2.rotate(frame, cv2.ROTATE_180)
            elif ori_deg == 270:
                frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
            out_path = os.path.join(output_images_dir, f"frame_{saved_idx:04d}.jpg")
            cv2.imwrite(out_path, frame)
            saved_paths.append(out_path)
            saved_idx += 1
        frame_idx += 1
    cap.release()
    print(f"Captured {len(saved_paths)} frames from {os.path.basename(video_path)} -> {output_images_dir}")
    return saved_paths


def create_video_from_images(
    image_folder: str,
    output_video_path: str,
    fps: float = 30.0,
    frame_size: tuple[int, int] | None = None,
) -> str | None:
    """Assemble a naturally sorted image folder into an MP4 video."""
    import re as _re

    if not os.path.isdir(image_folder):
        raise FileNotFoundError(f"Image directory does not exist: {image_folder}")

    entries = [
        fname
        for fname in os.listdir(image_folder)
        if not fname.startswith(".") and fname.lower().endswith(_VALID_IMG_EXTS)
    ]
    entries.sort(key=lambda s: [int(tok) if tok.isdigit() else tok.lower() for tok in _re.split(r"(\d+)", s)])
    if not entries:
        return None

    first_path = os.path.join(image_folder, entries[0])
    first_bgr = cv2.imread(first_path, cv2.IMREAD_COLOR)
    if first_bgr is None:
        raise ValueError(f"Could not read first image: {first_path}")

    target_wh = (int(first_bgr.shape[1]), int(first_bgr.shape[0])) if frame_size is None else (int(frame_size[0]), int(frame_size[1]))
    parent_dir = os.path.dirname(os.path.abspath(output_video_path))
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_video_path, fourcc, float(fps), target_wh)
    if writer.isOpened():
        for fname in entries:
            frame = cv2.imread(os.path.join(image_folder, fname), cv2.IMREAD_COLOR)
            if frame is None:
                continue
            if (frame.shape[1], frame.shape[0]) != target_wh:
                frame = cv2.resize(frame, target_wh, interpolation=cv2.INTER_AREA)
            writer.write(frame)
        writer.release()
    else:
        writer.release()
        rgb_frames = []
        for fname in entries:
            frame = cv2.imread(os.path.join(image_folder, fname), cv2.IMREAD_COLOR)
            if frame is None:
                continue
            if (frame.shape[1], frame.shape[0]) != target_wh:
                frame = cv2.resize(frame, target_wh, interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pad_h, pad_w = rgb.shape[0] % 2, rgb.shape[1] % 2
            if pad_h or pad_w:
                rgb = np.pad(rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
            rgb_frames.append(rgb)
        imageio.mimwrite(output_video_path, rgb_frames, fps=float(fps), macro_block_size=1)

    return output_video_path


def minify_images_python(basedir: str, factor: int) -> None:
    if factor is None or factor <= 1:
        return
    dst_dir = os.path.join(basedir, f"images_{int(factor)}")
    if os.path.exists(dst_dir):
        for _, _, files in os.walk(dst_dir):
            if any(not f.startswith(".") and f.lower().endswith(_VALID_IMG_EXTS) for f in files):
                return

    src_dir = os.path.join(basedir, "images")
    src_entries = []
    if os.path.isdir(src_dir):
        for root, _, files in os.walk(src_dir):
            for fname in sorted(files):
                if not fname.startswith(".") and fname.lower().endswith(_VALID_IMG_EXTS):
                    abs_p = os.path.join(root, fname)
                    rel_p = os.path.relpath(abs_p, src_dir).replace("\\", "/")
                    src_entries.append((rel_p, abs_p))
    src_entries.sort(key=lambda item: item[0])
    if not src_entries:
        raise FileNotFoundError(f"No source images found in {src_dir}")

    calib_rel_map = {}
    calib_base_map = {}
    meta = _load_colmap_meta(basedir)
    if meta is not None:
        for reg_name, csize in zip(meta.get("registered_names", []), meta.get("calib_sizes", [])):
            norm_n = reg_name.replace("\\", "/").lstrip("./")
            calib_rel_map[norm_n] = (int(csize[0]), int(csize[1]))
            calib_base_map[os.path.basename(norm_n)] = (int(csize[0]), int(csize[1]))
    else:
        poses_p = find_poses_file(basedir)
        if poses_p is not None:
            try:
                poses_arr = np.load(poses_p)
                if poses_arr.ndim == 2 and poses_arr.shape[1] == 17:
                    poses_hw = poses_arr[:, :-2].reshape(-1, 3, 5)
                    if len(poses_hw) == len(src_entries):
                        for (rel_p, _), p_hw in zip(src_entries, poses_hw):
                            h_val = float(p_hw[0, 4])
                            w_val = float(p_hw[1, 4])
                            if np.isfinite(h_val) and np.isfinite(w_val):
                                cw = int(round(w_val))
                                ch = int(round(h_val))
                                if cw > 0 and ch > 0:
                                    calib_rel_map[rel_p] = (cw, ch)
            except Exception:
                pass

    resample = Image.Resampling.LANCZOS if hasattr(Image, "Resampling") else Image.LANCZOS
    os.makedirs(dst_dir, exist_ok=True)
    for rel_p, src_path in tqdm(src_entries, desc=f"Minifying x{factor}", leave=False):
        calib_size = calib_rel_map.get(rel_p) or calib_base_map.get(os.path.basename(rel_p))
        with Image.open(src_path) as im:
            raw_w, raw_h = im.size
            ori_tag = int(im.getexif().get(274, 1)) if hasattr(im, "getexif") else 1
            if _should_exif_transpose(raw_w, raw_h, ori_tag, calib_size):
                im = ImageOps.exif_transpose(im)
            if im.mode == "P" and "transparency" in im.info:
                im = im.convert("RGBA")
            w, h = im.size
            new_w = max(1, int(round(w / float(factor))))
            new_h = max(1, int(round(h / float(factor))))
            out_rel = os.path.splitext(rel_p)[0] + ".png"
            out_path = os.path.join(dst_dir, out_rel)
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            im.resize((new_w, new_h), resample).save(out_path)
