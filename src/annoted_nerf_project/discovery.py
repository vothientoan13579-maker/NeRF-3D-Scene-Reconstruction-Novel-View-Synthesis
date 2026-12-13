"""Dataset layout discovery helpers (poses_bounds.npy, COLMAP sparse/, Blender transforms, videos, images)."""

from __future__ import annotations

import os


_VALID_IMG_EXTS = (".jpg", ".jpeg", ".png")


def find_poses_file(folder: str) -> str | None:
    if not os.path.isdir(folder):
        return None
    for candidate in ("poses_bounds.npy", "pose_bound.npy", "pose_bounds.npy"):
        path = os.path.join(folder, candidate)
        if os.path.isfile(path):
            return path
    return None


def find_sparse_dir(folder: str) -> str | None:
    if not os.path.isdir(folder):
        return None
    candidates = ["sparse/0", "sparse"]
    sparse_root = os.path.join(folder, "sparse")
    if os.path.isdir(sparse_root):
        for sub in sorted(os.listdir(sparse_root)):
            rel = f"sparse/{sub}"
            if rel not in candidates and os.path.isdir(os.path.join(folder, rel)):
                candidates.append(rel)

    for rel in candidates:
        cand = os.path.join(folder, rel)
        if not os.path.isdir(cand):
            continue
        has_bin = all(os.path.isfile(os.path.join(cand, name)) for name in ("cameras.bin", "images.bin", "points3D.bin"))
        has_txt = all(os.path.isfile(os.path.join(cand, name)) for name in ("cameras.txt", "images.txt", "points3D.txt"))
        if has_bin or has_txt:
            return cand
        has_bin_min = all(os.path.isfile(os.path.join(cand, name)) for name in ("cameras.bin", "images.bin"))
        has_txt_min = all(os.path.isfile(os.path.join(cand, name)) for name in ("cameras.txt", "images.txt"))
        if has_bin_min or has_txt_min:
            return cand
    return None


def find_blender_transforms(folder: str) -> str | None:
    if os.path.isfile(folder):
        base = os.path.basename(folder)
        if base.startswith("transforms") and base.endswith(".json"):
            return os.path.abspath(folder)
        return None
    if not os.path.isdir(folder):
        return None
    direct = os.path.join(folder, "transforms_train.json")
    if os.path.isfile(direct):
        return direct
    return None


def find_video_file(folder: str) -> str | None:
    video_exts = (".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v")
    if os.path.isfile(folder) and folder.lower().endswith(video_exts):
        return folder
    if not os.path.isdir(folder):
        return None
    for name in sorted(os.listdir(folder)):
        if not name.startswith(".") and name.lower().endswith(video_exts):
            return os.path.join(folder, name)
    return None


def find_image_files(folder: str) -> tuple[str | None, list[str]]:
    if not os.path.isdir(folder):
        return None, []
    sub = os.path.join(folder, "images")
    if os.path.isdir(sub):
        files = []
        for root, _, fnames in os.walk(sub):
            for fname in sorted(fnames):
                if not fname.startswith(".") and fname.lower().endswith(_VALID_IMG_EXTS):
                    files.append(os.path.join(root, fname))
        if files:
            return sub, sorted(files)
    files = [
        os.path.join(folder, f)
        for f in sorted(os.listdir(folder))
        if not f.startswith(".") and f.lower().endswith(_VALID_IMG_EXTS)
    ]
    if files:
        return folder, files
    return None, []
