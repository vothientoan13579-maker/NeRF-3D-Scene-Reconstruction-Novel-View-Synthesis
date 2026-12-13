"""COLMAP sparse model binary/text readers, writers, and poses_bounds.npy conversion."""

from __future__ import annotations

import collections
import json
import os
import struct

import numpy as np

from .discovery import find_sparse_dir


Camera = collections.namedtuple("Camera", ["id", "model", "width", "height", "params"])


BaseImage = collections.namedtuple("Image", ["id", "qvec", "tvec", "camera_id", "name", "xys", "point3D_ids"])


Point3D = collections.namedtuple("Point3D", ["id", "xyz", "rgb", "error", "image_ids", "point2D_idxs"])


_COLMAP_MODELS = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
    7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4),
    9: ("RADIAL_FISHEYE", 5),
    10: ("THIN_PRISM_FISHEYE", 12),
}


_COLMAP_MODEL_BY_NAME = {name: (mid, n_params) for mid, (name, n_params) in _COLMAP_MODELS.items()}


def qvec2rotmat(qvec: np.ndarray) -> np.ndarray:
    q = np.asarray(qvec, dtype=np.float64)
    return np.array(
        [
            [
                1.0 - 2.0 * q[2] ** 2 - 2.0 * q[3] ** 2,
                2.0 * q[1] * q[2] - 2.0 * q[0] * q[3],
                2.0 * q[3] * q[1] + 2.0 * q[0] * q[2],
            ],
            [
                2.0 * q[1] * q[2] + 2.0 * q[0] * q[3],
                1.0 - 2.0 * q[1] ** 2 - 2.0 * q[3] ** 2,
                2.0 * q[2] * q[3] - 2.0 * q[0] * q[1],
            ],
            [
                2.0 * q[3] * q[1] - 2.0 * q[0] * q[2],
                2.0 * q[2] * q[3] + 2.0 * q[0] * q[1],
                1.0 - 2.0 * q[1] ** 2 - 2.0 * q[2] ** 2,
            ],
        ],
        dtype=np.float64,
    )


def rotmat2qvec(R: np.ndarray) -> np.ndarray:
    Rxx, Ryx, Rzx, Rxy, Ryy, Rzy, Rxz, Ryz, Rzz = np.asarray(R, dtype=np.float64).flat
    K_mat = (
        np.array(
            [
                [Rxx - Ryy - Rzz, 0.0, 0.0, 0.0],
                [Ryx + Rxy, Ryy - Rxx - Rzz, 0.0, 0.0],
                [Rzx + Rxz, Rzy + Ryz, Rzz - Rxx - Ryy, 0.0],
                [Ryz - Rzy, Rzx - Rxz, Rxy - Ryx, Rxx + Ryy + Rzz],
            ],
            dtype=np.float64,
        )
        / 3.0
    )
    eigvals, eigvecs = np.linalg.eigh(K_mat)
    qvec = eigvecs[[3, 0, 1, 2], int(np.argmax(eigvals))]
    if qvec[0] < 0.0:
        qvec = -qvec
    return qvec.astype(np.float64)


def _read_bytes(fid, num_bytes: int, fmt: str, endian: str = "<"):
    return struct.unpack(endian + fmt, fid.read(num_bytes))


def _write_bytes(fid, data, fmt: str, endian: str = "<") -> None:
    if isinstance(data, (list, tuple)):
        fid.write(struct.pack(endian + fmt, *data))
    else:
        fid.write(struct.pack(endian + fmt, data))


def read_cameras_binary(path: str) -> dict:
    cameras = {}
    with open(path, "rb") as fid:
        for _ in range(_read_bytes(fid, 8, "Q")[0]):
            cam_id, model_id, width, height = _read_bytes(fid, 24, "iiQQ")
            model_name, num_params = _COLMAP_MODELS[int(model_id)]
            params = np.array(_read_bytes(fid, 8 * num_params, "d" * num_params), dtype=np.float64)
            cameras[int(cam_id)] = Camera(int(cam_id), model_name, int(width), int(height), params)
    return cameras


def read_images_binary(path: str) -> dict:
    images = {}
    with open(path, "rb") as fid:
        for _ in range(_read_bytes(fid, 8, "Q")[0]):
            props = _read_bytes(fid, 64, "idddddddi")
            img_id = int(props[0])
            qvec = np.array(props[1:5], dtype=np.float64)
            tvec = np.array(props[5:8], dtype=np.float64)
            cam_id = int(props[8])
            name_bytes = bytearray()
            ch = _read_bytes(fid, 1, "c")[0]
            while ch != b"\x00":
                name_bytes.extend(ch)
                ch = _read_bytes(fid, 1, "c")[0]
            num_pts2d = int(_read_bytes(fid, 8, "Q")[0])
            if num_pts2d > 0:
                raw_pts = _read_bytes(fid, 24 * num_pts2d, "ddq" * num_pts2d)
                xys = np.column_stack([raw_pts[0::3], raw_pts[1::3]]).astype(np.float64)
                p3d_ids = np.array(raw_pts[2::3], dtype=np.int64)
            else:
                xys = np.empty((0, 2), dtype=np.float64)
                p3d_ids = np.empty((0,), dtype=np.int64)
            images[img_id] = BaseImage(img_id, qvec, tvec, cam_id, name_bytes.decode("utf-8"), xys, p3d_ids)
    return images


def read_points3D_binary(path: str) -> dict:
    pts3d = {}
    with open(path, "rb") as fid:
        for _ in range(_read_bytes(fid, 8, "Q")[0]):
            props = _read_bytes(fid, 43, "QdddBBBd")
            pt_id = int(props[0])
            track_len = int(_read_bytes(fid, 8, "Q")[0])
            if track_len > 0:
                track = _read_bytes(fid, 8 * track_len, "ii" * track_len)
                image_ids = np.array(track[0::2], dtype=np.int64)
                point2D_idxs = np.array(track[1::2], dtype=np.int64)
            else:
                image_ids = np.empty((0,), dtype=np.int64)
                point2D_idxs = np.empty((0,), dtype=np.int64)
            pts3d[pt_id] = Point3D(
                pt_id,
                np.array(props[1:4], dtype=np.float64),
                np.array(props[4:7], dtype=np.uint8),
                float(props[7]),
                image_ids,
                point2D_idxs,
            )
    return pts3d


def read_cameras_text(path: str) -> dict:
    cameras = {}
    with open(path, "r", encoding="utf-8") as fid:
        for raw_line in fid:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            elems = line.split()
            cam_id = int(elems[0])
            model = elems[1]
            width = int(elems[2])
            height = int(elems[3])
            params = np.array([float(v) for v in elems[4:]], dtype=np.float64)
            cameras[cam_id] = Camera(cam_id, model, width, height, params)
    return cameras


def read_images_text(path: str) -> dict:
    images = {}
    with open(path, "r", encoding="utf-8") as fid:
        lines = fid.readlines()
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i].strip()
        i += 1
        if not line or line.startswith("#"):
            continue
        elems = line.split(maxsplit=9)
        if len(elems) < 10:
            raise ValueError(f"Malformed COLMAP images.txt line: {line!r}")
        img_id = int(elems[0])
        qvec = np.array([float(v) for v in elems[1:5]], dtype=np.float64)
        tvec = np.array([float(v) for v in elems[5:8]], dtype=np.float64)
        cam_id = int(elems[8])
        img_name = elems[9]
        while i < n and lines[i].lstrip().startswith("#"):
            i += 1
        line2 = lines[i].strip() if i < n else ""
        if i < n:
            i += 1
        if line2:
            pts = line2.split()
            num_triplets = len(pts) // 3
            if num_triplets > 0:
                xys = np.column_stack(
                    [
                        [float(pts[3 * j]) for j in range(num_triplets)],
                        [float(pts[3 * j + 1]) for j in range(num_triplets)],
                    ]
                ).astype(np.float64)
                p3d_ids = np.array([int(pts[3 * j + 2]) for j in range(num_triplets)], dtype=np.int64)
            else:
                xys = np.empty((0, 2), dtype=np.float64)
                p3d_ids = np.empty((0,), dtype=np.int64)
        else:
            xys = np.empty((0, 2), dtype=np.float64)
            p3d_ids = np.empty((0,), dtype=np.int64)
        images[img_id] = BaseImage(img_id, qvec, tvec, cam_id, img_name, xys, p3d_ids)
    return images


def read_points3D_text(path: str) -> dict:
    pts3d = {}
    with open(path, "r", encoding="utf-8") as fid:
        for raw_line in fid:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            elems = line.split()
            if len(elems) < 8:
                continue
            pt_id = int(elems[0])
            xyz = np.array([float(v) for v in elems[1:4]], dtype=np.float64)
            rgb = np.array([int(np.clip(round(float(v)), 0, 255)) for v in elems[4:7]], dtype=np.uint8)
            err = float(elems[7])
            track = elems[8:]
            pair_count = len(track) // 2
            image_ids = np.array([int(track[2 * j]) for j in range(pair_count)], dtype=np.int64)
            point2D_idxs = np.array([int(track[2 * j + 1]) for j in range(pair_count)], dtype=np.int64)
            pts3d[pt_id] = Point3D(pt_id, xyz, rgb, err, image_ids, point2D_idxs)
    return pts3d


def write_cameras_binary(cameras: dict, path: str) -> dict:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as fid:
        _write_bytes(fid, len(cameras), "Q")
        for _, cam in cameras.items():
            if isinstance(cam.model, (int, np.integer)):
                model_id = int(cam.model)
            else:
                model_id = _COLMAP_MODEL_BY_NAME[str(cam.model).upper()][0]
            _write_bytes(fid, [int(cam.id), int(model_id), int(cam.width), int(cam.height)], "iiQQ")
            params_list = [float(p) for p in cam.params]
            if params_list:
                _write_bytes(fid, params_list, "d" * len(params_list))
    return cameras


def write_images_binary(images: dict, path: str) -> dict:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as fid:
        _write_bytes(fid, len(images), "Q")
        for _, img in images.items():
            _write_bytes(fid, int(img.id), "i")
            _write_bytes(fid, [float(v) for v in img.qvec], "dddd")
            _write_bytes(fid, [float(v) for v in img.tvec], "ddd")
            _write_bytes(fid, int(img.camera_id), "i")
            fid.write(str(img.name).encode("utf-8") + b"\x00")
            xys = np.asarray(img.xys, dtype=np.float64)
            p3d_ids = np.asarray(img.point3D_ids, dtype=np.int64)
            n_pts = int(len(p3d_ids))
            _write_bytes(fid, n_pts, "Q")
            for xy, p3d_id in zip(xys, p3d_ids):
                _write_bytes(fid, [float(xy[0]), float(xy[1]), int(p3d_id)], "ddq")
    return images


def write_points3D_binary(points3D: dict, path: str) -> dict:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as fid:
        _write_bytes(fid, len(points3D), "Q")
        for _, pt in points3D.items():
            _write_bytes(fid, int(pt.id), "Q")
            _write_bytes(fid, [float(v) for v in pt.xyz], "ddd")
            rgb_vals = [int(np.clip(round(float(c)), 0, 255)) for c in pt.rgb]
            _write_bytes(fid, rgb_vals, "BBB")
            _write_bytes(fid, float(pt.error), "d")
            img_ids = np.asarray(pt.image_ids, dtype=np.int64)
            pt2d_idxs = np.asarray(pt.point2D_idxs, dtype=np.int64)
            track_len = int(len(img_ids))
            _write_bytes(fid, track_len, "Q")
            for im_id, p2d_idx in zip(img_ids, pt2d_idxs):
                _write_bytes(fid, [int(im_id), int(p2d_idx)], "ii")
    return points3D


def write_cameras_text(cameras: dict, path: str) -> dict:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    header = (
        "# Camera list with one line of data per camera:\n"
        "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n"
        f"# Number of cameras: {len(cameras)}\n"
    )
    with open(path, "w", encoding="utf-8") as fid:
        fid.write(header)
        for _, cam in cameras.items():
            model_str = _COLMAP_MODELS[int(cam.model)][0] if isinstance(cam.model, (int, np.integer)) else str(cam.model)
            row = [int(cam.id), model_str, int(cam.width), int(cam.height), *[float(p) for p in cam.params]]
            fid.write(" ".join(str(x) for x in row) + "\n")
    return cameras


def write_images_text(images: dict, path: str) -> dict:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    mean_obs = (sum(len(img.point3D_ids) for img in images.values()) / len(images)) if images else 0.0
    header = (
        "# Image list with two lines of data per image:\n"
        "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n"
        "#   POINTS2D[] as (X, Y, POINT3D_ID)\n"
        f"# Number of images: {len(images)}, mean observations per image: {mean_obs:.2f}\n"
    )
    with open(path, "w", encoding="utf-8") as fid:
        fid.write(header)
        for _, img in images.items():
            img_hdr = [
                int(img.id),
                *[float(v) for v in img.qvec],
                *[float(v) for v in img.tvec],
                int(img.camera_id),
                str(img.name),
            ]
            fid.write(" ".join(str(x) for x in img_hdr) + "\n")
            pts_tokens = [
                f"{float(xy[0])} {float(xy[1])} {int(pid)}"
                for xy, pid in zip(np.asarray(img.xys, dtype=np.float64), np.asarray(img.point3D_ids, dtype=np.int64))
            ]
            fid.write(" ".join(pts_tokens) + "\n")
    return images


def write_points3D_text(points3D: dict, path: str) -> dict:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    mean_track = (sum(len(pt.image_ids) for pt in points3D.values()) / len(points3D)) if points3D else 0.0
    header = (
        "# 3D point list with one line of data per point:\n"
        "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n"
        f"# Number of points: {len(points3D)}, mean track length: {mean_track:.2f}\n"
    )
    with open(path, "w", encoding="utf-8") as fid:
        fid.write(header)
        for _, pt in points3D.items():
            rgb_vals = [int(np.clip(round(float(c)), 0, 255)) for c in pt.rgb]
            pt_hdr = [int(pt.id), *[float(v) for v in pt.xyz], *rgb_vals, float(pt.error)]
            track_tokens = [
                f"{int(im_id)} {int(p2d)}"
                for im_id, p2d in zip(np.asarray(pt.image_ids, dtype=np.int64), np.asarray(pt.point2D_idxs, dtype=np.int64))
            ]
            line = " ".join([*(str(x) for x in pt_hdr), *track_tokens])
            fid.write(line + "\n")
    return points3D


def write_colmap_model(cameras: dict, images: dict, points3D: dict, path: str, ext: str = ".bin") -> tuple[dict, dict, dict]:
    os.makedirs(path, exist_ok=True)
    norm_ext = ext if str(ext).startswith(".") else f".{ext}"
    if norm_ext == ".txt":
        write_cameras_text(cameras, os.path.join(path, "cameras.txt"))
        write_images_text(images, os.path.join(path, "images.txt"))
        write_points3D_text(points3D, os.path.join(path, "points3D.txt"))
    elif norm_ext == ".bin":
        write_cameras_binary(cameras, os.path.join(path, "cameras.bin"))
        write_images_binary(images, os.path.join(path, "images.bin"))
        write_points3D_binary(points3D, os.path.join(path, "points3D.bin"))
    else:
        raise ValueError(f"Unsupported COLMAP model format extension: {ext!r} (expected '.bin' or '.txt')")
    return cameras, images, points3D


def _read_colmap_sparse(sparse_dir: str, include_points: bool = True) -> tuple[dict, dict, dict]:
    cam_bin = os.path.join(sparse_dir, "cameras.bin")
    img_bin = os.path.join(sparse_dir, "images.bin")
    pts_bin = os.path.join(sparse_dir, "points3D.bin")
    cam_txt = os.path.join(sparse_dir, "cameras.txt")
    img_txt = os.path.join(sparse_dir, "images.txt")
    pts_txt = os.path.join(sparse_dir, "points3D.txt")

    if os.path.isfile(cam_bin) and os.path.isfile(img_bin):
        camdata = read_cameras_binary(cam_bin)
        imdata = read_images_binary(img_bin)
        pts3d = read_points3D_binary(pts_bin) if include_points and os.path.isfile(pts_bin) else {}
        return camdata, imdata, pts3d

    if os.path.isfile(cam_txt) and os.path.isfile(img_txt):
        camdata = read_cameras_text(cam_txt)
        imdata = read_images_text(img_txt)
        pts3d = read_points3D_text(pts_txt) if include_points and os.path.isfile(pts_txt) else {}
        return camdata, imdata, pts3d

    raise FileNotFoundError(f"Expected COLMAP .bin or .txt files in: {sparse_dir}")


def _extract_colmap_intrinsics(cam: Camera) -> tuple[float, float, float, float, list[float]]:
    p = [float(v) for v in cam.params]
    model = str(cam.model).upper()
    if model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL", "SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE"):
        fx = fy = p[0]
        cx = p[1] if len(p) > 1 else 0.5 * float(cam.width)
        cy = p[2] if len(p) > 2 else 0.5 * float(cam.height)
        dist = p[3:]
    elif len(p) >= 4:
        fx, fy, cx, cy = p[0], p[1], p[2], p[3]
        dist = p[4:]
    else:
        fx = fy = p[0] if p else float(max(cam.width, cam.height))
        cx = p[1] if len(p) > 1 else 0.5 * float(cam.width)
        cy = p[2] if len(p) > 2 else 0.5 * float(cam.height)
        dist = []
    return float(fx), float(fy), float(cx), float(cy), dist


def _build_colmap_meta_dict(camdata: dict, imdata: dict) -> dict:
    ordered_keys = list(imdata.keys())
    names = [imdata[k].name for k in ordered_keys]
    perm = np.argsort(names)
    reg_names, calib_sizes, intrinsics, models, dist_params, raw_params = [], [], [], [], [], []
    for idx in perm:
        im = imdata[ordered_keys[int(idx)]]
        cam = camdata[im.camera_id]
        fx, fy, cx, cy, dist = _extract_colmap_intrinsics(cam)
        reg_names.append(str(im.name))
        calib_sizes.append([int(cam.width), int(cam.height)])
        intrinsics.append([fx, fy, cx, cy])
        models.append(str(cam.model))
        dist_params.append([float(v) for v in dist])
        raw_params.append([float(v) for v in cam.params])
    return {
        "registered_names": reg_names,
        "calib_sizes": calib_sizes,
        "intrinsics": intrinsics,
        "models": models,
        "dist_params": dist_params,
        "camera_params": raw_params,
    }


def load_colmap_sparse_data(sparse_dir: str):
    camdata, imdata, pts3d = _read_colmap_sparse(sparse_dir, include_points=True)
    if len(imdata) == 0:
        raise ValueError(f"No registered images found in COLMAP sparse directory: {sparse_dir}")

    ordered_keys = list(imdata.keys())
    names = [imdata[k].name for k in ordered_keys]
    image_id_to_idx = {imdata[k].id: idx for idx, k in enumerate(ordered_keys)}
    perm = np.argsort(names)

    bottom = np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float64)
    w2c_mats = []
    hwf_cols = []
    for k in ordered_keys:
        im = imdata[k]
        cam = camdata[im.camera_id]
        fx, _, _, _, _ = _extract_colmap_intrinsics(cam)
        m = np.concatenate([np.concatenate([qvec2rotmat(im.qvec), im.tvec.reshape([3, 1])], 1), bottom], 0)
        w2c_mats.append(m)
        hwf_cols.append([float(cam.height), float(cam.width), float(fx)])

    c2w_mats = np.linalg.inv(np.stack(w2c_mats, 0))
    poses = c2w_mats[:, :3, :4].transpose([1, 2, 0])
    hwf_mat = np.asarray(hwf_cols, dtype=np.float64).T[:, np.newaxis, :]
    poses = np.concatenate([poses, hwf_mat], 1)
    poses = np.concatenate(
        [poses[:, 1:2, :], poses[:, 0:1, :], -poses[:, 2:3, :], poses[:, 3:4, :], poses[:, 4:5, :]], 1
    )
    return poses, pts3d, perm, image_id_to_idx, len(camdata), len(names)


def save_poses_bounds(output_path: str, poses: np.ndarray, pts3d: dict, perm: np.ndarray, image_id_to_idx: dict) -> np.ndarray:
    num_cams = poses.shape[-1]
    save_arr = []
    if len(pts3d) == 0:
        for i in perm:
            save_arr.append(np.concatenate([poses[..., int(i)].ravel(), np.array([0.1, 10.0], dtype=np.float64)], 0))
    else:
        pts_list = list(pts3d.values())
        pts_xyz = np.asarray([pt.xyz for pt in pts_list], dtype=np.float64)
        cam_pt_indices = [[] for _ in range(num_cams)]
        for pt_idx, pt in enumerate(pts_list):
            for img_id in pt.image_ids:
                cam_idx = image_id_to_idx.get(int(img_id))
                if cam_idx is not None:
                    cam_pt_indices[cam_idx].append(pt_idx)

        for i in perm:
            idx_int = int(i)
            pt_idxs = cam_pt_indices[idx_int]
            if pt_idxs:
                vis_pts = pts_xyz[np.unique(np.asarray(pt_idxs, dtype=np.int64))]
                zs = -((vis_pts - poses[:3, 3, idx_int]) @ poses[:3, 2, idx_int])
                finite_zs = zs[np.isfinite(zs)]
                if len(finite_zs) > 0:
                    close_depth = float(np.percentile(finite_zs, 0.1))
                    inf_depth = float(np.percentile(finite_zs, 99.9))
                    if close_depth <= 0.0:
                        pos_zs = finite_zs[finite_zs > 1e-4]
                        if len(pos_zs) > 0:
                            close_depth = float(np.percentile(pos_zs, 0.1))
                            inf_depth = float(np.percentile(pos_zs, 99.9))
                        else:
                            close_depth, inf_depth = 0.1, 10.0
                    if not np.isfinite(close_depth) or not np.isfinite(inf_depth) or close_depth <= 0.0:
                        close_depth, inf_depth = 0.1, 10.0
                    elif inf_depth <= close_depth + 1e-6:
                        close_depth = max(close_depth * 0.9, 0.1)
                        inf_depth = max(inf_depth * 1.1, close_depth + 1.0)
                else:
                    close_depth, inf_depth = 0.1, 10.0
            else:
                close_depth, inf_depth = 0.1, 10.0
            save_arr.append(np.concatenate([poses[..., idx_int].ravel(), np.array([close_depth, inf_depth], dtype=np.float64)], 0))

    save_arr_np = np.array(save_arr, dtype=np.float64)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    np.save(output_path, save_arr_np)
    return save_arr_np


def convert_sparse_to_poses_bounds(sparse_dir: str, output_poses_path: str) -> np.ndarray:
    poses, pts3d, perm, image_id_to_idx, n_cams, n_imgs = load_colmap_sparse_data(sparse_dir)
    save_arr = save_poses_bounds(output_poses_path, poses, pts3d, perm, image_id_to_idx)
    camdata, imdata, _ = _read_colmap_sparse(sparse_dir, include_points=False)
    meta = _build_colmap_meta_dict(camdata, imdata)
    meta_path = os.path.join(os.path.dirname(os.path.abspath(output_poses_path)), "colmap_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"Converted COLMAP sparse ({n_cams} cam, {n_imgs} imgs) -> {output_poses_path} {save_arr.shape}")
    return save_arr


def _load_colmap_meta(basedir: str) -> dict | None:
    meta_path = os.path.join(basedir, "colmap_meta.json")
    if os.path.isfile(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            return json.load(f)
    sparse_dir = find_sparse_dir(basedir)
    if sparse_dir is not None:
        camdata, imdata, _ = _read_colmap_sparse(sparse_dir, include_points=False)
        if len(imdata) > 0:
            return _build_colmap_meta_dict(camdata, imdata)
    return None
