"""Auto-cropped 3D mesh extraction, floater pruning, decimation, color baking, GLB/PLY/OBJ/DAE & turntable."""

from __future__ import annotations

import collections
import importlib.util
import json
import os
import struct

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

if importlib.util.find_spec("mcubes") is not None:
    import mcubes
else:  # pragma: no cover - optional dependency
    mcubes = None

if importlib.util.find_spec("trimesh") is not None:
    import trimesh
else:  # pragma: no cover - optional dependency
    trimesh = None

from .checkpoint import load_standalone_model
from .datasets import pose_spherical
from .models import _unwrap_compiled
from .runtime import default_work_dir
from .viewer import _write_mp4_safe


def _marching_tetrahedra_fallback(sigma: np.ndarray, threshold: float):
    """Pure-NumPy Marching Tetrahedra isosurface extractor fallback."""
    tetra_corners = (
        (0, 5, 1, 6),
        (0, 1, 2, 6),
        (0, 2, 3, 6),
        (0, 3, 7, 6),
        (0, 7, 4, 6),
        (0, 4, 5, 6),
    )
    cube_offsets = (
        (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
        (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1),
    )

    nx, ny, nz = sigma.shape
    vert_map = {}
    verts = []
    tris = []

    def _interp_vertex(p1, p2, v1, v2):
        key = (p1, p2) if p1 < p2 else (p2, p1)
        idx = vert_map.get(key)
        if idx is not None:
            return idx
        denom = float(v2 - v1)
        alpha = 0.5 if abs(denom) < 1e-12 else float(threshold - v1) / denom
        alpha = min(1.0, max(0.0, alpha))
        pos = (1.0 - alpha) * np.array(p1, dtype=np.float32) + alpha * np.array(p2, dtype=np.float32)
        idx = len(verts)
        verts.append(pos)
        vert_map[key] = idx
        return idx

    for x in range(nx - 1):
        for y in range(ny - 1):
            for z in range(nz - 1):
                vals = [float(sigma[x + dx, y + dy, z + dz]) for dx, dy, dz in cube_offsets]
                if all(v >= threshold for v in vals) or all(v < threshold for v in vals):
                    continue
                coords = [(x + dx, y + dy, z + dz) for dx, dy, dz in cube_offsets]
                for c0, c1, c2, c3 in tetra_corners:
                    tc = (c0, c1, c2, c3)
                    inside = [k for k in tc if vals[k] >= threshold]
                    outside = [k for k in tc if vals[k] < threshold]
                    if len(inside) == 0 or len(inside) == 4:
                        continue
                    if len(inside) == 1:
                        a = inside[0]
                        b, c, d = outside
                        v1 = _interp_vertex(coords[a], coords[b], vals[a], vals[b])
                        v2 = _interp_vertex(coords[a], coords[c], vals[a], vals[c])
                        v3 = _interp_vertex(coords[a], coords[d], vals[a], vals[d])
                        tris.append([v1, v2, v3])
                    elif len(inside) == 3:
                        a = outside[0]
                        b, c, d = inside
                        v1 = _interp_vertex(coords[a], coords[b], vals[a], vals[b])
                        v2 = _interp_vertex(coords[a], coords[d], vals[a], vals[d])
                        v3 = _interp_vertex(coords[a], coords[c], vals[a], vals[c])
                        tris.append([v1, v2, v3])
                    else:
                        a, b = inside
                        c, d = outside
                        v01 = _interp_vertex(coords[a], coords[c], vals[a], vals[c])
                        v02 = _interp_vertex(coords[a], coords[d], vals[a], vals[d])
                        v11 = _interp_vertex(coords[b], coords[c], vals[b], vals[c])
                        v12 = _interp_vertex(coords[b], coords[d], vals[b], vals[d])
                        tris.append([v01, v11, v12])
                        tris.append([v01, v12, v02])

    if not verts:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32)
    return np.asarray(verts, dtype=np.float32), np.asarray(tris, dtype=np.int32)


class _SimpleMeshFallback:
    """Lightweight vertex-colored mesh fallback when trimesh is unavailable."""

    def __init__(self, vertices, faces, vertex_colors=None):
        self.vertices = np.asarray(vertices, dtype=np.float32).reshape(-1, 3)
        self.faces = np.asarray(faces, dtype=np.int32).reshape(-1, 3)
        self.vertex_colors = None
        if vertex_colors is not None and len(vertex_colors) == len(self.vertices):
            vc = np.asarray(vertex_colors)
            if np.issubdtype(vc.dtype, np.floating) and (vc.size == 0 or float(np.max(vc)) <= 1.0):
                vc = np.clip(np.round(vc * 255.0), 0.0, 255.0).astype(np.uint8)
            else:
                vc = np.clip(vc, 0, 255).astype(np.uint8)
            self.vertex_colors = vc[:, :3]

    def show(self):
        print(f"Mesh preview: {len(self.vertices)} vertices, {len(self.faces)} triangles")

    def export(self, path: str):
        ext = os.path.splitext(path)[1].lower()
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        if ext == ".obj":
            with open(path, "w", encoding="utf-8") as fh:
                if self.vertex_colors is not None:
                    for v, c in zip(self.vertices, self.vertex_colors):
                        fh.write(
                            f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f} "
                            f"{c[0] / 255.0:.5f} {c[1] / 255.0:.5f} {c[2] / 255.0:.5f}\n"
                        )
                else:
                    for v in self.vertices:
                        fh.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
                for f in self.faces:
                    fh.write(f"f {int(f[0]) + 1} {int(f[1]) + 1} {int(f[2]) + 1}\n")
        elif ext == ".ply":
            with open(path, "w", encoding="utf-8") as fh:
                fh.write("ply\nformat ascii 1.0\n")
                fh.write(f"element vertex {len(self.vertices)}\n")
                fh.write("property float x\nproperty float y\nproperty float z\n")
                if self.vertex_colors is not None:
                    fh.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
                fh.write(f"element face {len(self.faces)}\n")
                fh.write("property list uchar int vertex_indices\nend_header\n")
                if self.vertex_colors is not None:
                    for v, c in zip(self.vertices, self.vertex_colors):
                        fh.write(f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f} {int(c[0])} {int(c[1])} {int(c[2])}\n")
                else:
                    for v in self.vertices:
                        fh.write(f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
                for f in self.faces:
                    fh.write(f"3 {int(f[0])} {int(f[1])} {int(f[2])}\n")


def auto_detect_mesh_bounds(
    render_kwargs_test: dict,
    search_bound: float | str | tuple[float, float, float] | None = None,
    scout_N: int = 64,
    pad_frac: float = 0.15,
    chunk: int = 65536,
    device: torch.device | None = None,
    scene_meta: dict | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Scout a coarse 3D density grid to auto-crop tight subject bounds around main occupied components."""
    is_auto = search_bound is None or (isinstance(search_bound, str) and search_bound.strip().lower() == "auto")
    if isinstance(search_bound, (tuple, list, np.ndarray)) and len(search_bound) == 3:
        b = np.maximum(np.abs(np.asarray(search_bound, dtype=np.float32).reshape(3)), 1e-3)
        smin, smax = (-b).astype(np.float32), b.astype(np.float32)
    elif not is_auto:
        bf = max(float(search_bound), 1e-3)
        smin = np.array([-bf, -bf, -bf], dtype=np.float32)
        smax = np.array([bf, bf, bf], dtype=np.float32)
    elif render_kwargs_test.get("ndc", False):
        smin = np.array([-1.0, -1.0, -1.0], dtype=np.float32)
        smax = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    elif isinstance(scene_meta, dict) and scene_meta.get("render_poses") is not None and len(scene_meta["render_poses"]) >= 2:
        rp = np.asarray(scene_meta["render_poses"], dtype=np.float64)
        ro = rp[:, :3, 3]
        fwds = -rp[:, :3, 2]
        fnorm = np.linalg.norm(fwds, axis=-1, keepdims=True)
        fwds = fwds / np.maximum(fnorm, 1e-8)
        A = np.eye(3, dtype=np.float64)[None] - fwds[:, :, None] * fwds[:, None, :]
        b_vec = -np.einsum("nij,nj->ni", A, ro)
        c_look = np.squeeze(-np.linalg.pinv(A.mean(axis=0)) @ b_vec.mean(axis=0))
        origin_med = max(float(np.median(np.linalg.norm(ro, axis=-1))), 1e-3)
        if not np.all(np.isfinite(c_look)) or float(np.linalg.norm(c_look)) > 2.0 * origin_med:
            c_look = np.zeros(3, dtype=np.float64)
        median_dist = float(np.median(np.linalg.norm(ro - c_look[None, :], axis=-1)))
        if not np.isfinite(median_dist) or median_dist < 1e-3:
            median_dist = origin_med
        r = float(np.clip(0.45 * median_dist, 1.2, 2.5))
        c32 = c_look.astype(np.float32)
        smin = (c32 - r).astype(np.float32)
        smax = (c32 + r).astype(np.float32)
    else:
        smin = np.array([-1.2, -1.2, -1.2], dtype=np.float32)
        smax = np.array([1.2, 1.2, 1.2], dtype=np.float32)

    scout_N = max(4, int(scout_N))
    sigma, _ = query_density_and_color_grid(
        render_kwargs_test,
        N=scout_N,
        bbox_min=tuple(smin.tolist()),
        bbox_max=tuple(smax.tolist()),
        chunk=chunk,
        device=device,
        return_grid=True,
    )
    s_max = float(np.max(sigma)) if sigma.size > 0 else 0.0
    if s_max <= 1e-6:
        return smin.astype(np.float32), smax.astype(np.float32)

    sig_phys = -float(np.log(0.5)) / max(0.5 * float(np.max(smax - smin)) / float(scout_N), 0.015)
    pos = sigma[sigma > 1e-4]
    if sig_phys < 0.5 * s_max:
        th = sig_phys
    elif pos.size > 0:
        th = float(np.percentile(pos, 50.0))
    else:
        th = 0.5 * s_max

    occ = sigma > th
    if not np.any(occ):
        return smin.astype(np.float32), smax.astype(np.float32)

    try:
        from scipy import ndimage as _ndimage
        struct6 = np.zeros((3, 3, 3), dtype=np.int32)
        struct6[1, 1, 1] = 1
        struct6[0, 1, 1] = struct6[2, 1, 1] = 1
        struct6[1, 0, 1] = struct6[1, 2, 1] = 1
        struct6[1, 1, 0] = struct6[1, 1, 2] = 1
        labels, n_comp = _ndimage.label(occ, structure=struct6)
    except Exception:
        labels = np.zeros(occ.shape, dtype=np.int32)
        n_comp = 0
        sx, sy, sz = occ.shape
        for px, py, pz in np.argwhere(occ):
            ix, iy, iz = int(px), int(py), int(pz)
            if labels[ix, iy, iz] != 0:
                continue
            n_comp += 1
            q = collections.deque([(ix, iy, iz)])
            labels[ix, iy, iz] = n_comp
            while q:
                cx, cy, cz = q.popleft()
                for dx, dy, dz in ((-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)):
                    nx_, ny_, nz_ = cx + dx, cy + dy, cz + dz
                    if (
                        0 <= nx_ < sx
                        and 0 <= ny_ < sy
                        and 0 <= nz_ < sz
                        and occ[nx_, ny_, nz_]
                        and labels[nx_, ny_, nz_] == 0
                    ):
                        labels[nx_, ny_, nz_] = n_comp
                        q.append((nx_, ny_, nz_))

    if n_comp == 0:
        return smin.astype(np.float32), smax.astype(np.float32)

    counts = np.bincount(labels.ravel())
    counts[0] = 0
    max_vox = int(counts.max())
    keep_thresh = max(4, int(0.05 * max_vox))
    keep_labels = np.flatnonzero(counts >= keep_thresh)
    if keep_labels.size == 0:
        keep_labels = np.array([int(np.argmax(counts))], dtype=np.int64)

    coords = np.argwhere(np.isin(labels, keep_labels))
    if coords.size == 0:
        return smin.astype(np.float32), smax.astype(np.float32)

    lo_idx = coords.min(axis=0).astype(np.float32)
    hi_idx = coords.max(axis=0).astype(np.float32)
    lo_w = smin + (lo_idx / float(scout_N)) * (smax - smin)
    hi_w = smin + (hi_idx / float(scout_N)) * (smax - smin)
    pad = float(pad_frac) * max(float(np.max(hi_w - lo_w)), 0.1)
    bmin = np.maximum(smin, lo_w - pad).astype(np.float32)
    bmax = np.minimum(smax, hi_w + pad).astype(np.float32)
    if np.any(bmax <= bmin + 1e-4):
        return smin.astype(np.float32), smax.astype(np.float32)
    return bmin, bmax


def query_density_and_color_grid(
    render_kwargs_test: dict,
    N: int = 128,
    bound: float | str | tuple[float, float, float] | None = 1.2,
    chunk: int = 1024 * 64,
    threshold: float | None = None,
    auto_threshold: bool = True,
    show_hist: bool = False,
    bbox_min: tuple[float, float, float] | None = None,
    bbox_max: tuple[float, float, float] | None = None,
    device: torch.device | None = None,
    return_grid: bool = False,
):
    """Query trained NeRF MLP on a dense (N+1)^3 3D grid and extract a colored isosurface.

    Returns `(vertices_world, triangles, vertex_colors_u8)` by default, or
    `(sigma_grid, rgb_grid)` when `return_grid=True`.
    """
    N = max(2, int(N))
    net_fn = render_kwargs_test["network_query_fn"]
    target_net = render_kwargs_test.get("network_fine") or render_kwargs_test["network_fn"]

    dev = device
    if dev is None:
        unwrapped = _unwrap_compiled(target_net)
        params = list(unwrapped.parameters()) if isinstance(unwrapped, nn.Module) else []
        dev = params[0].device if params else torch.device("cpu")

    if bbox_min is not None and bbox_max is not None:
        bmin = np.asarray(bbox_min, dtype=np.float32).reshape(3)
        bmax = np.asarray(bbox_max, dtype=np.float32).reshape(3)
    elif bound is None or (isinstance(bound, str) and bound.strip().lower() == "auto"):
        bf = 1.0 if render_kwargs_test.get("ndc", False) else 1.2
        bmin = np.array([-bf, -bf, -bf], dtype=np.float32)
        bmax = np.array([bf, bf, bf], dtype=np.float32)
    elif isinstance(bound, (tuple, list, np.ndarray)) and len(bound) == 3:
        b = np.asarray(bound, dtype=np.float32).reshape(3)
        bmin, bmax = -b, b
    else:
        bf = float(bound)
        bmin = np.array([-bf, -bf, -bf], dtype=np.float32)
        bmax = np.array([bf, bf, bf], dtype=np.float32)

    tx = np.linspace(float(bmin[0]), float(bmax[0]), N + 1, dtype=np.float32)
    ty = np.linspace(float(bmin[1]), float(bmax[1]), N + 1, dtype=np.float32)
    tz = np.linspace(float(bmin[2]), float(bmax[2]), N + 1, dtype=np.float32)
    gx, gy, gz = np.meshgrid(tx, ty, tz, indexing="ij")
    query_pts = np.stack([gx, gy, gz], axis=-1).astype(np.float32)
    sh = query_pts.shape
    flat = torch.from_numpy(query_pts.reshape(-1, 3))

    use_vd = bool(render_kwargs_test.get("use_viewdirs", False))
    viewdirs_zeros = torch.zeros((1, 3), dtype=torch.float32, device=dev) if use_vd else None

    raw_chunks = []
    with torch.inference_mode():
        for i in range(0, flat.shape[0], max(1, int(chunk))):
            pts_batch = flat[i : i + max(1, int(chunk)), None, :].to(dev)
            vd_batch = viewdirs_zeros.expand(pts_batch.shape[0], 3) if viewdirs_zeros is not None else None
            out = net_fn(pts_batch, vd_batch, target_net)
            raw_chunks.append(out.float().cpu().numpy())

    raw = np.concatenate(raw_chunks, axis=0).reshape(*sh[:-1], -1)
    sigma = np.maximum(raw[..., 3], 0.0).astype(np.float32)
    rgb_grid = (1.0 / (1.0 + np.exp(-np.clip(raw[..., :3], -20.0, 20.0)))).astype(np.float32)

    if show_hist:
        plt.figure(figsize=(6, 3.5))
        plt.hist(np.maximum(0.0, sigma.ravel()), bins=60, log=True)
        plt.title("Predicted Volume Density Sigma Distribution")
        plt.xlabel("Sigma")
        plt.ylabel("Voxel Count (log)")
        plt.grid(True, alpha=0.3)
        plt.show()

    if return_grid:
        return sigma, rgb_grid

    s_min, s_max = float(np.min(sigma)), float(np.max(sigma))
    if threshold is None:
        step_world = float(np.max(bmax - bmin)) / float(N)
        delta_ref = max(2.0 * step_world, 0.015)
        sigma_phys = -float(np.log(0.5)) / delta_ref
        if s_max > 2.0 * sigma_phys:
            mc_field = (1.0 - np.exp(-sigma * delta_ref)).astype(np.float32)
            mc_level = 0.5
        else:
            mc_field = sigma
            pos = sigma[sigma > 1e-4]
            if pos.size > 0:
                mc_level = float(np.percentile(pos, 50.0))
                if not (s_min < mc_level < s_max):
                    mc_level = 0.5 * (s_min + s_max)
            else:
                mc_level = 0.5 * (s_min + s_max)
    else:
        mc_field = sigma
        mc_level = float(threshold)
        if auto_threshold and not (s_min < mc_level < s_max) and s_max > s_min:
            pos = sigma[sigma > 1e-4]
            if pos.size > 0:
                mc_level = float(np.percentile(pos, 50.0))
            if not (s_min < mc_level < s_max):
                mc_level = 0.5 * (s_min + s_max)

    f_min, f_max = float(np.min(mc_field)), float(np.max(mc_field))
    if not (f_min < mc_level < f_max):
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.int32),
            np.zeros((0, 3), dtype=np.uint8),
        )

    try:
        import mcubes
        verts_vox, tris = mcubes.marching_cubes(mc_field, mc_level)
    except Exception:
        try:
            from skimage.measure import marching_cubes as sk_marching_cubes
            verts_vox, tris, _, _ = sk_marching_cubes(mc_field, level=mc_level)
        except Exception:
            verts_vox, tris = _marching_tetrahedra_fallback(mc_field, mc_level)

    verts_vox = np.asarray(verts_vox, dtype=np.float32).reshape(-1, 3)
    tris = np.asarray(tris, dtype=np.int32).reshape(-1, 3)
    if len(verts_vox) == 0 or len(tris) == 0:
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.int32),
            np.zeros((0, 3), dtype=np.uint8),
        )

    # Map voxel indices [0, N] -> world coordinates [bmin, bmax]
    verts_world = (bmin[None, :] + (verts_vox / float(N)) * (bmax - bmin)[None, :]).astype(np.float32)

    # Sample RGB colors from the color grid at nearest voxel coordinates
    vi = np.clip(np.round(verts_vox).astype(np.int32), 0, N)
    vcols_f = rgb_grid[vi[:, 0], vi[:, 1], vi[:, 2]]
    vcols_u8 = np.clip(np.round(vcols_f * 255.0), 0.0, 255.0).astype(np.uint8)
    return verts_world, tris, vcols_u8


def prune_mesh_floaters(
    vertices: np.ndarray,
    triangles: np.ndarray,
    vertex_colors: np.ndarray | None = None,
    min_rel_faces: float = 0.015,
    min_abs_faces: int = 64,
):
    """Remove small disconnected floating mesh components via triangle connected-component filtering."""
    verts = np.asarray(vertices, dtype=np.float32).reshape(-1, 3)
    tris = np.asarray(triangles, dtype=np.int32).reshape(-1, 3)
    vcols = np.asarray(vertex_colors) if vertex_colors is not None else None

    if len(verts) == 0 or len(tris) == 0:
        return verts, tris, vcols

    n_verts = len(verts)
    try:
        from scipy import sparse as _sp
        from scipy.sparse import csgraph as _csgraph

        rows = np.concatenate([tris[:, 0], tris[:, 1], tris[:, 2]])
        cols = np.concatenate([tris[:, 1], tris[:, 2], tris[:, 0]])
        data = np.ones(len(rows), dtype=np.int8)
        adj = _sp.coo_matrix((data, (rows, cols)), shape=(n_verts, n_verts))
        n_comp, v_labels = _csgraph.connected_components(adj, directed=False)
    except Exception:
        parent = list(range(n_verts))

        def _find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def _union(a: int, b: int) -> None:
            ra, rb = _find(a), _find(b)
            if ra != rb:
                parent[rb] = ra

        for t0, t1, t2 in tris:
            i0, i1, i2 = int(t0), int(t1), int(t2)
            _union(i0, i1)
            _union(i1, i2)
        roots = np.array([_find(i) for i in range(n_verts)], dtype=np.int32)
        _, v_labels = np.unique(roots, return_inverse=True)
        n_comp = int(v_labels.max()) + 1 if v_labels.size > 0 else 0

    if n_comp <= 1:
        return verts, tris, vcols

    tri_labels = v_labels[tris[:, 0]]
    face_counts = np.bincount(tri_labels, minlength=n_comp)
    max_faces = int(face_counts.max())
    keep_min = max(int(min_abs_faces), int(float(min_rel_faces) * max_faces))
    keep_comp = np.flatnonzero(face_counts >= keep_min)
    if keep_comp.size == 0:
        keep_comp = np.array([int(np.argmax(face_counts))], dtype=np.int64)

    keep_mask = np.isin(tri_labels, keep_comp)
    kept_tris = tris[keep_mask]
    if len(kept_tris) == 0:
        return verts, tris, vcols

    used_verts, inv = np.unique(kept_tris.ravel(), return_inverse=True)
    new_verts = verts[used_verts].astype(np.float32)
    new_tris = inv.reshape(-1, 3).astype(np.int32)
    new_cols = vcols[used_verts] if (vcols is not None and len(vcols) == len(verts)) else vcols
    return new_verts, new_tris, new_cols


def decimate_mesh_vertex_clustering(
    vertices: np.ndarray,
    triangles: np.ndarray,
    vertex_colors: np.ndarray | None = None,
    target_triangles: int = 200000,
    voxel_size: float | None = None,
):
    """Fast vectorized vertex-clustering decimation with 2D-surface scaling and binary search."""
    verts = np.asarray(vertices, dtype=np.float32).reshape(-1, 3)
    tris = np.asarray(triangles, dtype=np.int32).reshape(-1, 3)
    vcols = np.asarray(vertex_colors) if vertex_colors is not None else None

    if len(verts) == 0 or len(tris) == 0:
        return verts, tris, vcols
    if voxel_size is None and target_triangles is not None and len(tris) <= int(target_triangles):
        return verts, tris, vcols

    vmin = verts.min(axis=0)
    vmax = verts.max(axis=0)
    extent = np.maximum(vmax - vmin, 1e-6)
    diag = float(np.linalg.norm(extent))

    def _cluster_once(vs: float):
        q = np.floor((verts - vmin[None, :]) / vs).astype(np.int64)
        uniq_q, inv = np.unique(q, axis=0, return_inverse=True)
        n_cells = len(uniq_q)

        counts = np.bincount(inv, minlength=n_cells).astype(np.float32)
        new_verts = np.zeros((n_cells, 3), dtype=np.float32)
        for ax in range(3):
            new_verts[:, ax] = np.bincount(inv, weights=verts[:, ax], minlength=n_cells) / np.maximum(counts, 1.0)

        new_cols = None
        if vcols is not None and len(vcols) == len(verts):
            vc_f = vcols.astype(np.float32)
            ch = vc_f.shape[-1] if vc_f.ndim == 2 else 3
            vc_f = vc_f.reshape(-1, ch)
            agg_c = np.zeros((n_cells, ch), dtype=np.float32)
            for c_idx in range(ch):
                agg_c[:, c_idx] = np.bincount(inv, weights=vc_f[:, c_idx], minlength=n_cells) / np.maximum(counts, 1.0)
            if vcols.dtype == np.uint8:
                new_cols = np.clip(np.round(agg_c), 0.0, 255.0).astype(np.uint8)
            else:
                new_cols = agg_c.astype(vcols.dtype)

        mapped_tris = inv[tris].astype(np.int32)
        non_degen = (
            (mapped_tris[:, 0] != mapped_tris[:, 1])
            & (mapped_tris[:, 1] != mapped_tris[:, 2])
            & (mapped_tris[:, 0] != mapped_tris[:, 2])
        )
        mapped_tris = mapped_tris[non_degen]
        if len(mapped_tris) > 0:
            sorted_keys = np.sort(mapped_tris, axis=1)
            _, uniq_tri_idx = np.unique(sorted_keys, axis=0, return_index=True)
            mapped_tris = mapped_tris[np.sort(uniq_tri_idx)]
        return new_verts, mapped_tris, new_cols

    if voxel_size is not None:
        nv, nt, nc = _cluster_once(max(float(voxel_size), 1e-6))
        if len(nt) >= 1 and len(nv) >= 3:
            return nv, nt, nc
        return verts, tris, vcols

    sample_t = tris[:: max(1, len(tris) // 50000)]
    e01 = np.linalg.norm(verts[sample_t[:, 1]] - verts[sample_t[:, 0]], axis=-1)
    e12 = np.linalg.norm(verts[sample_t[:, 2]] - verts[sample_t[:, 1]], axis=-1)
    e20 = np.linalg.norm(verts[sample_t[:, 0]] - verts[sample_t[:, 2]], axis=-1)
    edges = np.concatenate([e01, e12, e20])
    pos_edges = edges[edges > 1e-9]
    median_edge_len = float(np.median(pos_edges)) if pos_edges.size > 0 else max(diag / 100.0, 1e-5)

    tgt = max(4, int(target_triangles))
    cur_vs = max(1e-5, median_edge_len * float(np.sqrt(float(len(tris)) / float(tgt))) * 1.1)
    lo_vs: float | None = None
    hi_vs: float | None = None

    lo_target = int(0.70 * tgt)
    hi_target = int(1.05 * tgt)
    soft_cap = int(1.15 * tgt)

    best_under = None
    best_any = (verts, tris, vcols)

    for _ in range(8):
        cand_v, cand_t, cand_c = _cluster_once(cur_vs)
        n_t = len(cand_t)
        if n_t >= 1 and len(cand_v) >= 3:
            if abs(n_t - tgt) < abs(len(best_any[1]) - tgt):
                best_any = (cand_v, cand_t, cand_c)
            if n_t <= soft_cap:
                if best_under is None or abs(n_t - tgt) < abs(len(best_under[1]) - tgt):
                    best_under = (cand_v, cand_t, cand_c)
            if lo_target <= n_t <= hi_target:
                return cand_v, cand_t, cand_c

        if n_t > hi_target:
            lo_vs = cur_vs
            if hi_vs is not None:
                cur_vs = 0.5 * (lo_vs + hi_vs)
            else:
                cur_vs = cur_vs * max(1.15, float(np.sqrt(float(n_t) / float(tgt))))
        else:
            hi_vs = cur_vs
            if lo_vs is not None:
                cur_vs = 0.5 * (lo_vs + hi_vs)
            else:
                cur_vs = max(1e-6, cur_vs * 0.5)

    return best_under if best_under is not None else best_any


def bake_vertex_colors_from_nerf(
    vertices: np.ndarray,
    render_kwargs_test: dict,
    triangles: np.ndarray | None = None,
    chunk: int = 1024 * 64,
    device: torch.device | None = None,
    bound: float | tuple[float, float, float] | None = None,
    N: int | None = None,
) -> np.ndarray:
    """Bake crisp RGB vertex colors via 5-sample volume compositing along inward surface normals (float32/MPS safe)."""
    verts = np.asarray(vertices, dtype=np.float32).reshape(-1, 3)
    if len(verts) == 0:
        return np.zeros((0, 3), dtype=np.uint8)

    net_fn = render_kwargs_test["network_query_fn"]
    target_net = render_kwargs_test.get("network_fine") or render_kwargs_test["network_fn"]
    dev = device
    if dev is None:
        unwrapped = _unwrap_compiled(target_net)
        params = list(unwrapped.parameters()) if isinstance(unwrapped, nn.Module) else []
        dev = params[0].device if params else torch.device("cpu")

    use_vd = bool(render_kwargs_test.get("use_viewdirs", False))

    # Compute unit vertex normals in strict float32
    tris = None
    if triangles is not None and len(triangles) > 0:
        tris = np.asarray(triangles, dtype=np.int32).reshape(-1, 3)
        v0, v1, v2 = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
        fnorm = np.cross(v1 - v0, v2 - v0).astype(np.float32)
        vn = np.zeros_like(verts, dtype=np.float32)
        np.add.at(vn, tris[:, 0], fnorm)
        np.add.at(vn, tris[:, 1], fnorm)
        np.add.at(vn, tris[:, 2], fnorm)
        lens = np.linalg.norm(vn, axis=-1, keepdims=True).astype(np.float32)
        vn = np.where(lens > 1e-8, vn / np.maximum(lens, np.float32(1e-8)), np.array([[0.0, 0.0, 1.0]], dtype=np.float32)).astype(np.float32)
    else:
        v_center = verts.mean(axis=0, keepdims=True).astype(np.float32)
        rad = (verts - v_center).astype(np.float32)
        lens = np.linalg.norm(rad, axis=-1, keepdims=True).astype(np.float32)
        vn = np.where(lens > 1e-8, rad / np.maximum(lens, np.float32(1e-8)), np.array([[0.0, 0.0, 1.0]], dtype=np.float32)).astype(np.float32)

    # Resolve ray-march step h in float32
    h_raw = None
    if bound is not None and N is not None and int(N) > 0:
        if isinstance(bound, (tuple, list, np.ndarray)):
            b_val = float(np.max(np.abs(np.asarray(bound, dtype=np.float32))))
        elif isinstance(bound, str) and bound.strip().lower() == "auto":
            b_val = 1.0 if render_kwargs_test.get("ndc", False) else 1.2
        else:
            b_val = float(bound)
        h_raw = (2.0 * b_val) / float(N)
    elif tris is not None and len(tris) > 0:
        st = tris[:: max(1, len(tris) // 50000)]
        edges = np.concatenate([
            np.linalg.norm(verts[st[:, 1]] - verts[st[:, 0]], axis=-1),
            np.linalg.norm(verts[st[:, 2]] - verts[st[:, 1]], axis=-1),
            np.linalg.norm(verts[st[:, 0]] - verts[st[:, 2]], axis=-1),
        ])
        pe = edges[edges > 1e-9]
        h_raw = float(np.median(pe)) if pe.size > 0 else 0.01
    else:
        ext = float(np.max(verts.max(axis=0) - verts.min(axis=0))) if len(verts) > 1 else 1.0
        h_raw = 0.01 * max(ext, 0.1)
    h = np.float32(np.clip(h_raw, 1e-4, 0.05))

    def _query_points_flat(pts_np: np.ndarray, vd_np: np.ndarray | None) -> np.ndarray:
        pts_t = torch.from_numpy(np.ascontiguousarray(pts_np, dtype=np.float32))
        vd_t = torch.from_numpy(np.ascontiguousarray(vd_np, dtype=np.float32)) if (use_vd and vd_np is not None) else None
        outs = []
        step_sz = max(1, int(chunk))
        with torch.inference_mode():
            for i in range(0, len(pts_np), step_sz):
                pb = pts_t[i : i + step_sz, None, :].to(device=dev, dtype=torch.float32)
                vb = vd_t[i : i + step_sz].to(device=dev, dtype=torch.float32) if vd_t is not None else None
                o = net_fn(pb, vb, target_net)
                outs.append(o[:, 0, :].float().cpu().numpy().astype(np.float32))
        return np.concatenate(outs, axis=0)

    # Probe +1.5*h*vn vs -1.5*h*vn on <= 2048 vertices to select inward normal orientation
    n_probe = min(len(verts), 2048)
    probe_idx = np.linspace(0, len(verts) - 1, n_probe, dtype=np.int64)
    p_pos = (verts[probe_idx] + np.float32(1.5) * h * vn[probe_idx]).astype(np.float32)
    probe_pos_raw = _query_points_flat(p_pos, vn[probe_idx] if use_vd else None)

    # Fallback for mock 3-channel queries (no density channel)
    if probe_pos_raw.shape[-1] < 4:
        direct_raw = _query_points_flat(verts, (-vn).astype(np.float32) if use_vd else None)
        colors_f = (1.0 / (1.0 + np.exp(-np.clip(direct_raw[:, :3], -20.0, 20.0)))).astype(np.float32)
        return np.clip(np.round(colors_f * np.float32(255.0)), 0.0, 255.0).astype(np.uint8)

    p_neg = (verts[probe_idx] - np.float32(1.5) * h * vn[probe_idx]).astype(np.float32)
    probe_neg_raw = _query_points_flat(p_neg, (-vn[probe_idx]).astype(np.float32) if use_vd else None)

    mean_pos = float(np.mean(np.maximum(probe_pos_raw[:, 3], 0.0)))
    mean_neg = float(np.mean(np.maximum(probe_neg_raw[:, 3], 0.0)))
    inward = vn.astype(np.float32) if mean_pos >= mean_neg else (-vn).astype(np.float32)

    # 5-sample volume-composited ray march along inward normal
    offsets = (np.array([-1.0, -0.25, 0.5, 1.25, 2.25], dtype=np.float32) * h).astype(np.float32)
    deltas = np.diff(offsets, append=np.float32(offsets[-1] + (offsets[-1] - offsets[-2]))).astype(np.float32)

    v_chunk = max(1, int(chunk) // 5)
    rgb_chunks = []
    with torch.inference_mode():
        for i in range(0, len(verts), v_chunk):
            vc = verts[i : i + v_chunk]
            inc = inward[i : i + v_chunk]
            pts_5 = (vc[:, None, :] + inc[:, None, :] * offsets[None, :, None]).astype(np.float32)
            pb = torch.from_numpy(np.ascontiguousarray(pts_5, dtype=np.float32)).to(device=dev, dtype=torch.float32)
            vb = torch.from_numpy(np.ascontiguousarray(inc, dtype=np.float32)).to(device=dev, dtype=torch.float32) if use_vd else None
            raw_5 = net_fn(pb, vb, target_net).float().cpu().numpy().astype(np.float32)

            rgb_5 = (1.0 / (1.0 + np.exp(-np.clip(raw_5[..., :3], -20.0, 20.0)))).astype(np.float32)
            sig_5 = np.maximum(raw_5[..., 3], 0.0).astype(np.float32)
            alpha_5 = (1.0 - np.exp(-sig_5 * deltas[None, :])).astype(np.float32)
            one_minus_a = np.clip(1.0 - alpha_5, 1e-6, 1.0).astype(np.float32)
            T_5 = np.concatenate(
                [np.ones((len(vc), 1), dtype=np.float32), np.cumprod(one_minus_a[:, :-1], axis=-1)],
                axis=-1,
            ).astype(np.float32)
            w_5 = (T_5 * alpha_5).astype(np.float32)
            w_sum = w_5.sum(axis=-1, keepdims=True).astype(np.float32)
            comp_rgb = ((w_5[..., None] * rgb_5).sum(axis=1) / np.maximum(w_sum, np.float32(1e-6))).astype(np.float32)
            best_idx = np.argmax(sig_5, axis=-1)
            fallback_rgb = rgb_5[np.arange(len(vc)), best_idx]
            final_rgb = np.where(w_sum > np.float32(0.05), comp_rgb, fallback_rgb).astype(np.float32)
            rgb_chunks.append(final_rgb)

    colors_f = np.concatenate(rgb_chunks, axis=0)
    return np.clip(np.round(colors_f * np.float32(255.0)), 0.0, 255.0).astype(np.uint8)


def export_colored_glb(
    vertices: np.ndarray,
    triangles: np.ndarray,
    vertex_colors: np.ndarray | None,
    output_path: str,
) -> str:
    """Write a standards-compliant binary little-endian glTF 2.0 (.glb) with POSITION, NORMAL & COLOR_0."""
    verts = np.asarray(vertices, dtype="<f4").reshape(-1, 3)
    tris = np.asarray(triangles, dtype="<u4").reshape(-1, 3)
    n_verts = int(verts.shape[0])
    n_tris = int(tris.shape[0])

    # Normalize vertex colors to float32 VEC3 in [0.0, 1.0] (12 bytes/vert -> 4-byte aligned)
    if vertex_colors is None or len(vertex_colors) != n_verts:
        cols = np.full((n_verts, 3), 0.78, dtype="<f4")
    else:
        vc = np.asarray(vertex_colors)
        if vc.ndim == 2 and vc.shape[1] >= 3:
            vc = vc[:, :3]
        else:
            vc = vc.reshape(n_verts, 3)
        if np.issubdtype(vc.dtype, np.floating) and (vc.size == 0 or float(np.max(vc)) <= 1.0 + 1e-5):
            cols = np.clip(vc.astype("<f4"), 0.0, 1.0)
        else:
            cols = np.clip(vc.astype("<f4") / 255.0, 0.0, 1.0)

    # Compute smooth per-vertex normals
    normals = np.zeros((n_verts, 3), dtype="<f4")
    if n_verts > 0 and n_tris > 0:
        v0 = verts[tris[:, 0]]
        v1 = verts[tris[:, 1]]
        v2 = verts[tris[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0)
        np.add.at(normals, tris[:, 0], fn)
        np.add.at(normals, tris[:, 1], fn)
        np.add.at(normals, tris[:, 2], fn)
        nlen = np.linalg.norm(normals, axis=-1, keepdims=True)
        normals = np.where(nlen > 1e-8, normals / np.maximum(nlen, 1e-8), np.array([[0.0, 1.0, 0.0]], dtype="<f4")).astype("<f4")
    elif n_verts > 0:
        normals[:, 1] = 1.0

    # Assemble 4-byte-aligned little-endian binary buffer
    pos_bytes = np.ascontiguousarray(verts, dtype="<f4").tobytes()
    norm_bytes = np.ascontiguousarray(normals, dtype="<f4").tobytes()
    col_bytes = np.ascontiguousarray(cols, dtype="<f4").tobytes()
    idx_bytes = np.ascontiguousarray(tris.reshape(-1), dtype="<u4").tobytes()

    off_pos = 0
    off_norm = off_pos + len(pos_bytes)
    off_col = off_norm + len(norm_bytes)
    off_idx = off_col + len(col_bytes)
    bin_raw = pos_bytes + norm_bytes + col_bytes + idx_bytes
    bin_pad = (-len(bin_raw)) % 4
    bin_chunk = bin_raw + (b"\x00" * bin_pad)

    pos_min = verts.min(axis=0).astype(float).tolist() if n_verts > 0 else [0.0, 0.0, 0.0]
    pos_max = verts.max(axis=0).astype(float).tolist() if n_verts > 0 else [0.0, 0.0, 0.0]
    idx_max = int(tris.max()) if n_tris > 0 else 0

    gltf = {
        "asset": {"version": "2.0", "generator": "annoted_nerf_project"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "NeRFColoredMesh"}],
        "materials": [
            {
                "name": "NeRFVertexColorMaterial",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                    "metallicFactor": 0.0,
                    "roughnessFactor": 0.85,
                },
                "doubleSided": True,
            }
        ],
        "meshes": [
            {
                "name": "NeRFMesh",
                "primitives": [
                    {
                        "attributes": {"POSITION": 0, "NORMAL": 1, "COLOR_0": 2},
                        "indices": 3,
                        "material": 0,
                        "mode": 4,
                    }
                ],
            }
        ],
        "buffers": [{"byteLength": len(bin_raw)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": off_pos, "byteLength": len(pos_bytes), "target": 34962},
            {"buffer": 0, "byteOffset": off_norm, "byteLength": len(norm_bytes), "target": 34962},
            {"buffer": 0, "byteOffset": off_col, "byteLength": len(col_bytes), "target": 34962},
            {"buffer": 0, "byteOffset": off_idx, "byteLength": len(idx_bytes), "target": 34963},
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": n_verts,
                "type": "VEC3",
                "min": pos_min,
                "max": pos_max,
            },
            {
                "bufferView": 1,
                "componentType": 5126,
                "count": n_verts,
                "type": "VEC3",
            },
            {
                "bufferView": 2,
                "componentType": 5126,
                "count": n_verts,
                "type": "VEC3",
            },
            {
                "bufferView": 3,
                "componentType": 5125,
                "count": n_tris * 3,
                "type": "SCALAR",
                "min": [0],
                "max": [idx_max],
            },
        ],
    }

    json_raw = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    json_pad = (-len(json_raw)) % 4
    json_chunk = json_raw + (b" " * json_pad)

    total_len = 12 + 8 + len(json_chunk) + 8 + len(bin_chunk)
    header = struct.pack("<4sII", b"glTF", 2, total_len)
    chunk0_hdr = struct.pack("<II", len(json_chunk), 0x4E4F534A)  # JSON
    chunk1_hdr = struct.pack("<II", len(bin_chunk), 0x004E4942)   # BIN\0

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "wb") as fh:
        fh.write(header)
        fh.write(chunk0_hdr)
        fh.write(json_chunk)
        fh.write(chunk1_hdr)
        fh.write(bin_chunk)
    return output_path


def _write_collada_fallback(vertices: np.ndarray, triangles: np.ndarray, out_path: str, name: str) -> str:
    verts = np.asarray(vertices, dtype=np.float32).reshape(-1, 3)
    tris = np.asarray(triangles, dtype=np.int32).reshape(-1, 3)
    pos_str = " ".join(f"{v:.6f}" for v in verts.reshape(-1))
    idx_str = " ".join(str(int(i)) for i in tris.reshape(-1))
    xml = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">\n'
        '  <library_geometries>\n'
        f'    <geometry id="{name}_mesh" name="{name}">\n'
        '      <mesh>\n'
        f'        <source id="{name}_pos"><float_array id="{name}_pos_arr" count="{verts.size}">{pos_str}</float_array></source>\n'
        f'        <vertices id="{name}_verts"><input semantic="POSITION" source="#{name}_pos"/></vertices>\n'
        f'        <triangles count="{len(tris)}"><input semantic="VERTEX" source="#{name}_verts" offset="0"/><p>{idx_str}</p></triangles>\n'
        '      </mesh>\n'
        f'    </geometry>\n'
        '  </library_geometries>\n'
        '</COLLADA>\n'
    )
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(xml)
    return out_path


def export_3d_mesh_bundle(
    vertices: np.ndarray,
    triangles: np.ndarray,
    vertex_colors_or_out_dir=None,
    out_dir: str | None = None,
    expname: str = "nerf_mesh",
    N: int = 128,
    vertex_colors: np.ndarray | None = None,
) -> dict:
    """Export 3D colored mesh to `.glb` (glTF 2.0 + COLOR_0), `.ply`, `.obj`, and `.dae`.

    Supports both `(verts, tris, vcols, out_dir, ...)` and `(verts, tris, out_dir, ..., vertex_colors=vcols)`.
    """
    if isinstance(vertex_colors_or_out_dir, (str, os.PathLike)):
        resolved_out_dir = os.fspath(vertex_colors_or_out_dir)
        resolved_colors = vertex_colors
    else:
        resolved_colors = vertex_colors if vertex_colors is not None else vertex_colors_or_out_dir
        resolved_out_dir = os.fspath(out_dir) if out_dir is not None else "."

    os.makedirs(resolved_out_dir, exist_ok=True)
    verts = np.asarray(vertices, dtype=np.float32).reshape(-1, 3)
    tris = np.asarray(triangles, dtype=np.int32).reshape(-1, 3)

    glb_path = os.path.join(resolved_out_dir, f"{expname}_{N}.glb")
    ply_path = os.path.join(resolved_out_dir, f"{expname}_{N}.ply")
    obj_path = os.path.join(resolved_out_dir, f"{expname}_{N}.obj")
    dae_path = os.path.join(resolved_out_dir, f"{expname}_{N}.dae")

    export_colored_glb(verts, tris, resolved_colors, glb_path)

    fallback = _SimpleMeshFallback(verts, tris, vertex_colors=resolved_colors)
    fallback.export(obj_path)
    try:
        import trimesh
        if len(verts) > 0 and len(tris) > 0:
            vc_rgba = None
            if fallback.vertex_colors is not None:
                alpha_col = np.full((len(verts), 1), 255, dtype=np.uint8)
                vc_rgba = np.concatenate([fallback.vertex_colors, alpha_col], axis=-1)
            tmesh = trimesh.Trimesh(vertices=verts, faces=tris, vertex_colors=vc_rgba, process=False)
            tmesh.export(ply_path)
        else:
            fallback.export(ply_path)
    except Exception:
        fallback.export(ply_path)

    try:
        import mcubes
        if len(verts) > 0 and len(tris) > 0:
            mcubes.export_mesh(verts, tris, dae_path, expname)
        else:
            _write_collada_fallback(verts, tris, dae_path, expname)
    except Exception:
        _write_collada_fallback(verts, tris, dae_path, expname)

    return {"glb": glb_path, "ply": ply_path, "obj": obj_path, "dae": dae_path}


def _software_rasterize_mesh_frame(
    verts_norm: np.ndarray,
    triangles: np.ndarray,
    camera_pose_c2w: np.ndarray,
    vertex_colors: np.ndarray | None = None,
    width: int = 640,
    height: int = 480,
    yfov: float = float(np.pi / 3.0),
):
    """Vertex-colored Lambertian software triangle rasterizer fallback for CPU/non-EGL runtimes."""
    color = np.full((height, width, 3), 245, dtype=np.uint8)
    depth_img = np.zeros((height, width), dtype=np.float32)
    if len(verts_norm) == 0 or len(triangles) == 0:
        return color, depth_img

    max_tris = 20000
    tri_use = triangles
    if len(tri_use) > max_tris:
        step = max(1, len(tri_use) // max_tris)
        tri_use = tri_use[::step]

    w2c = np.linalg.inv(np.asarray(camera_pose_c2w, dtype=np.float32))
    R = w2c[:3, :3]
    t = w2c[:3, 3]
    verts_cam = (R @ verts_norm.T).T + t[None, :]

    v0 = verts_cam[tri_use[:, 0]]
    v1 = verts_cam[tri_use[:, 1]]
    v2 = verts_cam[tri_use[:, 2]]
    z_mean = (v0[:, 2] + v1[:, 2] + v2[:, 2]) / 3.0
    valid = (v0[:, 2] < -1e-3) & (v1[:, 2] < -1e-3) & (v2[:, 2] < -1e-3)
    if not np.any(valid):
        return color, depth_img

    tri_valid = tri_use[valid]
    v0, v1, v2, z_mean = v0[valid], v1[valid], v2[valid], z_mean[valid]
    normals = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(normals, axis=-1, keepdims=True)
    normals = normals / np.maximum(norms, 1e-8)
    light_dir = np.array([0.0, 0.25, 1.0], dtype=np.float32)
    light_dir /= np.linalg.norm(light_dir)
    shade = np.clip(0.32 + 0.68 * np.abs(np.sum(normals * light_dir[None, :], axis=-1)), 0.2, 1.0)

    tri_rgb = None
    if vertex_colors is not None and len(vertex_colors) == len(verts_norm):
        vc = np.asarray(vertex_colors, dtype=np.float32)[:, :3]
        if vc.size > 0 and float(np.max(vc)) <= 1.0 + 1e-5:
            vc = vc * 255.0
        tri_rgb = (vc[tri_valid[:, 0]] + vc[tri_valid[:, 1]] + vc[tri_valid[:, 2]]) / 3.0

    fy = 0.5 * height / np.tan(0.5 * yfov)
    fx = fy
    cx, cy = 0.5 * width, 0.5 * height

    def _proj(v):
        u = fx * (v[:, 0] / (-v[:, 2])) + cx
        w_ = fy * (-v[:, 1] / (-v[:, 2])) + cy
        return np.stack([u, w_], -1)

    p0, p1, p2 = _proj(v0), _proj(v1), _proj(v2)
    order = np.argsort(z_mean)
    for idx in order:
        pts = np.round(np.stack([p0[idx], p1[idx], p2[idx]], 0)).astype(np.int32)
        if tri_rgb is not None:
            rgb_lit = np.clip(np.round(tri_rgb[idx] * float(shade[idx])), 0, 255).astype(np.int32)
            col_tuple = (int(rgb_lit[0]), int(rgb_lit[1]), int(rgb_lit[2]))
        else:
            c_val = int(round(float(shade[idx]) * 215))
            col_tuple = (c_val, min(255, c_val + 10), min(255, c_val + 22))
        cv2.fillConvexPoly(color, pts, col_tuple)
        cv2.fillConvexPoly(depth_img, pts, float(-z_mean[idx]))

    return color, depth_img


def render_mesh_turntable(
    vertices: np.ndarray,
    triangles: np.ndarray,
    output_mp4_path: str,
    vertex_colors: np.ndarray | None = None,
    N: int | None = None,
    n_frames: int = 120,
    fps: int = 30,
    elevation: float = -30.0,
    radius: float = 1.35,
    width: int = 640,
    height: int = 480,
    show_preview: bool = False,
):
    """Render a 360° 3D mesh turntable MP4 using pyrender (EGL) with software fallback."""
    verts = np.asarray(vertices, dtype=np.float32).reshape(-1, 3)
    tris = np.asarray(triangles, dtype=np.int32).reshape(-1, 3)

    # Auto-normalize vertices to centered unit bounding box [-0.5, 0.5]
    if len(verts) > 0:
        vmin, vmax = verts.min(axis=0), verts.max(axis=0)
        center = 0.5 * (vmin + vmax)
        scale = float(np.max(vmax - vmin))
        norm_verts = (verts - center[None, :]) / max(scale, 1e-6)
    else:
        norm_verts = verts

    parent_dir = os.path.dirname(os.path.abspath(output_mp4_path))
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)

    angles = np.linspace(0.0, 360.0, max(1, int(n_frames)) + 1)[:-1]
    frames = []
    preview_color = None
    preview_depth = None

    def _pose_np(th_deg: float) -> np.ndarray:
        p = pose_spherical(float(th_deg), float(elevation), float(radius))
        return p.detach().cpu().numpy() if torch.is_tensor(p) else np.asarray(p, dtype=np.float32)

    used_pyrender = False
    if len(norm_verts) > 0 and len(tris) > 0:
        try:
            os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
            import trimesh
            import pyrender

            vc_rgba = None
            if vertex_colors is not None and len(vertex_colors) == len(norm_verts):
                vc = np.asarray(vertex_colors)
                if np.issubdtype(vc.dtype, np.floating) and (vc.size == 0 or float(np.max(vc)) <= 1.0 + 1e-5):
                    vc = np.clip(np.round(vc * 255.0), 0.0, 255.0).astype(np.uint8)
                else:
                    vc = np.clip(vc, 0, 255).astype(np.uint8)
                if vc.shape[-1] == 3:
                    vc_rgba = np.concatenate([vc, np.full((len(norm_verts), 1), 255, dtype=np.uint8)], axis=-1)
                else:
                    vc_rgba = vc[:, :4]

            tmesh = trimesh.Trimesh(norm_verts, tris, vertex_colors=vc_rgba, process=False)
            scene = pyrender.Scene(ambient_light=np.array([0.45, 0.45, 0.45, 1.0], dtype=np.float32))
            scene.add(pyrender.Mesh.from_trimesh(tmesh, smooth=False))
            camera = pyrender.PerspectiveCamera(yfov=np.pi / 3.0)
            init_pose = _pose_np(-20.0)
            nc = pyrender.Node(camera=camera, matrix=init_pose)
            scene.add_node(nc)
            light = pyrender.PointLight(color=np.ones(3), intensity=4.0)
            nl = pyrender.Node(light=light, matrix=init_pose)
            scene.add_node(nl)
            dir_light = pyrender.DirectionalLight(color=np.ones(3), intensity=2.5)
            scene.add(dir_light, pose=init_pose)

            renderer = pyrender.OffscreenRenderer(int(width), int(height))
            preview_color, preview_depth = renderer.render(scene)
            for th in angles:
                cam_pose = _pose_np(float(th))
                scene.set_pose(nc, pose=cam_pose)
                scene.set_pose(nl, pose=cam_pose)
                frames.append(renderer.render(scene)[0])
            renderer.delete()
            used_pyrender = True
        except Exception:
            used_pyrender = False

    if not used_pyrender:
        init_pose = _pose_np(-20.0)
        preview_color, preview_depth = _software_rasterize_mesh_frame(
            norm_verts, tris, init_pose, vertex_colors=vertex_colors, width=int(width), height=int(height)
        )
        for th in angles:
            cam_pose = _pose_np(float(th))
            col, _ = _software_rasterize_mesh_frame(
                norm_verts, tris, cam_pose, vertex_colors=vertex_colors, width=int(width), height=int(height)
            )
            frames.append(col)

    frames_arr = np.stack(frames, 0).astype(np.uint8)
    _write_mp4_safe(output_mp4_path, frames_arr, fps=int(fps))

    if show_preview and preview_color is not None:
        plt.figure(figsize=(10, 4))
        plt.subplot(1, 2, 1)
        plt.imshow(preview_color)
        plt.title("3D Colored Mesh Render")
        plt.axis("off")
        plt.subplot(1, 2, 2)
        plt.imshow(preview_depth)
        plt.title("Mesh Depth")
        plt.axis("off")
        plt.show()

    return frames_arr, preview_color, preview_depth


def extract_mesh_from_model(
    model_path_or_kwargs,
    out_dir: str | None = None,
    expname: str | None = None,
    device: torch.device | None = None,
    N: int = 128,
    bound: float | str | tuple[float, float, float] | None = "auto",
    threshold: float | None = None,
    auto_threshold: bool = True,
    max_triangles: int = 200000,
    bake_colors: bool = True,
    render_turntable: bool = True,
    n_frames: int = 60,
    fps: int = 30,
    width: int = 640,
    height: int = 480,
    chunk: int = 1024 * 64,
    show_plots: bool = False,
    bbox_min: tuple[float, float, float] | None = None,
    bbox_max: tuple[float, float, float] | None = None,
    auto_crop: bool = True,
    prune_floaters: bool = True,
) -> dict:
    """End-to-end 3D mesh extraction pipeline from a standalone `*_model.pt` or `render_kwargs_test`."""
    dev = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    scene_meta = None
    if isinstance(model_path_or_kwargs, (str, os.PathLike)):
        model_path = os.fspath(model_path_or_kwargs)
        standalone = load_standalone_model(model_path, dev)
        rk_test = standalone["render_kwargs"]
        scene_meta = standalone
        resolved_expname = expname or standalone.get("expname", "nerf_mesh")
        resolved_out_dir = out_dir or os.path.join(os.path.dirname(os.path.abspath(model_path)), "mesh")
    elif isinstance(model_path_or_kwargs, dict):
        rk_test = model_path_or_kwargs
        resolved_expname = expname or "nerf_mesh"
        _fallback_wd = default_work_dir() if "default_work_dir" in globals() else os.path.expanduser("~/annoted_nerf_results")
        resolved_out_dir = out_dir or os.path.join(str(globals().get("WORK_DIR") or _fallback_wd), "mesh_out")
    else:
        raise TypeError("model_path_or_kwargs must be a standalone .pt path or render_kwargs_test dict.")

    os.makedirs(resolved_out_dir, exist_ok=True)
    if auto_crop and bbox_min is None and bbox_max is None and threshold is None and int(N) >= 32:
        bmin_det, bmax_det = auto_detect_mesh_bounds(
            rk_test,
            search_bound=bound,
            scout_N=min(64, int(N)),
            chunk=chunk,
            device=dev,
            scene_meta=scene_meta,
        )
        bbox_min = tuple(bmin_det.tolist())
        bbox_max = tuple(bmax_det.tolist())

    if bbox_min is not None and bbox_max is not None:
        effective_bound = float(
            0.5 * np.max(np.asarray(bbox_max, dtype=np.float32) - np.asarray(bbox_min, dtype=np.float32))
        )
    elif isinstance(bound, (tuple, list, np.ndarray)):
        effective_bound = float(np.max(np.abs(np.asarray(bound, dtype=np.float32))))
    elif bound is None or (isinstance(bound, str) and bound.strip().lower() == "auto"):
        effective_bound = 1.0 if rk_test.get("ndc", False) else 1.2
    else:
        effective_bound = float(bound)

    verts, tris, vcols = query_density_and_color_grid(
        rk_test,
        N=N,
        bound=bound,
        chunk=chunk,
        threshold=threshold,
        auto_threshold=auto_threshold,
        show_hist=show_plots,
        bbox_min=bbox_min,
        bbox_max=bbox_max,
        device=dev,
    )

    if prune_floaters and len(tris) > 0:
        verts, tris, vcols = prune_mesh_floaters(verts, tris, vertex_colors=vcols)

    if len(tris) > 0 and max_triangles and len(tris) > int(max_triangles):
        verts, tris, vcols = decimate_mesh_vertex_clustering(
            verts, tris, vertex_colors=vcols, target_triangles=int(max_triangles)
        )

    if bake_colors and len(verts) > 0:
        vcols = bake_vertex_colors_from_nerf(
            verts, rk_test, triangles=tris, chunk=chunk, device=dev, bound=effective_bound, N=int(N)
        )

    mesh_files = export_3d_mesh_bundle(
        verts, tris, vcols, resolved_out_dir, expname=resolved_expname, N=int(N)
    )

    turntable_mp4 = None
    if render_turntable:
        turntable_mp4 = os.path.join(resolved_out_dir, f"{resolved_expname}_mesh_turntable.mp4")
        render_mesh_turntable(
            verts,
            tris,
            turntable_mp4,
            vertex_colors=vcols,
            N=int(N),
            n_frames=n_frames,
            fps=fps,
            width=width,
            height=height,
            show_preview=show_plots,
        )

    print(
        f"Extracted 3D mesh ({len(verts):,} verts, {len(tris):,} tris) -> "
        f"GLB: {mesh_files['glb']}"
    )
    return {
        "vertices": verts,
        "triangles": tris,
        "vertex_colors": vcols,
        "mesh_files": mesh_files,
        "turntable_mp4": turntable_mp4,
    }
