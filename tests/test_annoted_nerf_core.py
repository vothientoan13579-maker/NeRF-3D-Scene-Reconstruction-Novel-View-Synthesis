#!/usr/bin/env python3
"""Core unit, geometry, rendering, training, mesh, and legacy checkpoint tests for `annoted_nerf_project`."""

from __future__ import annotations

import inspect
import json
import math
import os
import struct
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("MPLBACKEND", "Agg")

import cv2
import imageio.v2 as imageio
import numpy as np
import psutil
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from annoted_nerf_project import (  # noqa: E402
    checkpoint,
    colmap,
    config,
    datasets,
    media,
    mesh,
    metrics,
    models,
    rays,
    rendering,
    runtime,
    sfm,
    training,
)


NERF_DATASET_ROOT = Path(
    os.environ.get("NERF_DATASET_ROOT", str(Path.home() / "Downloads" / "NeRF_dataset"))
)
LEGACY_MODEL_PATH = Path(
    os.environ.get(
        "NERF_LEGACY_MODEL_PT",
        str(Path.home() / "Downloads" / "legov1_results" / "legov1_gb10_f1" / "legov1_gb10_f1_model.pt"),
    )
)
LEGOV1_V2_MODEL_PT = Path(
    os.environ.get(
        "NERF_LEGOV1_V2_MODEL_PT",
        str(Path.home() / "Downloads" / "legov1_v2_f1" / "legov1_v2_f1" / "legov1_v2_f1_model.pt"),
    )
)


def _make_rgba_test_image(H: int, W: int, color_rgb=(200, 80, 40), radius_frac=0.35) -> np.ndarray:
    yy, xx = np.mgrid[:H, :W]
    cy, cx = H / 2.0, W / 2.0
    r = min(H, W) * radius_frac
    inside = ((yy - cy) ** 2 + (xx - cx) ** 2) <= r ** 2
    img = np.zeros((H, W, 4), dtype=np.uint8)
    img[inside, 0] = color_rgb[0]
    img[inside, 1] = color_rgb[1]
    img[inside, 2] = color_rgb[2]
    img[inside, 3] = 255
    return img


def _make_c2w_orbit(n_views: int = 6, radius: float = 2.5) -> np.ndarray:
    poses = []
    for k in range(n_views):
        theta = 2.0 * math.pi * k / max(1, n_views)
        pos = np.array([radius * math.cos(theta), radius * math.sin(theta), 0.4], dtype=np.float32)
        forward = -pos / np.linalg.norm(pos)
        z_axis = -forward
        up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        x_axis = np.cross(up, z_axis)
        x_axis /= np.linalg.norm(x_axis) + 1e-8
        y_axis = np.cross(z_axis, x_axis)
        c2w = np.eye(4, dtype=np.float32)
        c2w[:3, 0] = x_axis
        c2w[:3, 1] = y_axis
        c2w[:3, 2] = z_axis
        c2w[:3, 3] = pos
        poses.append(c2w)
    return np.stack(poses, axis=0)


class TestAnnotedNeRFCore(unittest.TestCase):
    def test_01_runtime_and_config(self) -> None:
        wd = runtime.default_work_dir(mount_gdrive=False)
        self.assertIn("annoted_nerf_results", wd)
        self.assertNotIn("/Users/", inspect.getsource(runtime.default_work_dir))
        self.assertNotIn("/home/", inspect.getsource(runtime.default_work_dir))

        rt = runtime.detect_hardware()
        for key in ("device", "default_chunk", "default_netchunk", "amp_enabled"):
            self.assertIn(key, rt)

        fake_props = types.SimpleNamespace(
            name="NVIDIA GB10", total_memory=128 * (1024 ** 3), major=12
        )
        with (
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "get_device_properties", return_value=fake_props),
            mock.patch.object(torch.cuda, "is_bf16_supported", return_value=True),
        ):
            rt_gb10 = runtime.detect_hardware()
        self.assertEqual(rt_gb10["default_chunk"], 65536)
        self.assertEqual(rt_gb10["default_netchunk"], 262144)
        self.assertEqual(rt_gb10["amp_dtype"], torch.bfloat16)

        timer = runtime.StepTimer(rt["device"])
        timer.start()
        self.assertGreaterEqual(timer.stop(), 0.0)

        runtime.set_seed(42)
        cfg = config.NeRFConfig()
        required_defaults = {
            "pad_embed_to_16": True,
            "lrate_decay": 250,
            "auto_scale_lrate_decay": True,
            "auto_scene_geometry": False,
            "undistort_images": False,
            "use_occupancy_grid": False,
            "occ_update_interval": 256,
            "occ_thre": 1e-3,
            "opacity_loss_weight": 5e-3,
            "distortion_loss_weight": 2e-4,
            "distortion_warmup_iters": 1000,
            "i_weights": 10000,
            "i_telemetry": 100,
            "max_keep_ckpts": 3,
            "restore_best_on_finish": True,
            "grad_clip_norm": 1.0,
        }
        for k, v in required_defaults.items():
            self.assertEqual(getattr(cfg, k), v)

        with tempfile.TemporaryDirectory() as tmpdir:
            demo_cfg = config.make_demo_config(training_iterations=10, rt_info=rt)
            self.assertEqual(demo_cfg.dataset_type, "synthetic_demo")
            blender_cfg = config.make_blender_config(
                datadir=tmpdir, expname="lego_test", training_iterations=10, rt_info=rt
            )
            self.assertEqual(blender_cfg.dataset_type, "blender")
            llff_cfg = config.make_llff_config(
                datadir=tmpdir, expname="llff_test", factor=2, training_iterations=10, spherify=True, rt_info=rt
            )
            self.assertEqual(llff_cfg.dataset_type, "llff")
            self.assertFalse(llff_cfg.auto_scene_geometry)
            self.assertTrue(llff_cfg.spherify)

            llff_auto_cfg = config.make_llff_config(
                datadir=tmpdir, expname="llff_auto", factor=4, training_iterations=10, spherify="auto", rt_info=rt
            )
            self.assertTrue(llff_auto_cfg.auto_scene_geometry)
            self.assertFalse(llff_auto_cfg.spherify)
            self.assertFalse(llff_auto_cfg.lindisp)
            self.assertFalse(llff_auto_cfg.no_ndc)

            txt_path = os.path.join(tmpdir, "config.txt")
            config.write_nerf_txt_config(txt_path, blender_cfg)
            self.assertTrue(os.path.exists(txt_path))
            parsed = config.load_nerf_txt_config(txt_path)
            self.assertIsInstance(parsed, dict)
            self.assertEqual(str(parsed.get("dataset_type")), "blender")

    def test_02_colmap_sparse_read_write_and_cubic_undistort(self) -> None:
        self.assertIsInstance(sfm._colmap_help_text(), str)
        undist_src = inspect.getsource(media.undistort_image_with_meta)
        self.assertIn("INTER_CUBIC", undist_src)
        self.assertIn("cv2.remap", undist_src)

        R_in = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        qvec = colmap.rotmat2qvec(R_in)
        np.testing.assert_allclose(colmap.qvec2rotmat(qvec), R_in, atol=1e-6)

        cameras = {
            1: colmap.Camera(
                id=1,
                model="SIMPLE_RADIAL",
                width=32,
                height=24,
                params=np.array([40.0, 16.0, 12.0, -0.05], dtype=np.float64),
            )
        }
        images = {
            1: colmap.BaseImage(
                id=1,
                qvec=qvec,
                tvec=np.array([0.1, -0.2, 3.0], dtype=np.float64),
                camera_id=1,
                name="img_000.png",
                xys=np.array([[10.0, 10.0]], dtype=np.float64),
                point3D_ids=np.array([1], dtype=np.int64),
            ),
            2: colmap.BaseImage(
                id=2,
                qvec=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
                tvec=np.array([0.0, 0.0, 2.5], dtype=np.float64),
                camera_id=1,
                name="img_001.png",
                xys=np.array([[12.0, 12.0]], dtype=np.float64),
                point3D_ids=np.array([1], dtype=np.int64),
            ),
        }
        points3d = {
            1: colmap.Point3D(
                id=1,
                xyz=np.array([0.0, 0.0, 0.0], dtype=np.float64),
                rgb=np.array([255, 128, 64], dtype=np.uint8),
                error=0.25,
                image_ids=np.array([1, 2], dtype=np.int32),
                point2D_idxs=np.array([0, 0], dtype=np.int32),
            )
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            bin_dir = os.path.join(tmpdir, "sparse_bin")
            txt_dir = os.path.join(tmpdir, "sparse_txt")
            colmap.write_colmap_model(cameras, images, points3d, bin_dir, ext=".bin")
            colmap.write_colmap_model(cameras, images, points3d, txt_dir, ext=".txt")

            cam_b, img_b, pts_b = colmap._read_colmap_sparse(bin_dir, include_points=True)
            cam_t, img_t, pts_t = colmap._read_colmap_sparse(txt_dir, include_points=True)
            self.assertEqual((len(cam_b), len(img_b), len(pts_b)), (1, 2, 1))
            self.assertEqual((len(cam_t), len(img_t), len(pts_t)), (1, 2, 1))
            np.testing.assert_allclose(cam_b[1].params, cam_t[1].params, atol=1e-5)
            np.testing.assert_allclose(pts_b[1].xyz, pts_t[1].xyz, atol=1e-5)

            poses_out = os.path.join(tmpdir, "poses_bounds.npy")
            colmap.convert_sparse_to_poses_bounds(bin_dir, poses_out)
            self.assertEqual(np.load(poses_out).shape, (2, 17))

            rgb = np.full((24, 32, 3), 0.5, dtype=np.float32)
            K_i = np.array([[40.0, 0.0, 16.0], [0.0, 40.0, 12.0], [0.0, 0.0, 1.0]], dtype=np.float32)
            cam_meta = {
                "model": "SIMPLE_RADIAL",
                "params": [40.0, 16.0, 12.0, -0.05],
                "width": 32,
                "height": 24,
            }
            undist_img, new_K = media.undistort_image_with_meta(rgb, K_i, cam_meta)
            self.assertEqual(undist_img.shape, rgb.shape)
            self.assertEqual(new_K.shape, (3, 3))

    def test_03_loaders_rgba_blender_llff_demo_and_auto_geometry(self) -> None:
        rt = runtime.detect_hardware()

        with tempfile.TemporaryDirectory() as tmpdir:
            rgba_path = os.path.join(tmpdir, "rgba.png")
            Image.fromarray(_make_rgba_test_image(24, 24, color_rgb=(200, 100, 50)), mode="RGBA").save(rgba_path)

            rgb_black, alpha = media.load_image_calibration_aware(rgba_path, white_bkgd=False, return_alpha=True)
            self.assertEqual(rgb_black.shape, (24, 24, 3))
            self.assertEqual(alpha.shape, (24, 24, 1))
            np.testing.assert_allclose(rgb_black[0, 0], [0.0, 0.0, 0.0], atol=1e-5)
            self.assertAlmostEqual(float(alpha[0, 0, 0]), 0.0, places=5)

            rgb_white, alpha_w = media.load_image_calibration_aware(rgba_path, white_bkgd=True, return_alpha=True)
            np.testing.assert_allclose(rgb_white[0, 0], [1.0, 1.0, 1.0], atol=1e-5)
            self.assertAlmostEqual(float(alpha_w[0, 0, 0]), 0.0, places=5)

            blender_dir = os.path.join(tmpdir, "blender_lego")
            os.makedirs(blender_dir, exist_ok=True)
            c2ws = _make_c2w_orbit(8, radius=3.0)
            for split_idx, split in enumerate(["train", "val", "test"]):
                split_dir = os.path.join(blender_dir, split)
                os.makedirs(split_dir, exist_ok=True)
                frames = []
                n_split = 2 if split == "train" else 1
                for j in range(n_split):
                    fname = f"r_{j}.png"
                    Image.fromarray(_make_rgba_test_image(16, 16), mode="RGBA").save(os.path.join(split_dir, fname))
                    frames.append(
                        {
                            "file_path": f"./{split}/r_{j}",
                            "transform_matrix": c2ws[(split_idx + j) % len(c2ws)].tolist(),
                        }
                    )
                with open(os.path.join(blender_dir, f"transforms_{split}.json"), "w") as f:
                    json.dump({"camera_angle_x": 0.8, "frames": frames}, f)

            b_cfg = config.make_blender_config(datadir=blender_dir, expname="b_test", training_iterations=5, rt_info=rt)
            b_cfg.white_bkgd = False
            b_data = datasets.load_dataset(b_cfg, orbit_elevations_deg=(-10.0, 10.0), orbit_azimuths=4, runtime_info=rt)
            self.assertIsNotNone(b_data["alphas"])
            np.testing.assert_allclose(b_data["images"][0, 0, 0], [0.0, 0.0, 0.0], atol=1e-5)

            b_cfg.white_bkgd = True
            b_data_w = datasets.load_dataset(b_cfg, orbit_elevations_deg=(0.0,), orbit_azimuths=4, runtime_info=rt)
            np.testing.assert_allclose(b_data_w["images"][0, 0, 0], [1.0, 1.0, 1.0], atol=1e-5)

            llff_dir = os.path.join(tmpdir, "llff_scene")
            img_dir = os.path.join(llff_dir, "images")
            os.makedirs(img_dir, exist_ok=True)
            n_llff = 8
            pb_arr = np.zeros((n_llff, 17), dtype=np.float32)
            for k in range(n_llff):
                Image.fromarray(_make_rgba_test_image(16, 20), mode="RGBA").save(os.path.join(img_dir, f"frame_{k:03d}.png"))
                pose34 = c2ws[k % len(c2ws), :3, :4]
                pose_hwf = np.concatenate([pose34, np.array([[16.0], [20.0], [25.0]], dtype=np.float32)], axis=1)
                pb_arr[k, :15] = pose_hwf.reshape(-1)
                pb_arr[k, 15] = 0.5
                pb_arr[k, 16] = 4.0
            np.save(os.path.join(llff_dir, "poses_bounds.npy"), pb_arr)

            l_cfg = config.make_llff_config(
                datadir=llff_dir, expname="l_test", factor=1, training_iterations=5, spherify=False, rt_info=rt
            )
            l_cfg.path_zflat = True
            l_data = datasets.load_dataset(l_cfg, orbit_elevations_deg=(0.0,), orbit_azimuths=4, runtime_info=rt)
            self.assertEqual(l_data["images"].shape, (n_llff, 16, 20, 3))
            self.assertEqual(l_data["alphas"].shape, (n_llff, 16, 20, 1))

            ff_poses = np.zeros((9, 3, 5), dtype=np.float32)
            for idx_p, (px, py) in enumerate([(x, y) for x in (-0.3, 0.0, 0.3) for y in (-0.2, 0.0, 0.2)]):
                ff_poses[idx_p, :3, :3] = np.eye(3, dtype=np.float32)
                ff_poses[idx_p, :3, 3] = [px, py, 0.0]
                ff_poses[idx_p, :, 4] = [16.0, 20.0, 40.0]
            g_ff = datasets.detect_scene_geometry_mode(ff_poses)
            self.assertEqual(g_ff["mode"], "forward_ndc")
            self.assertFalse(g_ff["no_ndc"])
            self.assertFalse(g_ff["spherify"])

            arc_poses = []
            for th in np.linspace(-0.75 * np.pi, 0.75 * np.pi, 10):
                pos = np.array([2.5 * math.cos(th), 2.5 * math.sin(th), 0.3], dtype=np.float32)
                fwd = -pos / np.linalg.norm(pos)
                z_ax = -fwd
                x_ax = np.cross([0.0, 0.0, 1.0], z_ax)
                x_ax /= np.linalg.norm(x_ax) + 1e-8
                y_ax = np.cross(z_ax, x_ax)
                p35 = np.zeros((3, 5), dtype=np.float32)
                p35[:3, 0], p35[:3, 1], p35[:3, 2], p35[:3, 3] = x_ax, y_ax, z_ax, pos
                p35[:, 4] = [16.0, 20.0, 25.0]
                arc_poses.append(p35)
            g_arc = datasets.detect_scene_geometry_mode(np.stack(arc_poses, axis=0))
            self.assertEqual(g_arc["mode"], "wide_arc_world")
            self.assertTrue(g_arc["no_ndc"])
            self.assertFalse(g_arc["spherify"])

            l_auto_cfg = config.make_llff_config(
                datadir=llff_dir, expname="l_auto", factor=1, training_iterations=5, spherify="auto", rt_info=rt
            )
            l_auto_data = datasets.load_dataset(l_auto_cfg, orbit_elevations_deg=(0.0,), orbit_azimuths=4, runtime_info=rt)
            self.assertEqual(l_auto_data["scene_geometry_mode"], "360_orbit")
            self.assertTrue(l_auto_data["is_360_scene"])
            self.assertTrue(l_auto_cfg.spherify)
            self.assertTrue(l_auto_cfg.no_ndc)

            vid_path = os.path.join(tmpdir, "seq.mp4")
            media.create_video_from_images(img_dir, vid_path, fps=10)
            self.assertGreater(media.count_video_frames(vid_path), 0)
            ext_dir = os.path.join(tmpdir, "extracted")
            media.extract_video_frames(vid_path, ext_dir, target_count=3)
            self.assertGreaterEqual(len(os.listdir(ext_dir)), 1)
            media.minify_images_python(llff_dir, factor=2)
            self.assertTrue(os.path.isdir(os.path.join(llff_dir, "images_2")))

    def test_04_embeddings_occupancy_pose_appearance_and_metrics(self) -> None:
        emb_pad, ch_pad = models.get_embedder(10, i=0, pad_to=16)
        self.assertEqual(ch_pad, 64)
        emb_v_pad, ch_v_pad = models.get_embedder(4, i=0, pad_to=16)
        self.assertEqual(ch_v_pad, 32)
        _, ch_leg = models.get_embedder(10, i=0, pad_to=1)
        self.assertEqual(ch_leg, 63)

        pts = torch.rand(12, 3) * 2.0 - 1.0
        out_pad = emb_pad(pts)
        self.assertEqual(out_pad.shape, (12, 64))
        self.assertEqual(float(out_pad[:, 63].abs().max().item()), 0.0)

        hash_emb, hash_ch = models.get_embedder(10, i=1, pad_to=16, bound=2.0)
        self.assertEqual(hash_ch % 16, 0)
        pts_req = pts.clone().requires_grad_(True)
        h_out = hash_emb(pts_req)
        self.assertEqual(h_out.shape, (12, hash_ch))
        h_out.sum().backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in hash_emb.parameters()))

        far_pts = torch.tensor([[0.5, 0.0, 0.0], [10.0, 0.0, 0.0]], dtype=torch.float32)
        self.assertLessEqual(float(rays.contract_coords(far_pts).abs().max().item()), 2.0 + 1e-5)

        pose_ref = models.PoseResidualSE3(num_poses=4)
        base_poses = torch.eye(4, dtype=torch.float32)[None].repeat(4, 1, 1)[:, :3, :4]
        refined = pose_ref(base_poses, torch.arange(4))
        torch.testing.assert_close(refined, base_poses, atol=1e-6, rtol=1e-6)
        (refined ** 2).sum().backward()
        self.assertTrue(any(p.grad is not None for p in pose_ref.parameters()))

        torch.manual_seed(2)
        res = 16
        bound = 1.5
        occ = models.OccupancyGrid(resolution=res, bound=bound, density_thresh=1e-3)
        self.assertFalse(occ.is_active)
        voxel_size = (2.0 * bound) / res
        spike_center = torch.tensor([-bound + 8.5 * voxel_size] * 3, dtype=torch.float32)

        def _spike(pts_in: torch.Tensor) -> torch.Tensor:
            d = torch.abs(pts_in - spike_center).max(dim=-1).values
            return torch.where(d < 0.45 * voxel_size, torch.full_like(d, 5.0), torch.zeros_like(d))

        occ.update(_spike, coarse_stride=1)
        self.assertTrue(occ.is_active)
        oob_pts = torch.tensor([[3.0, 0.0, 0.0], [-4.5, 2.0, 1.0], [0.0, 0.0, -2.5]], dtype=torch.float32)
        self.assertTrue(bool(occ.query(oob_pts).all()))
        nbr_pt = torch.tensor([[-bound + 9.5 * voxel_size, -bound + 8.5 * voxel_size, -bound + 8.5 * voxel_size]], dtype=torch.float32)
        self.assertTrue(bool(occ.query(nbr_pt).item()))
        far_in_pt = torch.tensor([[-bound + 1.5 * voxel_size] * 3], dtype=torch.float32)
        self.assertFalse(bool(occ.query(far_in_pt).item()))

        net = models.NeRF(
            D=4, W=64, input_ch=64, output_ch=5, skips=(2,), input_ch_views=32, use_viewdirs=True, input_ch_appear=8
        )
        raw = models.run_network(
            torch.randn(4, 6, 3),
            torch.nn.functional.normalize(torch.randn(4, 3), dim=-1),
            net,
            embed_fn=emb_pad,
            embeddirs_fn=emb_v_pad,
            netchunk=64,
            appear_codes=torch.randn(4, 8),
        )
        self.assertEqual(raw.shape, (4, 6, 4))

        weights = torch.tensor([[0.1, 0.8, 0.1, 0.0], [0.25, 0.25, 0.25, 0.25]], dtype=torch.float32)
        z_vals = torch.linspace(0.5, 2.5, 4)[None].repeat(2, 1)
        self.assertGreater(float(rendering.compute_distortion_loss(weights, z_vals).item()), 0.0)

        img1 = torch.rand(24, 24, 3)
        self.assertGreater(float(metrics.compute_ssim(img1, img1)), 0.99)
        self.assertLess(float(metrics.compute_lpips_metric(img1, img1)), 1e-4)
        if torch.backends.mps.is_available():
            mps_dev = torch.device("mps")
            self.assertGreater(float(metrics.compute_ssim(img1.to(mps_dev), img1.to(mps_dev))), 0.99)
            bins = torch.linspace(0.0, 2.0, 9, device=mps_dev)[None].repeat(4, 1)
            wts = torch.ones((4, 8), device=mps_dev)
            self.assertEqual(rendering.sample_pdf(bins, wts, 6, det=True).device.type, "mps")

    def test_05_train_nerf_timing_ram_guard_and_mesh_ops(self) -> None:
        tn_src = inspect.getsource(training.train_nerf)
        self.assertIn("occ_update_interval", tn_src)
        self.assertIn("auto_scale_lrate_decay", tn_src)
        self.assertIn("distortion_warmup_iters", tn_src)
        self.assertGreater(tn_src.find("_update_occ_grid_step(i)"), tn_src.find("step_timer.stop()"))

        rt = runtime.detect_hardware()
        dev = torch.device("cpu")
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = config.make_demo_config(training_iterations=8, rt_info=rt)
            cfg.basedir = tmpdir
            cfg.expname = "core_e2e"
            cfg.N_samples = 8
            cfg.N_importance = 8
            cfg.N_rand = 32
            cfg.chunk = 512
            cfg.netchunk = 1024
            cfg.i_print = 4
            cfg.i_img = 4
            cfg.i_telemetry = 4
            cfg.i_weights = 4
            cfg.max_keep_ckpts = 2
            cfg.restore_best_on_finish = True
            cfg.use_occupancy_grid = True
            cfg.occ_warmup_iters = 2
            cfg.occ_update_interval = 4
            cfg.occ_bound = 2.0
            cfg.occ_resolution = 16
            cfg.occ_thre = 5e-3
            cfg.use_appearance_embed = True
            cfg.appearance_dim = 8
            cfg.refine_poses = True
            cfg.opacity_loss_weight = 0.05
            cfg.distortion_loss_weight = 0.01
            cfg.lr_warmup_steps = 3
            cfg.use_compile = False
            cfg.use_amp = False
            cfg.keep_rays_on_gpu = False
            cfg.white_bkgd = False

            data = datasets.load_dataset(cfg, orbit_elevations_deg=(-10.0, 10.0), orbit_azimuths=4, runtime_info=rt)
            H_small, W_small = 16, 16
            n_img = data["images"].shape[0]
            data["images"] = np.stack(
                [cv2.resize(im, (W_small, H_small), interpolation=cv2.INTER_AREA) for im in data["images"]],
                axis=0,
            ).astype(np.float32)
            alphas_small = np.ones((n_img, H_small, W_small, 1), dtype=np.float32)
            alphas_small[:, :3, :3, 0] = 0.0
            data["images"][:, :3, :3, :] = 0.0
            scale = H_small / float(data["hwf"][0])
            focal_small = float(data["hwf"][2]) * scale
            K_small = np.array(
                [[focal_small, 0.0, W_small * 0.5], [0.0, focal_small, H_small * 0.5], [0.0, 0.0, 1.0]],
                dtype=np.float32,
            )
            data["alphas"] = alphas_small
            data["hwf"] = [H_small, W_small, focal_small]
            data["K"] = K_small
            data["Ks"] = np.broadcast_to(K_small[None], (n_img, 3, 3)).astype(np.float32).copy()

            rays_rgb_t, alphas_t, ray_img_ids_t, _, rays_already_ndc = training._prepare_ray_batches(
                data["images"], data["poses"], data["i_train"],
                H_small, W_small, data["K"], data["Ks"], dev,
                keep_rays_on_gpu=False, ndc=True, alphas=data["alphas"],
            )
            self.assertIsNotNone(rays_rgb_t)
            self.assertIsNotNone(alphas_t)
            self.assertIsNotNone(ray_img_ids_t)
            self.assertTrue(rays_already_ndc)

            fake_vm = types.SimpleNamespace(available=128)
            with mock.patch.object(psutil, "virtual_memory", return_value=fake_vm):
                r_guard, _, _, gpu_guard, _ = training._prepare_ray_batches(
                    data["images"], data["poses"], data["i_train"],
                    H_small, W_small, data["K"], data["Ks"], dev,
                    keep_rays_on_gpu=False, ndc=False, alphas=data["alphas"],
                )
            self.assertIsNone(r_guard)
            self.assertFalse(gpu_guard)

            rk_train, _, _, history = training.train_nerf(cfg, data, dev, rt)
            self.assertEqual(int(history["completed_iterations"]), 8)
            self.assertEqual(rk_train["occupancy_grid"].resolution, 16)

            def _dense_sphere_query(pts_b, viewdirs, network_fn):
                p = pts_b[..., :3]
                r = torch.linalg.vector_norm(p, dim=-1, keepdim=True)
                sigma = torch.clamp(25.0 * (0.9 - r), min=0.0)
                return torch.cat([torch.sigmoid(p * 2.0), sigma], dim=-1)

            dense_sphere_rk = {
                "network_query_fn": _dense_sphere_query,
                "network_fn": torch.nn.Identity(),
                "network_fine": None,
                "use_viewdirs": False,
            }
            dense_v, dense_t, dense_c = mesh.query_density_and_color_grid(
                dense_sphere_rk, N=32, bound="auto", threshold=None, chunk=8192, device=dev
            )
            self.assertGreaterEqual(len(dense_t), 2000)
            _, dec_600_t, _ = mesh.decimate_mesh_vertex_clustering(
                dense_v, dense_t, vertex_colors=dense_c, target_triangles=600
            )
            self.assertGreaterEqual(len(dec_600_t), int(0.65 * 600))
            self.assertLessEqual(len(dec_600_t), int(1.15 * 600))

            stray_v = np.array(
                [[5.0, 5.0, 5.0], [5.1, 5.0, 5.0], [5.0, 5.1, 5.0], [5.0, 5.0, 5.1]],
                dtype=np.float32,
            )
            stray_t = np.array([[0, 1, 2], [0, 1, 3], [1, 2, 3], [0, 2, 3]], dtype=np.int32) + len(dense_v)
            stray_c = np.full((4, 3), 255, dtype=np.uint8)
            pruned_v, pruned_t, pruned_c = mesh.prune_mesh_floaters(
                np.concatenate([dense_v, stray_v], axis=0),
                np.concatenate([dense_t, stray_t], axis=0),
                vertex_colors=np.concatenate([dense_c, stray_c], axis=0),
            )
            self.assertEqual(len(pruned_t), len(dense_t))
            self.assertEqual(len(pruned_v), len(dense_v))
            self.assertEqual(len(pruned_c), len(dense_v))

    @unittest.skipUnless(
        all((NERF_DATASET_ROOT / d / "poses_bounds.npy").exists() for d in ("legov1", "vasedeck", "moose_new_v1", "pinecone")),
        f"Optional real datasets not present under {NERF_DATASET_ROOT}",
    )
    def test_06_real_datasets_detect_scene_geometry_mode(self) -> None:
        expected = {
            "legov1": ("360_orbit", True, True, True),
            "vasedeck": ("360_orbit", True, True, True),
            "moose_new_v1": ("360_orbit", True, True, True),
            "pinecone": ("wide_arc_world", False, True, False),
        }
        for ds_name, (exp_mode, exp_sph, exp_nondc, exp_360) in expected.items():
            arr = np.load(NERF_DATASET_ROOT / ds_name / "poses_bounds.npy")
            poses = arr[:, :-2].reshape([-1, 3, 5]).transpose([1, 2, 0])
            bds = arr[:, -2:].transpose([1, 0])
            poses = np.concatenate([poses[:, 1:2, :], -poses[:, 0:1, :], poses[:, 2:, :]], axis=1)
            poses = np.moveaxis(poses, -1, 0).astype(np.float32)
            bds = np.moveaxis(bds, -1, 0).astype(np.float32)
            sc = 1.0 / (max(float(bds.min()), 1e-6) * 0.75)
            poses[:, :3, 3] *= sc
            bds *= sc
            g = datasets.detect_scene_geometry_mode(poses, bds)
            self.assertEqual(g["mode"], exp_mode)
            self.assertIs(bool(g["spherify"]), exp_sph)
            self.assertIs(bool(g["no_ndc"]), exp_nondc)
            self.assertIs(bool(g["is_360"]), exp_360)

    @unittest.skipUnless(LEGACY_MODEL_PATH.exists(), f"Optional legacy model missing: {LEGACY_MODEL_PATH}")
    def test_07_legacy_legov1_model_pt_load_and_render(self) -> None:
        dev = torch.device("cpu")
        standalone = checkpoint.load_standalone_model(str(LEGACY_MODEL_PATH), dev, chunk=1024, netchunk=4096)
        self.assertEqual(standalone["expname"], "legov1_gb10_f1")
        self.assertEqual(int(standalone["global_step"]), 100000)
        rk = standalone["render_kwargs"]
        self.assertEqual(int(rk["network_fn"].pts_linears[0].weight.shape[1]), 63)

        H, W, _ = standalone["hwf"]
        scale = 32.0 / float(H)
        K_small = standalone["K"].copy()
        K_small[0, 0] *= scale
        K_small[1, 1] *= scale
        K_small[0, 2] *= scale
        K_small[1, 2] *= scale
        pose0 = torch.as_tensor(standalone["render_poses"][0], dtype=torch.float32, device=dev)
        with torch.inference_mode():
            rgb, _, _, _ = rendering.render(32, 32, K_small, chunk=1024, c2w=pose0, **rk)
        self.assertEqual(tuple(rgb.shape), (32, 32, 3))
        self.assertTrue(torch.isfinite(rgb).all().item())
        self.assertGreater(float(rgb.std().item()), 1e-4)

    @unittest.skipUnless(LEGOV1_V2_MODEL_PT.exists(), f"Optional checkpoint missing: {LEGOV1_V2_MODEL_PT}")
    def test_08_real_legov1_v2_mesh_extraction(self) -> None:
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        mesh_dev = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
        with tempfile.TemporaryDirectory() as tmpdir:
            res = mesh.extract_mesh_from_model(
                str(LEGOV1_V2_MODEL_PT),
                out_dir=tmpdir,
                device=mesh_dev,
                N=128,
                bound="auto",
                auto_crop=True,
                prune_floaters=True,
                n_frames=8,
                show_plots=False,
            )
            verts = np.asarray(res["vertices"], dtype=np.float32)
            tris = np.asarray(res["triangles"], dtype=np.int32)
            vcols = np.asarray(res["vertex_colors"])
            self.assertGreaterEqual(len(tris), 100000)

            e0 = np.concatenate([tris[:, 0], tris[:, 1], tris[:, 2]])
            e1 = np.concatenate([tris[:, 1], tris[:, 2], tris[:, 0]])
            adj = coo_matrix((np.ones(len(e0), dtype=np.int8), (e0, e1)), shape=(len(verts), len(verts)))
            _, v_labels = connected_components(adj, directed=False)
            self.assertLessEqual(len(np.unique(v_labels[tris[:, 0]])), 5)
            self.assertTrue((verts.min(axis=0) >= -0.5).all())
            self.assertTrue((verts.max(axis=0) <= 0.5).all())
            self.assertGreaterEqual(float(np.percentile(vcols[:, 0], 90)), 190.0)
            self.assertGreaterEqual(float(np.percentile(vcols[:, 1], 90)), 160.0)

            raw_glb = Path(res["mesh_files"]["glb"]).read_bytes()
            magic, version, total_len = struct.unpack_from("<4sII", raw_glb, 0)
            self.assertEqual((magic, version, total_len), (b"glTF", 2, len(raw_glb)))
            j_len, _ = struct.unpack_from("<I4s", raw_glb, 12)
            self.assertIn('"COLOR_0"', raw_glb[20 : 20 + j_len].decode("utf-8"))

            rdr = imageio.get_reader(res["turntable_mp4"])
            frame0 = rdr.get_data(0)
            rdr.close()
            self.assertGreater(float((frame0.min(axis=-1) < 235).mean()), 0.10)

    def test_09_rgba_balanced_rays_masked_disparity_and_notebook_valid(self) -> None:
        rt = runtime.detect_hardware()
        dev = torch.device("cpu")
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)

            # 1. Config round-trip for RGBA & disparity-masking fields
            cfg = config.NeRFConfig(
                expname="rgba_test",
                basedir=str(tmp / "logs"),
                datadir=str(tmp / "data"),
                premultiply_alpha=True,
                balance_fg_bg_rays=True,
                fg_alpha_threshold=0.6,
                bad_bg_img_ids="17-19,21",
                disp_opacity_threshold=0.5,
            )
            self.assertEqual(cfg.bad_bg_img_ids, (17, 18, 19, 21))
            cfg_rebuilt = config.NeRFConfig.from_dict(cfg.to_dict())
            self.assertEqual(cfg_rebuilt.bad_bg_img_ids, (17, 18, 19, 21))
            self.assertTrue(cfg_rebuilt.premultiply_alpha)
            self.assertTrue(cfg_rebuilt.balance_fg_bg_rays)
            self.assertAlmostEqual(cfg_rebuilt.fg_alpha_threshold, 0.6)
            self.assertAlmostEqual(cfg_rebuilt.disp_opacity_threshold, 0.5)

            txt_path = tmp / "rgba.txt"
            config.write_nerf_txt_config(
                txt_path,
                cfg,
                bad_bg_img_ids="17-19,21",
            )
            loaded_txt = config.load_nerf_txt_config(txt_path, rt_info=rt, as_dataclass=True)
            self.assertTrue(loaded_txt.premultiply_alpha)
            self.assertTrue(loaded_txt.balance_fg_bg_rays)
            self.assertAlmostEqual(loaded_txt.fg_alpha_threshold, 0.6)
            self.assertEqual(loaded_txt.bad_bg_img_ids, (17, 18, 19, 21))
            self.assertAlmostEqual(loaded_txt.disp_opacity_threshold, 0.5)

            # 2. Balanced foreground/background ray sampling with bad-image background exclusion
            H_b, W_b = 8, 8
            imgs_b = np.ones((3, H_b, W_b, 3), dtype=np.float32) * 0.5
            alphas_b = np.zeros((3, H_b, W_b, 1), dtype=np.float32)
            alphas_b[:, :2, :5, 0] = 1.0  # 10 foreground rays per image (30 total)
            poses_b = _make_c2w_orbit(3)[:, :3, :4]
            K_b = np.array([[10.0, 0.0, 4.0], [0.0, 10.0, 4.0], [0.0, 0.0, 1.0]], dtype=np.float32)
            rays_t, alphas_t, ids_t, _, _ = training._prepare_ray_batches(
                imgs_b,
                poses_b,
                np.array([0, 1, 2]),
                H_b,
                W_b,
                K_b,
                None,
                dev,
                keep_rays_on_gpu=False,
                ndc=False,
                alphas=alphas_b,
                balance_fg_bg_rays=True,
                fg_alpha_threshold=0.5,
                bad_bg_img_ids=(1,),
            )
            self.assertIsNotNone(rays_t)
            n_fg = int((alphas_t[:, 0] > 0.5).sum().item())
            n_bg = int((alphas_t[:, 0] <= 0.5).sum().item())
            self.assertEqual(n_fg, 30)
            self.assertEqual(n_bg, 30)
            self.assertEqual(int(((ids_t == 1) & (alphas_t[:, 0] <= 0.5)).sum().item()), 0)
            self.assertGreater(int(((ids_t == 1) & (alphas_t[:, 0] > 0.5)).sum().item()), 0)

            # 3. load_dataset premultiply_alpha=True zeroes RGB on transparent pixels when white_bkgd=False
            bl_dir = tmp / "blender_rgba"
            bl_dir.mkdir(parents=True, exist_ok=True)
            rgba = np.zeros((16, 16, 4), dtype=np.uint8)
            rgba[..., :3] = [200, 100, 50]
            rgba[4:12, 4:12, 3] = 255
            Image.fromarray(rgba, mode="RGBA").save(bl_dir / "r_0.png")
            c2w_0 = _make_c2w_orbit(1)[0].tolist()
            tf_data = {
                "camera_angle_x": 0.8,
                "frames": [{"file_path": "./r_0", "transform_matrix": c2w_0}] * 4,
            }
            for split_name in ("train", "val", "test"):
                (bl_dir / f"transforms_{split_name}.json").write_text(json.dumps(tf_data), encoding="utf-8")

            bl_cfg_raw = config.make_blender_config(
                str(bl_dir), white_bkgd=False, testskip=1, premultiply_alpha=False, rt_info=rt
            )
            bl_data_raw = datasets.load_dataset(bl_cfg_raw, orbit_elevations_deg=(0.0,), orbit_azimuths=4, runtime_info=rt)
            self.assertGreater(float(bl_data_raw["images"][0, 0, 0].max()), 0.1)

            bl_cfg_pre = config.make_blender_config(
                str(bl_dir), white_bkgd=False, testskip=1, premultiply_alpha=True, rt_info=rt
            )
            bl_data_pre = datasets.load_dataset(bl_cfg_pre, orbit_elevations_deg=(0.0,), orbit_azimuths=4, runtime_info=rt)
            self.assertAlmostEqual(float(bl_data_pre["images"][0, 0, 0].max()), 0.0, places=5)
            self.assertGreater(float(bl_data_pre["images"][0, 8, 8].max()), 0.1)

            # 4. Opacity-masked disparity in rendering.render + standalone .pt round-trip & legacy fallback
            def _halfspace_query(pts_b, viewdirs, network_fn):
                sigma = torch.where(pts_b[..., 0:1] < 0.0, torch.full_like(pts_b[..., 0:1], 20.0), torch.zeros_like(pts_b[..., 0:1]))
                rgb = torch.full((*pts_b.shape[:-1], 3), 0.7, dtype=pts_b.dtype, device=pts_b.device)
                return torch.cat([rgb, sigma], dim=-1)

            ro = torch.tensor([[[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]], dtype=torch.float32)
            rd = torch.tensor([[[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]]], dtype=torch.float32)
            K_r = np.array([[10.0, 0.0, 1.0], [0.0, 10.0, 0.5], [0.0, 0.0, 1.0]], dtype=np.float32)
            _, disp_unmasked, acc_out, _ = rendering.render(
                1, 2, K_r, chunk=64, rays=(ro, rd), ndc=False, near=0.5, far=1.5,
                N_samples=8, N_importance=0, network_query_fn=_halfspace_query,
                network_fn=torch.nn.Identity(), use_viewdirs=False, disp_opacity_threshold=0.0,
            )
            _, disp_masked, _, _ = rendering.render(
                1, 2, K_r, chunk=64, rays=(ro, rd), ndc=False, near=0.5, far=1.5,
                N_samples=8, N_importance=0, network_query_fn=_halfspace_query,
                network_fn=torch.nn.Identity(), use_viewdirs=False, disp_opacity_threshold=0.5,
            )
            self.assertGreater(float(acc_out[0, 0].item()), 0.5)
            self.assertLessEqual(float(acc_out[0, 1].item()), 0.5)
            self.assertAlmostEqual(float(disp_masked[0, 0].item()), float(disp_unmasked[0, 0].item()), places=5)
            self.assertEqual(float(disp_masked[0, 1].item()), 0.0)

            ckpt_cfg = config.make_demo_config(training_iterations=2, rt_info=rt, disp_opacity_threshold=0.5)
            ckpt_cfg.basedir = str(tmp / "ckpt_logs")
            ckpt_cfg.expname = "disp_rt"
            ckpt_cfg.N_samples = 8
            ckpt_cfg.N_importance = 8
            ckpt_cfg.no_reload = True
            _, rk_test, _, _, _ = checkpoint.create_nerf(ckpt_cfg, dev)
            self.assertAlmostEqual(rk_test["disp_opacity_threshold"], 0.5)
            pt_out = tmp / "disp_rt_model.pt"
            checkpoint.export_standalone_model(ckpt_cfg, bl_data_pre, rk_test, 2, output_path=str(pt_out))
            loaded_pt = checkpoint.load_standalone_model(str(pt_out), dev)
            self.assertAlmostEqual(loaded_pt["render_kwargs"]["disp_opacity_threshold"], 0.5)

            legacy_bundle = torch.load(str(pt_out), map_location="cpu", weights_only=False)
            legacy_bundle["model_arch"].pop("disp_opacity_threshold", None)
            legacy_pt = tmp / "legacy_no_disp_thresh.pt"
            torch.save(legacy_bundle, str(legacy_pt))
            loaded_legacy = checkpoint.load_standalone_model(str(legacy_pt), dev)
            self.assertEqual(loaded_legacy["render_kwargs"]["disp_opacity_threshold"], 0.0)

            # 5. Notebooks structural validation under notebooks/
            nb_path = PROJECT_ROOT / "notebooks" / "annotated_nerf.ipynb"
            self.assertTrue(nb_path.is_file())
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
            self.assertGreaterEqual(int(nb.get("nbformat", 0)), 4)
            self.assertEqual(len(nb.get("cells", [])), 77)
            widgets = nb.get("metadata", {}).get("widgets", {}).get("application/vnd.jupyter.widget-state+json", {})
            self.assertIsInstance(widgets.get("state"), dict)
            self.assertGreater(len(widgets["state"]), 0)

            for companion in ("bg_nerf.ipynb", "nerf_bg_tune.ipynb"):
                comp_path = PROJECT_ROOT / "notebooks" / companion
                self.assertTrue(comp_path.is_file(), f"Missing notebook: {comp_path}")
                comp_nb = json.loads(comp_path.read_text(encoding="utf-8"))
                self.assertGreaterEqual(int(comp_nb.get("nbformat", 0)), 4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
