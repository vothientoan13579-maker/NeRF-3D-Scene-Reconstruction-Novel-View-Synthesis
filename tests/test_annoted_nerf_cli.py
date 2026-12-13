#!/usr/bin/env python3
"""End-to-end tests for `annoted_nerf_project` downloads, training, immediate checkpoint inference, and CLI."""

from __future__ import annotations

import io
import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

os.environ.setdefault("MPLBACKEND", "Agg")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import annoted_nerf_project  # noqa: E402
from annoted_nerf_project import cli, pipeline  # noqa: E402


class _FakeHTTPResp:
    def __init__(self, payload: bytes) -> None:
        self._buf = io.BytesIO(payload)
        self.headers = {"Content-Length": str(len(payload))}

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class TestAnnotedNeRFProjectCLI(unittest.TestCase):
    def test_public_imports_and_cli_info(self) -> None:
        for attr in (
            "NeRFConfig",
            "detect_hardware",
            "load_dataset",
            "train_nerf",
            "load_standalone_model",
            "extract_mesh_from_model",
            "run_training_pipeline",
            "run_checkpoint_inference",
            "download_checkpoint",
            "download_dataset_archive",
        ):
            self.assertTrue(hasattr(annoted_nerf_project, attr), f"Missing export: {attr}")
        self.assertEqual(cli.main(["info"]), 0)

    def test_download_helpers_with_mock_http(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            pt_bytes = b"dummy-pt-payload"
            with mock.patch("urllib.request.urlopen", return_value=_FakeHTTPResp(pt_bytes)):
                ckpt = pipeline.download_checkpoint(
                    "https://example.org/models/demo_model.pt",
                    out_dir=tmp / "ckpts",
                )
            self.assertTrue(Path(ckpt).is_file())
            self.assertEqual(Path(ckpt).read_bytes(), pt_bytes)

            zip_buf = io.BytesIO()
            with zipfile.ZipFile(zip_buf, "w") as zf:
                zf.writestr("bundle/scene_model.pt", b"zipped-pt")
            with mock.patch("urllib.request.urlopen", return_value=_FakeHTTPResp(zip_buf.getvalue())):
                ckpt2 = pipeline.download_checkpoint(
                    "https://example.org/models/bundle.zip",
                    out_dir=tmp / "ckpts2",
                )
            self.assertEqual(Path(ckpt2).name, "scene_model.pt")
            self.assertEqual(Path(ckpt2).read_bytes(), b"zipped-pt")

            data_buf = io.BytesIO()
            with zipfile.ZipFile(data_buf, "w") as zf:
                zf.writestr("my_scene/poses_bounds.npy", b"fake-npy")
            with mock.patch("urllib.request.urlopen", return_value=_FakeHTTPResp(data_buf.getvalue())):
                ds_dir = pipeline.download_dataset_archive(
                    out_dir=tmp / "data",
                    url="https://example.org/data/my_scene.zip",
                )
            self.assertTrue((Path(ds_dir) / "my_scene" / "poses_bounds.npy").is_file())

    def test_train_and_immediate_checkpoint_inference_e2e(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            work_dir = Path(tmpdir) / "work"
            train_res = pipeline.run_training_pipeline(
                work_dir=str(work_dir),
                scene_name="pkg_demo",
                iterations=4,
                n_rand=16,
                n_importance=8,
                orbit_elevations_deg=(-10.0, 10.0),
                orbit_azimuths=3,
                orbit_render_factor=2,
                video_num_frames=3,
                video_fps=15,
                extract_mesh=True,
                mesh_res=16,
                show_plots=False,
            )
            model_pt = Path(train_res["model_pt"])
            self.assertTrue(model_pt.is_file())
            exp_dir = Path(train_res["exp_dir"])
            self.assertTrue((exp_dir / "best.tar").is_file())
            self.assertTrue((exp_dir / "renders" / "dataset_preview.png").is_file())
            self.assertTrue((exp_dir / "renders" / "benchmark_curves.png").is_file())
            self.assertTrue((exp_dir / "renders" / "eval_grid.png").is_file())
            self.assertTrue(Path(train_res["orbit_artifacts"]["viewer_html"]).is_file())
            self.assertTrue(Path(train_res["orbit_artifacts"]["video_out"]["rgb"]).is_file())
            self.assertTrue(Path(train_res["mesh_result"]["mesh_files"]["glb"]).is_file())
            self.assertTrue(Path(train_res["mesh_result"]["turntable_mp4"]).is_file())

            infer_out = Path(tmpdir) / "immediate_out"
            rc = cli.main(
                [
                    "infer",
                    "--checkpoint",
                    str(model_pt),
                    "--out-dir",
                    str(infer_out),
                    "--orbit-factor",
                    "2",
                    "--video-frames",
                    "3",
                    "--video-fps",
                    "15",
                    "--extract-mesh",
                    "--mesh-res",
                    "16",
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue((infer_out / "renders" / "pkg_demo_preview.png").is_file())
            self.assertTrue((infer_out / "renders" / "pkg_demo_360_viewer.html").is_file())
            self.assertTrue((infer_out / "renders" / "pkg_demo_rgb.mp4").is_file())
            self.assertTrue((infer_out / "mesh" / "pkg_demo_16.glb").is_file())
            self.assertTrue((infer_out / "mesh" / "pkg_demo_mesh_turntable.mp4").is_file())

            with self.assertRaises(ValueError):
                pipeline.run_checkpoint_inference(str(exp_dir / "best.tar"))

            mesh_cli_out = Path(tmpdir) / "cli_mesh_out"
            rc_mesh = cli.main(
                [
                    "extract-mesh",
                    "--checkpoint",
                    str(model_pt),
                    "--out-dir",
                    str(mesh_cli_out),
                    "--expname",
                    "cli_mesh",
                    "--N",
                    "16",
                    "--turntable-frames",
                    "4",
                    "--fps",
                    "10",
                ]
            )
            self.assertEqual(rc_mesh, 0)
            self.assertTrue((mesh_cli_out / "cli_mesh_16.glb").is_file())
            self.assertTrue((mesh_cli_out / "cli_mesh_mesh_turntable.mp4").is_file())

            pt_bytes = model_pt.read_bytes()
            remote_out = Path(tmpdir) / "remote_out"
            with mock.patch("urllib.request.urlopen", return_value=_FakeHTTPResp(pt_bytes)):
                remote_res = pipeline.run_checkpoint_inference(
                    "https://example.org/releases/pkg_demo_model.pt",
                    out_dir=str(remote_out),
                    work_dir=str(work_dir),
                    orbit_render_factor=2,
                    video_num_frames=3,
                    video_fps=15,
                    skip_video=False,
                    skip_viewer=False,
                    extract_mesh=False,
                )
            self.assertTrue(Path(remote_res["preview_png"]).is_file())
            self.assertTrue(Path(remote_res["orbit_artifacts"]["viewer_html"]).is_file())


if __name__ == "__main__":
    unittest.main(verbosity=2)
