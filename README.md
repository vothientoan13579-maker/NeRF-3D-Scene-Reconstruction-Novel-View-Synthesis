# `annoted_NeRF_project` — Modular NeRF Package & CLI

A modular PyTorch implementation of **Neural Radiance Fields (NeRF)** supporting universal hardware acceleration (NVIDIA CUDA/GB10, AMD ROCm, Intel XPU, Apple Silicon MPS, Windows DirectML, CPU) and automatic camera-geometry detection (`360_orbit` / `wide_arc_world` / `forward_ndc`). Includes headless COLMAP SfM for raw photos or video, interactive 360° HTML viewing, and colored 3D mesh export (`.glb`, `.ply`, `.obj`, `.dae`, and turntable `.mp4`).

---

## Demo: 360° Novel-View Synthesis (`moose_bal_f4`)

Rendered from [`results/moose_bal_f4`](results/moose_bal_f4/moose_bal_f4_model.pt) (`factor=4`, `100,000` iterations on `NVIDIA GB10` in `bfloat16` — Best Val @ step `88,000`: **27.72 dB PSNR**, **0.9373 SSIM**, **0.0100 LPIPS**, **0.001793 MSE**; Final Train PSNR: **33.13 dB**):

![Moose 360° Multi-View Novel Views](assets/moose/moose_multiview.png)

| 360° RGB Novel-View Orbit *(click for full `756×1008` MP4)* | 360° Disparity Depth Heatmap *(click for full `756×1008` MP4)* |
| :---: | :---: |
| [![Moose 360° RGB Orbit](assets/moose/moose_rgb_orbit.gif)](results/moose_bal_f4/renders/moose_bal_f4_rgb.mp4) | [![Moose 360° Disparity Heatmap Orbit](assets/moose/moose_disp_orbit.gif)](results/moose_bal_f4/renders/moose_bal_f4_disp_heatmap.mp4) |
| [RGB MP4 (3.8 MB)](results/moose_bal_f4/renders/moose_bal_f4_rgb.mp4) · [Interactive 360° HTML Viewer](results/moose_bal_f4/renders/moose_bal_f4_360_viewer.html) | [Disparity Heatmap MP4 (2.9 MB)](results/moose_bal_f4/renders/moose_bal_f4_disp_heatmap.mp4) · [Grayscale Disparity MP4 (1.9 MB)](results/moose_bal_f4/renders/moose_bal_f4_disp.mp4) |

<details>
<summary>RGB vs. Disparity side-by-side comparison & reproduction command</summary>

![Moose RGB vs Disparity Heatmap](assets/moose/moose_rgb_vs_disp.png)

```bash
annoted-nerf infer --checkpoint results/moose_bal_f4/moose_bal_f4_model.pt --out-dir outputs/moose_preview
```

</details>

---

## Repository Structure

```text
annoted_NeRF_project/
├── main.py                      # Direct CLI launcher (`python main.py ...`)
├── pyproject.toml               # Package metadata & `annoted-nerf` entrypoint
├── requirements.txt             # Core Python dependencies
├── setup.sh                     # Automated `.venv` setup & environment check
├── notebooks/                   # Colab/Jupyter notebooks (main pipeline, BiRefNet BG removal, tuning)
├── assets/moose/                # README demo images & animated 360° orbit GIFs (`moose_bal_f4`)
├── results/                     # Pre-trained checkpoints, renders, HTML viewers & 3D meshes (6 scenes)
├── src/annoted_nerf_project/    # Modular NeRF package (runtime, config, COLMAP, models, render, mesh, CLI)
└── tests/                       # Core unit, geometry, E2E & CLI tests
```

Published checkpoints and outputs under `results/`: `fps1_bal_f1`, `legov1_max_f1`, `moose_bal_f4`, `pinecone_hq_clean`, `pothos_bal_f4`, `vasedeck_bal_f4`.

---

## Setup

```bash
git clone https://github.com/vothientoan13579-maker/NeRF-3D-Scene-Reconstruction-Novel-View-Synthesis.git annoted_NeRF_project
cd annoted_NeRF_project

# Automated setup (macOS / Linux) — pass `--dev` for pytest or `--check --test` to verify
./setup.sh && source .venv/bin/activate

# Or manual setup (macOS / Linux / Windows)
python3 -m venv .venv && source .venv/bin/activate   # Windows PS: .venv\Scripts\Activate.ps1
pip install -r requirements.txt && pip install --no-build-isolation --no-deps -e .

# Verify hardware tier & tools (or run `python main.py info` without editable install)
annoted-nerf info
```

> **Optional Dependencies:** Install a CUDA/ROCm PyTorch wheel from [pytorch.org](https://pytorch.org/get-started/locally/) if needed; install **COLMAP** (`brew install colmap` / `apt install colmap`) only for unposed photos/video; `pip install pyrender` is optional for Linux EGL mesh turntable rendering (CPU rasterizer fallback works everywhere).

---

## Quickstart: Instant Inference from a Checkpoint

Standalone `*_model.pt` bundles include weights, camera intrinsics, bounds, and orbit poses—no dataset required:

```bash
# 1. Run directly on a bundled checkpoint in results/
annoted-nerf infer --checkpoint results/moose_bal_f4/moose_bal_f4_model.pt --out-dir outputs/moose_preview --extract-mesh

# 2. Or infer from a remote checkpoint URL (supports *_model.pt, .tar, or .zip; use `download-checkpoint` to save first)
annoted-nerf infer --checkpoint https://<HOST_OR_RELEASE_URL>/legov1_model.pt --extract-mesh

# 3. For a raw .tar checkpoint (best.tar / latest.tar), also pass `--input <dataset_dir>`
annoted-nerf infer --checkpoint path/to/best.tar --input ./data/my_scene --render-test --extract-mesh
```

*Tip: Pass `--render-factor 2 --orbit-factor 4 --video-frames 60 --mesh-res 96` for fast CPU/Apple Silicon previews. Outputs are written to `--out-dir` (`renders/*_preview.png`, `*_360_viewer.html`, `*_rgb.mp4`, `*_disp*.mp4`, `*_orbit_preview.png`, plus `mesh/*.glb/.ply/.obj/.dae` and `*_mesh_turntable.mp4`).*

---

## Datasets & Training

### Download Benchmark Datasets

| Dataset | Contents | Link / CLI Command |
| :--- | :--- | :--- |
| **NeRF Example Data** (`~353 MB`) | Blender `lego` + LLFF `fern` | [UCSD Mirror](http://cseweb.ucsd.edu/~viscomp/projects/LF/papers/ECCV20/nerf/nerf_example_data.zip) · `annoted-nerf download-data --out-dir ./data` |
| **Full Synthetic / LLFF / 360** | `nerf_synthetic.zip`, `nerf_llff_data.zip`, `nerf_real_360.zip` | [Hugging Face (`YouLiXiya/nerf`)](https://huggingface.co/datasets/YouLiXiya/nerf/tree/main) · `annoted-nerf download-data --url https://huggingface.co/datasets/YouLiXiya/nerf/resolve/main/nerf_synthetic.zip --out-dir ./data` |

Supported inputs via `--input` (or `--video`): LLFF (`images/` + `poses_bounds.npy`), COLMAP (`images/` + `sparse/`), Blender/LINEMOD (`transforms_train.json`), unposed photos, unposed video (`--video`), or omit both for a quick synthetic demo.

### Train, Re-Evaluate & Python API

```bash
# Blender synthetic (`lego`) & LLFF (`fern`, `--is-360 auto` auto-selects 360_orbit / wide_arc_world / forward_ndc)
annoted-nerf train --input ./data/nerf_synthetic/lego --scene-name lego_demo --iterations 5000 --render-test --extract-mesh
annoted-nerf train --input ./data/nerf_llff_data/fern --scene-name fern_demo --factor 4 --iterations 10000 --render-test --extract-mesh

# Unposed photos or video (automatic headless COLMAP)
annoted-nerf train --input /path/to/photos --scene-name my_object --factor 4 --iterations 20000 --extract-mesh
annoted-nerf train --video /path/to/capture.mp4 --scene-name my_video --factor 2 --iterations 20000 --extract-mesh

# Background-removed RGBA captures (premultiplied alpha, 50/50 FG/BG ray balancing, bad-mask exclusion, masked disparity)
annoted-nerf train --input /path/to/images_nobg/Moose --scene-name moose_nobg --factor 4 --iterations 10000 \
  --premultiply-alpha --balance-fg-bg-rays --fg-alpha-threshold 0.5 --bad-bg-img-ids 17-38 --disp-opacity-threshold 0.5 --extract-mesh

# Re-evaluate held-out test views or extract a higher-resolution mesh without retraining
annoted-nerf train --input ./data/nerf_llff_data/fern --scene-name fern_demo --render-only --render-test --extract-mesh
annoted-nerf extract-mesh --checkpoint ~/annoted_nerf_results/logs/fern_demo/fern_demo_model.pt --N 256 --max-triangles 200000
```

```python
from annoted_nerf_project import run_checkpoint_inference, run_training_pipeline

res = run_checkpoint_inference("results/moose_bal_f4/moose_bal_f4_model.pt", out_dir="outputs/moose", extract_mesh=True)
res = run_training_pipeline(input_path="./data/nerf_llff_data/fern", scene_name="fern_custom", iterations=10000, render_test=True, extract_mesh=True)
```

---

## CLI, Outputs & Notebooks

| Command | Purpose (`annoted-nerf <cmd> --help`) |
| :--- | :--- |
| `info` | Print Python, PyTorch, hardware backend, AMP dtype, COLMAP, and `pyrender` status |
| `download-data` | Download and extract `nerf_example_data.zip` or a custom `--url` dataset archive |
| `download-checkpoint` | Download a `.pt`, `.tar`, or `.zip` checkpoint bundle from `--url` |
| `train` | Prepare dataset/COLMAP -> train (or `--render-only`) -> metrics/plots -> MP4 + HTML viewer + optional mesh |
| `infer` | Load local/remote `*_model.pt` (or `.tar` + `--input`) and generate renders, videos, HTML viewer & optional mesh |
| `extract-mesh` | Run auto-cropped Marching Cubes, floater pruning, 2D decimation, color baking & turntable MP4 export |

Experiments save under `~/annoted_nerf_results/logs/<expname>/` (`--work-dir` to override): `<expname>_model.pt`, `best.tar`/`latest.tar`, `benchmark_history.json`, `config.json`, `scene_meta.json`, `renders/` (plots, 360° HTML viewer, MP4s, optional `testset/`), and `mesh/`.

| Notebook | Purpose |
| :--- | :--- |
| [`notebooks/annotated_nerf.ipynb`](notebooks/annotated_nerf.ipynb) | End-to-end Colab/Jupyter pipeline (includes RGBA FG/BG ray balancing, opacity diagnostics & masked disparity) |
| [`notebooks/bg_nerf.ipynb`](notebooks/bg_nerf.ipynb) | Foreground segmentation and transparent-background RGBA prep via `ZhengPeng7/BiRefNet` |
| [`notebooks/nerf_bg_tune.ipynb`](notebooks/nerf_bg_tune.ipynb) | Background-tuned 100k training variant with bounding-box density masking at inference |

---

## Tests

```bash
python -m unittest discover -s tests -v   # or: pytest
```
