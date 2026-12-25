# `annoted_NeRF_project` — Modular NeRF Package & CLI

A modular PyTorch implementation of **Neural Radiance Fields (NeRF)** with universal hardware acceleration (NVIDIA CUDA/GB10, AMD ROCm, Intel XPU, Apple Silicon MPS, Windows DirectML, CPU), automatic camera-geometry detection (`360_orbit` / `wide_arc_world` / `forward_ndc`), automatic COLMAP SfM for raw photos/video, interactive 360°/forward HTML viewing, and colored 3D mesh export (`.glb`, `.ply`, `.obj`, `.dae`, and turntable `.mp4`).

---

## Demo: 360° Novel-View Synthesis (`moose_bal_f4`)

Rendered from the bundled [`results/moose_bal_f4`](results/moose_bal_f4/moose_bal_f4_model.pt) checkpoint (`factor=4`, `100,000` iterations on `NVIDIA GB10` in `bfloat16` — Best Val @ step `88,000`: **PSNR 27.72 dB**, **SSIM 0.9373**, **LPIPS 0.0100**, **MSE 0.001793**; Final Train PSNR: **33.13 dB**):

![Moose 360° Multi-View Novel Views](assets/moose/moose_multiview.png)

### Animated 360° Orbit Videos *(click either animation for the full `756×1008` @ 30 FPS MP4)*

| 360° RGB Novel-View Orbit | 360° Disparity Depth Heatmap |
| :---: | :---: |
| [![Moose 360° RGB Orbit Video](assets/moose/moose_rgb_orbit.gif)](results/moose_bal_f4/renders/moose_bal_f4_rgb.mp4) | [![Moose 360° Disparity Heatmap Orbit Video](assets/moose/moose_disp_orbit.gif)](results/moose_bal_f4/renders/moose_bal_f4_disp_heatmap.mp4) |
| [Full RGB MP4 (3.8 MB)](results/moose_bal_f4/renders/moose_bal_f4_rgb.mp4) | [Full Disparity Heatmap MP4 (2.9 MB)](results/moose_bal_f4/renders/moose_bal_f4_disp_heatmap.mp4) |

<details>
<summary>RGB vs. Disparity comparison image, grayscale depth video, interactive 360° HTML viewer, and quick CLI command</summary>

![Moose RGB vs Disparity Heatmap](assets/moose/moose_rgb_vs_disp.png)

- **Videos & Viewer:** [RGB Orbit MP4](results/moose_bal_f4/renders/moose_bal_f4_rgb.mp4) | [Disparity Heatmap MP4](results/moose_bal_f4/renders/moose_bal_f4_disp_heatmap.mp4) | [Grayscale Disparity MP4](results/moose_bal_f4/renders/moose_bal_f4_disp.mp4) | [Interactive 360° HTML Viewer](results/moose_bal_f4/renders/moose_bal_f4_360_viewer.html)
- **Reproduce from bundled checkpoint:**
  ```bash
  annoted-nerf infer --checkpoint results/moose_bal_f4/moose_bal_f4_model.pt --out-dir outputs/moose_preview
  ```

</details>

---

## Table of Contents

1. [Project Structure](#1-project-structure)
2. [Clone Repo, Setup `.venv` & Install Requirements](#2-clone-repo-setup-venv--install-requirements)
3. [Immediate Output from a Pre-Trained Checkpoint (No Dataset Needed)](#3-immediate-output-from-a-pre-trained-checkpoint-no-dataset-needed)
4. [Dataset Download Links & Supported Input Layouts](#4-dataset-download-links--supported-input-layouts)
5. [Execute Training & Evaluation on a New Dataset](#5-execute-training--evaluation-on-a-new-dataset)
6. [CLI Reference & Output Artifacts](#6-cli-reference--output-artifacts)
7. [Interactive Notebooks](#7-interactive-notebooks)
8. [Running Tests](#8-running-tests)

---

## 1. Project Structure

```text
annoted_NeRF_project/
├── annotated_nerf.ipynb                 # Main interactive Colab/Jupyter NeRF notebook (with RGBA FG/BG & disparity updates)
├── bg_nerf.ipynb                        # Companion BiRefNet RGBA background-removal notebook
├── nerf_bg_tune (1).ipynb               # Companion background-tuned NeRF notebook (100k + bounding-box density mask)
├── main.py                              # Direct CLI launcher (`python main.py ...`)
├── pyproject.toml                       # Package metadata & `annoted-nerf` console entrypoint
├── requirements.txt                     # Core runtime dependencies
├── setup.sh                             # Automated `.venv` creation, install, and verification
├── assets/
│   └── moose/                           # README demo images & animated 360° orbit GIFs (`moose_bal_f4`)
├── results/                             # Pre-trained checkpoints, renders, 360° HTML viewers, and 3D meshes
│   ├── fps1_bal_f1/
│   ├── legov1_max_f1/
│   ├── moose_bal_f4/
│   ├── pinecone_hq_clean/
│   ├── pothos_bal_f4/
│   └── vasedeck_bal_f4/
├── src/
│   └── annoted_nerf_project/
│       ├── __init__.py                  # Public Python API + MPS fallback bootstrap
│       ├── __main__.py                  # Enables `python -m annoted_nerf_project ...`
│       ├── runtime.py                   # Hardware tier detection, StepTimer, AMP/grad helpers
│       ├── config.py                    # NeRFConfig dataclass, scene presets, .txt config I/O
│       ├── discovery.py                 # Input folder detection (poses/sparse/transforms/video/images)
│       ├── colmap.py                    # COLMAP .bin/.txt readers & writers, poses_bounds conversion
│       ├── media.py                     # EXIF-aware RGBA loading, cubic undistort, video extract, minify
│       ├── sfm.py                       # Headless COLMAP runner & adaptive matcher selection
│       ├── datasets.py                  # Auto geometry detection, LLFF/Blender/LINEMOD/DeepVoxels/demo loaders
│       ├── rays.py                      # Camera ray casting, NDC projection, Mip-NeRF 360 contraction
│       ├── models.py                    # Padded Fourier, HashEmbedder, SE(3) pose residual, OccupancyGrid, NeRF MLP
│       ├── metrics.py                   # MSE, RMSE, MAE, PSNR, SSIM, LPIPS
│       ├── rendering.py                 # Differentiable volume renderer, distortion loss, sample_pdf, batchify
│       ├── checkpoint.py                # create_nerf, .tar hygiene, standalone *_model.pt export/load
│       ├── training.py                  # Async ray batching, zero-sync train_nerf, benchmark plots, test eval
│       ├── viewer.py                    # Even-dimension MP4 exporter & interactive 2D 360/forward HTML viewer
│       ├── mesh.py                      # Auto-cropped MC, floater pruning, 2D decimation, color bake, GLB/turntable
│       ├── pipeline.py                  # Download helpers + end-to-end train & checkpoint-inference pipelines
│       └── cli.py                       # Subcommands: info, download-data, download-checkpoint, train, infer, extract-mesh
└── tests/
    ├── test_annoted_nerf_core.py        # Unit, geometry, training, mesh, and legacy checkpoint tests
    └── test_annoted_nerf_cli.py         # Package API, downloaders, training & zero-dataset CLI infer tests
```

---

## 2. Clone Repo, Setup `.venv` & Install Requirements

### Step 1: Clone the repository
```bash
git clone https://github.com/vothientoan13579-maker/NeRF-3D-Scene-Reconstruction-Novel-View-Synthesis.git annoted_NeRF_project
cd annoted_NeRF_project
```

### Step 2: Create `.venv` and install dependencies

#### Option A — Automated setup (macOS / Linux)
```bash
chmod +x setup.sh
./setup.sh
source .venv/bin/activate
```
*(Pass `./setup.sh --dev` to install `pytest`, or `./setup.sh --check --test` to inspect and run the test suite.)*

#### Option B — Manual setup (macOS / Linux / Windows)
```bash
python3 -m venv .venv

# Activate:
source .venv/bin/activate          # macOS / Linux
# .venv\Scripts\Activate.ps1       # Windows PowerShell

python -m pip install --upgrade pip
pip install -r requirements.txt
pip install --no-build-isolation --no-deps -e .
```

> **GPU PyTorch Note:** On NVIDIA CUDA or AMD ROCm machines, if `pip install -r requirements.txt` installs a CPU wheel for `torch`, install the matching CUDA/ROCm wheel from [pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/) inside `.venv`.
>
> **Optional System Tools:**
> - **COLMAP** (required **only** when starting from unposed photos or raw video without `poses_bounds.npy` or `sparse/`):
>   - macOS: `brew install colmap`
>   - Ubuntu/Debian: `sudo apt-get update && sudo apt-get install -y colmap`
> - **PyRender EGL** (optional Linux headless GPU mesh turntable renderer; a CPU software rasterizer fallback works automatically everywhere): `pip install pyrender`

### Step 3: Verify your environment & active hardware tier
```bash
annoted-nerf info
# or without editable install:
python main.py info
```

---

## 3. Immediate Output from a Pre-Trained Checkpoint (No Dataset Needed)

Standalone `*_model.pt` bundles store the trained weights **plus** camera intrinsics, near/far bounds, and render/orbit poses inside the `.pt` file itself. You can download a trained checkpoint and generate renders, videos, an interactive 360° HTML viewer, and a colored 3D mesh **immediately without downloading a dataset or training**.

### Option A: Download from a URL & render immediately (one command)
```bash
annoted-nerf infer \
  --checkpoint https://<HOST_OR_RELEASE_URL>/legov1_model.pt \
  --extract-mesh
```

### Option B: Download checkpoint first, then run locally
```bash
# 1. Download checkpoint (supports direct .pt/.tar or a .zip bundle containing *_model.pt)
annoted-nerf download-checkpoint \
  --url https://<HOST_OR_RELEASE_URL>/legov1_model.pt \
  --out checkpoints/legov1_model.pt

# 2. Generate preview image, 30 FPS RGB + disparity MP4s, interactive 360 HTML viewer, and 3D mesh
annoted-nerf infer \
  --checkpoint checkpoints/legov1_model.pt \
  --out-dir outputs/legov1_preview \
  --extract-mesh
```

### Option C: Run immediately on a published checkpoint in `results/`
```bash
annoted-nerf infer \
  --checkpoint results/moose_bal_f4/moose_bal_f4_model.pt \
  --out-dir outputs/moose_preview \
  --extract-mesh
```

> **Fast CPU/Laptop Preview:** Pass `--render-factor 2 --orbit-factor 4 --video-frames 60 --mesh-res 96` for rapid results on CPU or Apple Silicon.
>
> **Using a `.tar` checkpoint (`best.tar` / `latest.tar`):** Raw `.tar` checkpoints do not bundle camera intrinsics/poses, so pass `--input <dataset_dir>` alongside the checkpoint:
> ```bash
> annoted-nerf infer --checkpoint path/to/best.tar --input ./data/my_scene --render-test --extract-mesh
> ```
>
> **No checkpoint URL handy? Generate a local test checkpoint in ~30 seconds:**
> ```bash
> annoted-nerf train --iterations 200 --scene-name quick_demo --extract-mesh
> annoted-nerf infer --checkpoint ~/annoted_nerf_results/logs/quick_demo/quick_demo_model.pt --extract-mesh
> ```

### Immediate Outputs Produced by `infer`
Inside `--out-dir` (defaults to `<checkpoint_dir>/<expname>_outputs/`):
- `renders/<expname>_preview.png` — single-frame novel-view verification image
- `renders/<expname>_360_viewer.html` — self-contained interactive 2D drag/scroll viewer (open directly in any browser)
- `renders/<expname>_rgb.mp4` — smooth 30 FPS novel-view RGB orbit video
- `renders/<expname>_disp.mp4` & `renders/<expname>_disp_heatmap.mp4` — grayscale & inferno disparity videos
- `renders/<expname>_orbit_preview.png` — 5-frame orbit strip
- `mesh/<expname>_<N>.glb`, `.ply`, `.obj`, `.dae` + `mesh/<expname>_mesh_turntable.mp4` (when `--extract-mesh` is passed)

---

## 4. Dataset Download Links & Supported Input Layouts

### Official Benchmark Datasets

| Dataset | Contents | Download Link | CLI Download Command |
| :--- | :--- | :--- | :--- |
| **NeRF Example Data** (`~353 MB`) | Blender `lego` + LLFF `fern` | [UCSD Official Mirror (`nerf_example_data.zip`)](http://cseweb.ucsd.edu/~viscomp/projects/LF/papers/ECCV20/nerf/nerf_example_data.zip) | `annoted-nerf download-data --out-dir ./data` |
| **Full NeRF Synthetic / LLFF / 360** | `nerf_synthetic.zip`, `nerf_llff_data.zip`, `nerf_real_360.zip` | [Hugging Face Mirror (`datasets/YouLiXiya/nerf`)](https://huggingface.co/datasets/YouLiXiya/nerf/tree/main) | `annoted-nerf download-data --url https://huggingface.co/datasets/YouLiXiya/nerf/resolve/main/nerf_synthetic.zip --out-dir ./data` |

Quick download of the official example archive:
```bash
annoted-nerf download-data --out-dir ./data
# Unpacks:
#   ./data/nerf_synthetic/lego/
#   ./data/nerf_llff_data/fern/
```

### Supported Input Dataset Layouts
Pass any of the following via `--input` (or `--video`):
1. **LLFF / Pre-posed Real Scenes:** folder with `images/` + `poses_bounds.npy`
2. **COLMAP Sparse Scenes:** folder with `images/` + `sparse/` (`.bin` or `.txt`)
3. **Blender Synthetic / LINEMOD:** folder containing `transforms_train.json`
4. **Raw Photos (Unposed):** folder of `.jpg`/`.png` images (automatically runs headless COLMAP when `colmap` is on `PATH`)
5. **Raw Video (Unposed):** `.mp4`/`.mov`/`.avi` via `--video /path/to/video.mp4` (extracts frames + runs COLMAP `sequential_matcher`)
6. **Zero-Download Verification Demo:** omit `--input` and `--video`

---

## 5. Execute Training & Evaluation on a New Dataset

### A. Train on Downloaded Blender `lego`
```bash
annoted-nerf train \
  --input ./data/nerf_synthetic/lego \
  --scene-name lego_demo \
  --iterations 5000 \
  --render-test \
  --extract-mesh
```

### B. Train on Downloaded LLFF `fern` (or Any Custom Real Scene)
`--is-360 auto` (the default) automatically detects `360_orbit` (full 360° captures), `wide_arc_world` (partial hemisphere sweeps), or `forward_ndc` (planar forward-facing scenes like `fern`):
```bash
annoted-nerf train \
  --input ./data/nerf_llff_data/fern \
  --scene-name fern_demo \
  --factor 4 \
  --iterations 10000 \
  --render-test \
  --extract-mesh
```

### C. Train on Your Own Unposed Photos or Video (Auto COLMAP)
```bash
# Folder of raw photos
annoted-nerf train \
  --input /path/to/my_object_photos \
  --scene-name my_object \
  --factor 4 \
  --iterations 20000 \
  --extract-mesh

# Raw video file
annoted-nerf train \
  --video /path/to/capture.mp4 \
  --scene-name my_video \
  --factor 2 \
  --iterations 20000 \
  --extract-mesh
```

### D. Train on Background-Removed RGBA Captures (Balanced FG/BG Sampling & Masked Disparity)
For RGBA datasets (e.g., segmented with `bg_nerf.ipynb`), enable alpha premultiplication (`--premultiply-alpha`), 50/50 foreground/background ray balancing (`--balance-fg-bg-rays`), optional exclusion of background rays from specific noisy-mask image IDs (`--bad-bg-img-ids`), and opacity-masked disparity (`--disp-opacity-threshold`):
```bash
annoted-nerf train \
  --input /path/to/images_nobg/Moose \
  --scene-name moose_nobg \
  --factor 4 \
  --iterations 10000 \
  --premultiply-alpha \
  --balance-fg-bg-rays \
  --fg-alpha-threshold 0.5 \
  --bad-bg-img-ids 17-38 \
  --disp-opacity-threshold 0.5 \
  --extract-mesh
```

### E. Re-evaluate, Re-render, or Extract Mesh from an Existing Run
```bash
# Re-run full held-out test metrics, viewer, and mesh without retraining
annoted-nerf train \
  --input ./data/nerf_llff_data/fern \
  --scene-name fern_demo \
  --render-only \
  --render-test \
  --extract-mesh

# Or extract a higher-resolution 3D mesh directly from the saved *_model.pt
annoted-nerf extract-mesh \
  --checkpoint ~/annoted_nerf_results/logs/fern_demo/fern_demo_model.pt \
  --N 256 \
  --max-triangles 200000
```

### F. Use as a Python Library
```python
from annoted_nerf_project import run_training_pipeline, run_checkpoint_inference

# 1. Immediate inference from a trained *_model.pt checkpoint
res = run_checkpoint_inference(
    "checkpoints/legov1_model.pt",
    out_dir="outputs/legov1",
    extract_mesh=True,
)

# 2. Or train on a new dataset
res = run_training_pipeline(
    input_path="./data/nerf_llff_data/fern",
    scene_name="fern_custom",
    iterations=10000,
    render_test=True,
    extract_mesh=True,
)
```

---

## 6. CLI Reference & Output Artifacts

### Subcommands (`annoted-nerf <cmd> --help` or `python main.py <cmd> --help`)

| Command | Purpose |
| :--- | :--- |
| `info` | Print active Python, PyTorch, CUDA/ROCm/XPU/MPS/CPU tier, AMP dtype, COLMAP, and `pyrender` status |
| `download-data` | Download & unpack `nerf_example_data.zip` or a custom `--url` dataset archive |
| `download-checkpoint` | Download a trained `.pt`, `.tar`, or `.zip` checkpoint bundle from `--url` |
| `train` | Run input prep/COLMAP -> train (or `--render-only`) -> metrics/plots -> MP4 + HTML viewer -> optional 3D mesh |
| `infer` | Load a local or remote `*_model.pt` (or `.tar` + `--input`) and immediately generate renders, MP4s, HTML viewer, and mesh |
| `extract-mesh` | Run auto-cropped opacity Marching Cubes, floater pruning, 2D decimation, inward-ray color baking & turntable export |

### Experiment Output Layout (`~/annoted_nerf_results/logs/<expname>/`, configurable via `--work-dir`)
- `<expname>_model.pt` — portable standalone model + scene camera bundle
- `best.tar` / `latest.tar` / `<step>.tar` — pruned training checkpoints
- `benchmark_history.json`, `config.json`, `scene_meta.json` — telemetry and metadata
- `renders/dataset_preview.png`, `renders/benchmark_curves.png`, `renders/eval_grid.png` — training & evaluation plots
- `renders/<expname>_360_viewer.html`, `renders/<expname>_rgb.mp4`, `renders/<expname>_disp_heatmap.mp4`
- `renders/testset/test_XXX_pred.png` (when `--render-test` is passed)
- `mesh/<expname>_<N>.glb`, `.ply`, `.obj`, `.dae`, `mesh/<expname>_mesh_turntable.mp4` (when `--extract-mesh` is passed)

---

## 7. Interactive Notebooks

- [`annotated_nerf.ipynb`](annotated_nerf.ipynb) — Main end-to-end Google Colab / Jupyter notebook covering hardware auto-detection, COLMAP SfM, training, evaluation, 360° HTML viewer, and 3D mesh export. Includes the background-removed RGBA workflow (alpha premultiplication, 50/50 foreground/background ray balancing with bad-mask exclusion, opacity diagnostics, and opacity-masked disparity rendering), which is also available via the `--premultiply-alpha`, `--balance-fg-bg-rays`, `--bad-bg-img-ids`, and `--disp-opacity-threshold` CLI flags.
- [`bg_nerf.ipynb`](bg_nerf.ipynb) — Companion notebook for `ZhengPeng7/BiRefNet` foreground segmentation and transparent-background RGBA image preparation.
- [`nerf_bg_tune (1).ipynb`](nerf_bg_tune%20%281%29.ipynb) — Companion background-tuned experiment notebook (100k training + axis-aligned bounding-box density masking at inference).

---

## 8. Running Tests

```bash
python -m unittest discover -s tests -v
# or if pytest is installed:
pytest
```
