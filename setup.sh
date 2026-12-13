#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$ROOT_DIR/.venv"
PYTHON_BIN="${PYTHON_BIN:-python3}"
INSTALL_DEV=0
RUN_TESTS=0
CHECK_ONLY=0

usage() {
  cat <<EOF
Usage: ./setup.sh [OPTIONS]

Set up a local Python virtual environment for annoted_NeRF_project.

Options:
  --python <bin>   Python executable to use (default: python3)
  --dev            Also install pytest for development
  --test           Run the test suite after setup (or with --check)
  --check          Inspect environment, packages, and binaries without installing
  -h, --help       Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --python)
      PYTHON_BIN="${2:?Missing argument for --python}"
      shift 2
      ;;
    --dev)
      INSTALL_DEV=1
      shift
      ;;
    --test)
      RUN_TESTS=1
      shift
      ;;
    --check)
      CHECK_ONLY=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

resolve_python() {
  if [[ -x "$VENV_DIR/bin/python" ]]; then
    echo "$VENV_DIR/bin/python"
    return
  fi
  command -v "$PYTHON_BIN"
}

check_environment() {
  local py="$1"
  echo "=== Environment Check ($py) ==="
  "$py" - <<'PY'
import importlib.util, platform, shutil, sys
print(f"Python       : {sys.version.split()[0]} ({sys.executable})")
print(f"Platform     : {platform.platform()}")
req = ["annoted_nerf_project", "torch", "torchvision", "numpy", "scipy", "cv2", "imageio", "PIL", "matplotlib", "tqdm", "psutil", "mcubes", "trimesh", "skimage"]
missing = [m for m in req if importlib.util.find_spec(m) is None]
print(f"Core imports : {len(req) - len(missing)}/{len(req)} present" + (f" (missing: {missing})" if missing else ""))
if importlib.util.find_spec("torch") is not None:
    import torch
    mps_ok = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    print(f"PyTorch      : {torch.__version__} | CUDA={torch.cuda.is_available()} | MPS={mps_ok}")
print(f"COLMAP CLI   : {shutil.which('colmap') or 'not found on PATH (needed only for raw images/video without poses_bounds.npy)'}")
print(f"Optional EGL : pyrender={'installed' if importlib.util.find_spec('pyrender') else 'not installed (CPU software rasterizer fallback active)'}")
PY
}

if [[ "$CHECK_ONLY" -eq 1 ]]; then
  ACTIVE_PY="$(resolve_python)"
  check_environment "$ACTIVE_PY"
else
  if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    echo "Error: Python interpreter '$PYTHON_BIN' not found." >&2
    exit 1
  fi

  if [[ ! -d "$VENV_DIR" ]]; then
    echo "Creating virtual environment at $VENV_DIR..."
    "$PYTHON_BIN" -m venv "$VENV_DIR"
  fi

  VENV_PY="$VENV_DIR/bin/python"
  "$VENV_PY" -m pip install --upgrade pip
  "$VENV_PY" -m pip install -r "$ROOT_DIR/requirements.txt"
  "$VENV_PY" -m pip install --no-build-isolation --no-deps -e "$ROOT_DIR"

  if [[ "$INSTALL_DEV" -eq 1 ]]; then
    "$VENV_PY" -m pip install pytest
  fi

  check_environment "$VENV_PY"
  echo "Setup complete. Activate with: source \"$VENV_DIR/bin/activate\""
  ACTIVE_PY="$VENV_PY"
fi

if [[ "$RUN_TESTS" -eq 1 ]]; then
  echo "=== Running Test Suite ==="
  (cd "$ROOT_DIR" && "$ACTIVE_PY" -m unittest discover -s tests -v)
fi
