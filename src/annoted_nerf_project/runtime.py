"""Runtime environment bootstrap, hardware tier detection, and timing utilities."""

from __future__ import annotations

import contextlib
import importlib.util
import os
import platform
import random
import sys
import time

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch

IN_COLAB = "google.colab" in sys.modules
IN_KAGGLE = os.path.exists("/kaggle/working") or "KAGGLE_KERNEL_RUN_TYPE" in os.environ


def default_work_dir(mount_gdrive: bool = True) -> str:
    """Return the default persistent workspace directory for the current platform."""
    if IN_COLAB and mount_gdrive:
        return "/content/drive/MyDrive/annoted_nerf_results"
    if IN_COLAB:
        return "/content/annoted_nerf_results"
    if IN_KAGGLE:
        return "/kaggle/working/annoted_nerf_results"
    return os.path.expanduser("~/annoted_nerf_results")


def configure_cpu_threading(max_threads: int | None = None) -> tuple[int, int]:
    env_threads = os.environ.get("TORCH_NUM_THREADS") or os.environ.get("OMP_NUM_THREADS")
    if max_threads is not None:
        num_threads = max(1, int(max_threads))
    elif env_threads and env_threads.isdigit():
        num_threads = max(1, int(env_threads))
    else:
        num_threads = max(1, min(os.cpu_count() or 4, 16))
    try:
        torch.set_num_threads(num_threads)
    except RuntimeError:
        pass
    interop_threads = max(1, min(4, num_threads // 2))
    if hasattr(torch, "set_num_interop_threads"):
        try:
            torch.set_num_interop_threads(interop_threads)
        except RuntimeError:
            pass
    return num_threads, interop_threads


def _sync_device(dev) -> None:
    if dev is None:
        return
    dev_type = getattr(dev, "type", str(dev))
    if dev_type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(dev)
    elif dev_type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "synchronize"):
        torch.mps.synchronize()
    elif dev_type == "xpu" and hasattr(torch, "xpu") and hasattr(torch.xpu, "synchronize"):
        torch.xpu.synchronize(dev)


class StepTimer:
    """Non-blocking step/interval timer using async CUDA events (zero per-step pipeline sync)."""

    def __init__(self, device: torch.device | str | None = None, enabled: bool = True):
        self.device = torch.device(device) if isinstance(device, str) else device
        self.enabled = bool(enabled)
        self._use_cuda_events = bool(
            self.enabled
            and self.device is not None
            and getattr(self.device, "type", "") == "cuda"
            and torch.cuda.is_available()
        )
        self._start_event = None
        self._end_event = None
        self._cuda_recorded = False
        self._t0 = time.perf_counter()
        self._t1: float | None = None
        self._last_wall_ms = 0.0
        self.last_ms = 0.0
        if self._use_cuda_events:
            self._start_event = torch.cuda.Event(enable_timing=True)
            self._end_event = torch.cuda.Event(enable_timing=True)
            self._start_event.record()

    def reset(self) -> None:
        self._t0 = time.perf_counter()
        self._t1 = None
        self._cuda_recorded = False
        if self._use_cuda_events and self._start_event is not None:
            self._start_event.record()

    def start(self) -> "StepTimer":
        if not self.enabled:
            return self
        self._t0 = time.perf_counter()
        self._t1 = None
        self._cuda_recorded = False
        if self._use_cuda_events and self._start_event is not None:
            self._start_event.record()
        return self

    def stop(self) -> float:
        if not self.enabled:
            return 0.0
        self._t1 = time.perf_counter()
        self._last_wall_ms = max(0.0, (self._t1 - self._t0) * 1000.0)
        self.last_ms = self._last_wall_ms
        if self._use_cuda_events and self._end_event is not None:
            self._end_event.record()
            self._cuda_recorded = True
        return self._last_wall_ms

    def elapsed_ms(self, steps: int = 1, sync: bool = True) -> float:
        if not self.enabled:
            return 0.0
        denom = max(1, int(steps))
        if self._use_cuda_events and self._start_event is not None and self._end_event is not None:
            if not self._cuda_recorded:
                self._end_event.record()
                self._cuda_recorded = True
            if sync:
                self._end_event.synchronize()
            if self._end_event.query():
                self.last_ms = float(self._start_event.elapsed_time(self._end_event)) / denom
                return self.last_ms
        if self._t1 is not None:
            self.last_ms = self._last_wall_ms / denom
            return self.last_ms
        if sync and self.device is not None:
            _sync_device(self.device)
        self.last_ms = max(0.0, (time.perf_counter() - self._t0) * 1000.0) / denom
        return self.last_ms

    def lap(self, steps: int = 1, sync: bool = True) -> float:
        self.stop()
        ms = self.elapsed_ms(steps=steps, sync=sync)
        self.start()
        return ms

    tick = lap

    def __enter__(self) -> "StepTimer":
        return self.start()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()


def detect_hardware() -> dict:
    num_threads, interop_threads = configure_cpu_threading()
    info = {
        "device": torch.device("cpu"),
        "backend": "cpu",
        "accelerator_name": f"CPU ({platform.machine() or 'generic'})",
        "vram_gb": 0.0,
        "amp_enabled": False,
        "amp_dtype": torch.float32,
        "use_grad_scaler": False,
        "tf32": False,
        "bf16_reduced_precision_reduction": False,
        "fp16_reduced_precision_reduction": False,
        "cpu_bf16_supported": False,
        "cpu_threads": num_threads,
        "cpu_interop_threads": interop_threads,
        "default_chunk": 4096,
        "default_netchunk": 16384,
        "default_iters": 500,
        "default_N_rand": 256,
        "default_N_samples": 32,
        "default_N_importance": 32,
        "default_orbit_azimuths": 12,
        "default_orbit_elevations": (-15.0, 0.0, 15.0),
        "default_render_factor": 2,
    }
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        props = torch.cuda.get_device_properties(dev)
        vram_gb = round(props.total_memory / (1024 ** 3), 2)
        major = int(getattr(props, "major", 0))
        is_rocm = getattr(torch.version, "hip", None) is not None
        cuda_bf16_api = False
        if hasattr(torch.cuda, "is_bf16_supported"):
            try:
                cuda_bf16_api = bool(torch.cuda.is_bf16_supported())
            except Exception:
                cuda_bf16_api = False
        bf16_ok = cuda_bf16_api if is_rocm else bool(cuda_bf16_api or major >= 8)

        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
            if hasattr(torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction"):
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
                info["bf16_reduced_precision_reduction"] = True
            if hasattr(torch.backends.cuda.matmul, "allow_fp16_reduced_precision_reduction"):
                torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True
                info["fp16_reduced_precision_reduction"] = True

        info["device"] = dev
        info["backend"] = "rocm" if is_rocm else "cuda"
        info["accelerator_name"] = props.name
        info["vram_gb"] = vram_gb
        info["default_N_rand"] = 2048 if (vram_gb >= 40.0 and major >= 8 and not is_rocm) else 1024
        info["default_N_samples"] = 64
        info["default_N_importance"] = 64
        info["default_orbit_azimuths"] = 24
        info["default_orbit_elevations"] = (-20.0, -10.0, 0.0, 10.0, 20.0)
        info["default_render_factor"] = 0

        if is_rocm:
            info["amp_enabled"] = True
            info["amp_dtype"] = torch.bfloat16 if bf16_ok else torch.float16
            info["use_grad_scaler"] = info["amp_dtype"] == torch.float16
            if vram_gb >= 40.0:
                info["default_chunk"], info["default_netchunk"] = 65536, 262144
            elif vram_gb >= 8.0:
                info["default_chunk"], info["default_netchunk"] = 16384, 65536
            else:
                info["default_chunk"], info["default_netchunk"] = 8192, 32768
            info["default_iters"] = 15000 if vram_gb >= 40.0 else 10000
        elif major >= 8 and bf16_ok:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            if hasattr(torch, "set_float32_matmul_precision"):
                torch.set_float32_matmul_precision("high")
            info["tf32"] = True
            info["amp_enabled"] = True
            info["amp_dtype"] = torch.bfloat16
            info["use_grad_scaler"] = False
            if vram_gb >= 40.0:
                info["default_chunk"], info["default_netchunk"] = 65536, 262144
                info["default_iters"] = 20000
            elif vram_gb >= 12.0:
                info["default_chunk"], info["default_netchunk"] = 32768, 131072
                info["default_iters"] = 15000
            else:
                info["default_chunk"], info["default_netchunk"] = 16384, 65536
                info["default_iters"] = 15000
        elif major >= 7:
            info["amp_enabled"] = True
            info["amp_dtype"] = torch.float16
            info["use_grad_scaler"] = True
            if vram_gb >= 40.0:
                info["default_chunk"], info["default_netchunk"] = 65536, 262144
            elif vram_gb >= 8.0:
                info["default_chunk"], info["default_netchunk"] = 16384, 65536
            else:
                info["default_chunk"], info["default_netchunk"] = 8192, 32768
            info["default_iters"] = 10000
        else:
            info["amp_enabled"] = False
            info["amp_dtype"] = torch.float32
            info["use_grad_scaler"] = False
            info["default_chunk"] = 16384 if vram_gb >= 8.0 else 8192
            info["default_netchunk"] = 65536 if vram_gb >= 8.0 else 32768
            info["default_iters"] = 10000
        return info

    if hasattr(torch, "xpu") and torch.xpu.is_available():
        dev = torch.device("xpu")
        bf16_ok = bool(hasattr(torch.xpu, "is_bf16_supported") and torch.xpu.is_bf16_supported())
        info["device"] = dev
        info["backend"] = "xpu"
        info["accelerator_name"] = torch.xpu.get_device_name(0) if hasattr(torch.xpu, "get_device_name") else "Intel XPU"
        info["amp_enabled"] = bf16_ok
        info["amp_dtype"] = torch.bfloat16 if bf16_ok else torch.float32
        info["default_chunk"] = 16384
        info["default_netchunk"] = 65536
        info["default_iters"] = 8000
        info["default_N_rand"] = 1024
        info["default_N_samples"] = 64
        info["default_N_importance"] = 64
        info["default_orbit_azimuths"] = 24
        info["default_orbit_elevations"] = (-20.0, -10.0, 0.0, 10.0, 20.0)
        info["default_render_factor"] = 0
        return info

    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        dev = torch.device("mps")
        info["device"] = dev
        info["backend"] = "mps"
        info["accelerator_name"] = f"Apple Silicon MPS ({platform.machine()})"
        info["default_chunk"] = 8192
        info["default_netchunk"] = 32768
        info["default_iters"] = 5000
        info["default_N_rand"] = 512
        info["default_N_samples"] = 64
        info["default_N_importance"] = 64
        info["default_orbit_azimuths"] = 24
        info["default_orbit_elevations"] = (-20.0, -10.0, 0.0, 10.0, 20.0)
        info["default_render_factor"] = 0
        return info

    if importlib.util.find_spec("torch_directml") is not None:
        import torch_directml
        if getattr(torch_directml, "is_available", lambda: True)():
            dev = torch_directml.device()
            info["device"] = dev
            info["backend"] = "directml"
            info["accelerator_name"] = "DirectML GPU"
            info["default_chunk"] = 8192
            info["default_netchunk"] = 32768
            info["default_iters"] = 5000
            info["default_N_rand"] = 512
            info["default_N_samples"] = 64
            info["default_N_importance"] = 64
            info["default_orbit_azimuths"] = 24
            info["default_orbit_elevations"] = (-20.0, -10.0, 0.0, 10.0, 20.0)
            info["default_render_factor"] = 0
            return info

    cpu_bf16_ok = False
    try:
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
            _probe = torch.ones((2, 2), dtype=torch.float32) @ torch.ones((2, 2), dtype=torch.float32)
            cpu_bf16_ok = (_probe.dtype == torch.bfloat16)
    except Exception:
        cpu_bf16_ok = False
    info["device"] = torch.device("cpu")
    info["cpu_bf16_supported"] = cpu_bf16_ok
    info["amp_enabled"] = cpu_bf16_ok
    info["amp_dtype"] = torch.bfloat16 if cpu_bf16_ok else torch.float32
    return info


def get_autocast_context(
    dev: torch.device | str | None,
    enabled: bool,
    amp_dtype: torch.dtype = torch.bfloat16,
):
    if not enabled or dev is None:
        return contextlib.nullcontext()
    dev_type = dev if isinstance(dev, str) else getattr(dev, "type", str(dev))
    if dev_type in ("cuda", "xpu"):
        return torch.amp.autocast(device_type=dev_type, dtype=amp_dtype, enabled=True)
    if dev_type == "cpu" and amp_dtype == torch.bfloat16:
        return torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True)
    return contextlib.nullcontext()


def make_grad_scaler(dev: torch.device, enabled: bool):
    if not enabled or getattr(dev, "type", str(dev)) != "cuda":
        return None
    try:
        return torch.amp.GradScaler("cuda", enabled=True)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=True)


def clear_accelerator_cache(dev: torch.device) -> None:
    dev_type = getattr(dev, "type", str(dev))
    if dev_type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif dev_type == "xpu" and hasattr(torch, "xpu") and hasattr(torch.xpu, "empty_cache"):
        torch.xpu.empty_cache()
    elif dev_type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()


def get_accelerator_memory_gb(dev: torch.device):
    dev_type = getattr(dev, "type", str(dev))
    if dev_type == "cuda" and torch.cuda.is_available():
        return torch.cuda.max_memory_allocated(dev) / (1024 ** 3)
    if dev_type == "xpu" and hasattr(torch, "xpu") and hasattr(torch.xpu, "max_memory_allocated"):
        return torch.xpu.max_memory_allocated(dev) / (1024 ** 3)
    if dev_type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "current_allocated_memory"):
        return torch.mps.current_allocated_memory() / (1024 ** 3)
    return None


def set_seed(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
