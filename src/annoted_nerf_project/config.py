"""NeRF configuration dataclass, scene presets, and .txt config file I/O."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import importlib.util
import os
from pathlib import Path

import torch

from .runtime import default_work_dir, detect_hardware

if importlib.util.find_spec("configargparse") is not None:
    import configargparse
else:  # pragma: no cover - optional dependency
    configargparse = None

WORK_DIR = default_work_dir()
EARLY_STOP_PATIENCE = 8
EARLY_STOP_MIN_DELTA = 1e-4
ORBIT_RENDER_FACTOR = 2
VIDEO_NUM_FRAMES = 120
VIDEO_FPS = 30
AUTO_RUN_COLMAP = True
COLMAP_MATCHER = "auto"
RENDER_ONLY = False
RENDER_TEST = False
RUN_EXTRACT_MESH = False


def _parse_int_id_list(raw) -> tuple[int, ...]:
    """Parse an int, sequence of ints, or comma-separated ints/ranges (e.g. '17-38') into a tuple of ints."""
    if raw is None:
        return ()
    if isinstance(raw, int):
        return (int(raw),)
    if isinstance(raw, (list, tuple, set)):
        return tuple(dict.fromkeys(int(x) for x in raw))
    text = str(raw).strip().strip("()[]")
    if not text or text.lower() in ("none", "null"):
        return ()
    out: list[int] = []
    for tok in text.split(","):
        part = tok.strip()
        if not part:
            continue
        if "-" in part and not part.startswith("-"):
            bounds = [b.strip() for b in part.split("-", 1)]
            if len(bounds) == 2 and bounds[0].lstrip("-").isdigit() and bounds[1].lstrip("-").isdigit():
                lo, hi = int(bounds[0]), int(bounds[1])
                step = 1 if lo <= hi else -1
                out.extend(range(lo, hi + step, step))
                continue
        out.append(int(part))
    return tuple(dict.fromkeys(out))


@dataclass
class NeRFConfig:
    expname: str = "llff_scene"
    basedir: str = os.path.join(WORK_DIR, "logs")
    datadir: str = os.path.join(WORK_DIR, "data/scene")
    dataset_type: str = "llff"

    # MLP & Positional / Hash / Appearance Encoding
    netdepth: int = 8
    netwidth: int = 256
    netdepth_fine: int = 8
    netwidth_fine: int = 256
    skips: tuple = (4,)
    use_viewdirs: bool = True
    i_embed: int = 0
    multires: int = 10
    multires_views: int = 4
    pad_embed_to_16: bool = True
    hash_bound: float = 2.0
    use_appearance_embed: bool = False
    appearance_dim: int = 16

    # Ray Sampling, Contraction & Occupancy Grid
    N_samples: int = 64
    N_importance: int = 64
    perturb: float = 1.0
    raw_noise_std: float = 1.0
    white_bkgd: bool = False
    lindisp: bool = True
    no_ndc: bool = True
    scene_contraction: bool = False
    use_occupancy_grid: bool = False
    occ_resolution: int = 128
    occ_bound: float = 1.5
    occ_warmup_iters: int = 256
    occ_update_interval: int = 256
    occ_thre: float = 1e-3
    chunk: int = 8192
    netchunk: int = 32768
    render_factor: int = 0

    # Optimization, Regularization & Compiler/Fused Execution
    training_iterations: int = 5000
    N_rand: int = 1024
    lrate: float = 5e-4
    lrate_decay: int = 250
    auto_scale_lrate_decay: bool = True
    lr_warmup_steps: int = 250
    lr_warmup_init_factor: float = 0.1
    grad_clip_norm: float = 1.0
    opacity_loss_weight: float = 5e-3
    distortion_loss_weight: float = 2e-4
    distortion_warmup_iters: int = 1000
    premultiply_alpha: bool = False
    balance_fg_bg_rays: bool = False
    fg_alpha_threshold: float = 0.5
    bad_bg_img_ids: tuple[int, ...] = ()
    disp_opacity_threshold: float = 0.0
    refine_poses: bool = False
    pose_lr: float = 1e-4
    use_batching: bool = True
    keep_rays_on_gpu: bool = True
    use_amp: bool = True
    use_compile: bool = False
    use_fused_adam: bool = True
    precrop_iters: int = 0
    precrop_frac: float = 0.5
    no_reload: bool = False
    ft_path: str | None = None

    # Dataset, Camera Undistortion & Trajectory Options
    factor: int = 4
    llffhold: int = 8
    spherify: bool = True
    auto_scene_geometry: bool = False
    bd_factor: float = 0.75
    undistort_images: bool = False
    path_zflat: bool = False
    use_xz_spiral: bool = False
    half_res: bool = False
    testskip: int = 8
    shape: str = "greek"
    auto_run_colmap: bool = True
    colmap_matcher: str = "auto"

    # Telemetry, Checkpointing & Validation
    i_telemetry: int = 100
    i_print: int = 200
    i_img: int = 500
    i_val: int | None = None
    i_weights: int = 10000
    i_testset: int = 50000
    i_video: int = 50000
    max_keep_ckpts: int = 3
    val_num_views: int = 3
    early_stop_patience: int = 8
    early_stop_min_delta: float = 1e-4
    restore_best_on_finish: bool = True

    # Novel-View Video, Orbit Viewer & 3D Mesh Stage Flags
    orbit_render_factor: int = 2
    video_num_frames: int = 120
    video_fps: int = 30
    render_only: bool = False
    render_test: bool = False
    run_extract_mesh: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.skips, list):
            self.skips = tuple(int(x) for x in self.skips)
        elif isinstance(self.skips, int):
            self.skips = (int(self.skips),)
        else:
            self.skips = tuple(int(x) for x in self.skips)
        if self.ft_path in ("None", ""):
            self.ft_path = None
        if isinstance(self.spherify, str) and self.spherify.strip().lower() == "auto":
            self.auto_scene_geometry = True
            self.spherify = False
        if self.scene_contraction:
            self.no_ndc = True
        self.bad_bg_img_ids = _parse_int_id_list(self.bad_bg_img_ids)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "NeRFConfig":
        valid_names = {f.name for f in fields(cls)}
        mapped = {}
        for k, v in data.items():
            if k == "no_batching" and "use_batching" not in data:
                mapped["use_batching"] = not bool(v)
            elif k == "N_iters" and "training_iterations" not in data:
                mapped["training_iterations"] = int(v)
            elif k in valid_names:
                mapped[k] = v
        return cls(**mapped)


def make_llff_config(
    datadir: str,
    expname: str | None = None,
    factor: int = 4,
    training_iterations: int | None = None,
    spherify: bool | str = True,
    rt_info: dict | None = None,
    basedir: str | None = None,
    white_bkgd: bool = False,
    path_zflat: bool = False,
    use_xz_spiral: bool = False,
    scene_contraction: bool = False,
    **overrides,
) -> NeRFConfig:
    info = rt_info or globals().get("runtime_info") or detect_hardware()
    rt_dev = info.get("device", globals().get("device", torch.device("cpu"))) if isinstance(info, dict) else torch.device("cpu")
    iters = int(training_iterations) if training_iterations is not None else int(info["default_iters"])
    patience = int(EARLY_STOP_PATIENCE) if EARLY_STOP_PATIENCE else 0
    orbit_rf = int(ORBIT_RENDER_FACTOR) if ORBIT_RENDER_FACTOR is not None else max(1, int(info.get("default_render_factor", 2) or 2))
    auto_geom = isinstance(spherify, str) and spherify.strip().lower() == "auto"
    sph_bool = False if auto_geom else bool(spherify)
    params = dict(
        expname=expname or Path(datadir).name or "llff_scene",
        basedir=basedir or os.path.join(WORK_DIR, "logs"),
        datadir=datadir,
        dataset_type="llff",
        training_iterations=iters,
        factor=int(factor),
        llffhold=8,
        N_rand=int(info.get("default_N_rand", 1024)),
        chunk=int(info["default_chunk"]),
        netchunk=int(info["default_netchunk"]),
        N_samples=int(info.get("default_N_samples", 64)),
        N_importance=int(info.get("default_N_importance", 64)),
        render_factor=int(info.get("default_render_factor", 0)),
        orbit_render_factor=orbit_rf,
        video_num_frames=int(VIDEO_NUM_FRAMES) if VIDEO_NUM_FRAMES is not None else 120,
        video_fps=int(VIDEO_FPS) if VIDEO_FPS is not None else 30,
        use_viewdirs=True,
        raw_noise_std=1.0,
        lindisp=(False if auto_geom else sph_bool),
        no_ndc=(bool(scene_contraction) if auto_geom else bool(sph_bool or scene_contraction)),
        spherify=sph_bool,
        auto_scene_geometry=auto_geom,
        scene_contraction=bool(scene_contraction),
        path_zflat=bool(path_zflat),
        use_xz_spiral=bool(use_xz_spiral),
        white_bkgd=bool(white_bkgd),
        use_amp=bool(info["amp_enabled"]),
        keep_rays_on_gpu=(getattr(rt_dev, "type", "cpu") == "cuda"),
        auto_run_colmap=bool(AUTO_RUN_COLMAP),
        colmap_matcher=str(COLMAP_MATCHER or "auto"),
        render_only=bool(RENDER_ONLY),
        render_test=bool(RENDER_TEST),
        run_extract_mesh=bool(RUN_EXTRACT_MESH),
        early_stop_patience=patience,
        early_stop_min_delta=float(EARLY_STOP_MIN_DELTA),
    )
    if "no_batching" in overrides and "use_batching" not in overrides:
        params["use_batching"] = not bool(overrides.pop("no_batching"))
    params.update(overrides)
    return NeRFConfig(**params)


def make_blender_config(
    datadir: str,
    expname: str | None = None,
    half_res: bool = False,
    white_bkgd: bool = True,
    training_iterations: int | None = None,
    testskip: int = 8,
    rt_info: dict | None = None,
    basedir: str | None = None,
    **overrides,
) -> NeRFConfig:
    info = rt_info or globals().get("runtime_info") or detect_hardware()
    rt_dev = info.get("device", globals().get("device", torch.device("cpu"))) if isinstance(info, dict) else torch.device("cpu")
    iters = int(training_iterations) if training_iterations is not None else int(info["default_iters"])
    patience = int(EARLY_STOP_PATIENCE) if EARLY_STOP_PATIENCE else 0
    orbit_rf = int(ORBIT_RENDER_FACTOR) if ORBIT_RENDER_FACTOR is not None else max(1, int(info.get("default_render_factor", 2) or 2))
    default_n_imp = int(info.get("default_N_importance", 64))
    n_imp = 128 if default_n_imp >= 64 and info.get("backend") in ("cuda", "rocm", "xpu") else default_n_imp
    params = dict(
        expname=expname or Path(datadir).name or "blender_scene",
        basedir=basedir or os.path.join(WORK_DIR, "logs"),
        datadir=datadir,
        dataset_type="blender",
        training_iterations=iters,
        half_res=bool(half_res),
        testskip=int(testskip),
        factor=2 if half_res else 1,
        N_rand=int(info.get("default_N_rand", 1024)),
        chunk=int(info["default_chunk"]),
        netchunk=int(info["default_netchunk"]),
        N_samples=int(info.get("default_N_samples", 64)),
        N_importance=n_imp,
        render_factor=int(info.get("default_render_factor", 0)),
        orbit_render_factor=orbit_rf,
        video_num_frames=int(VIDEO_NUM_FRAMES) if VIDEO_NUM_FRAMES is not None else 120,
        video_fps=int(VIDEO_FPS) if VIDEO_FPS is not None else 30,
        use_viewdirs=True,
        raw_noise_std=0.0,
        lindisp=False,
        no_ndc=True,
        spherify=True,
        white_bkgd=bool(white_bkgd),
        lrate_decay=500,
        lr_warmup_steps=min(250, max(0, iters // 10)),
        use_batching=False,
        precrop_iters=min(500, max(0, iters // 4)),
        precrop_frac=0.5,
        use_amp=bool(info["amp_enabled"]),
        keep_rays_on_gpu=(getattr(rt_dev, "type", "cpu") == "cuda"),
        render_only=bool(RENDER_ONLY),
        render_test=bool(RENDER_TEST),
        run_extract_mesh=bool(RUN_EXTRACT_MESH),
        early_stop_patience=patience,
        early_stop_min_delta=float(EARLY_STOP_MIN_DELTA),
    )
    if "no_batching" in overrides and "use_batching" not in overrides:
        params["use_batching"] = not bool(overrides.pop("no_batching"))
    params.update(overrides)
    return NeRFConfig(**params)


def make_demo_config(
    training_iterations: int | None = None,
    rt_info: dict | None = None,
    expname: str = "synthetic_demo",
    basedir: str | None = None,
    datadir: str | None = None,
    white_bkgd: bool = True,
    **overrides,
) -> NeRFConfig:
    info = rt_info or globals().get("runtime_info") or detect_hardware()
    rt_dev = info.get("device", globals().get("device", torch.device("cpu"))) if isinstance(info, dict) else torch.device("cpu")
    iters = int(training_iterations) if training_iterations is not None else min(1500, int(info["default_iters"]))
    patience = int(EARLY_STOP_PATIENCE) if EARLY_STOP_PATIENCE else 0
    params = dict(
        expname=expname,
        basedir=basedir or os.path.join(WORK_DIR, "logs"),
        datadir=datadir or os.path.join(WORK_DIR, "data/synthetic_demo"),
        dataset_type="synthetic_demo",
        training_iterations=iters,
        factor=1,
        llffhold=8,
        N_rand=min(512, int(info.get("default_N_rand", 512))),
        chunk=int(info["default_chunk"]),
        netchunk=int(info["default_netchunk"]),
        N_samples=min(48, int(info.get("default_N_samples", 48))),
        N_importance=min(48, int(info.get("default_N_importance", 48))),
        render_factor=int(info.get("default_render_factor", 0)),
        orbit_render_factor=int(ORBIT_RENDER_FACTOR) if ORBIT_RENDER_FACTOR is not None else 2,
        video_num_frames=int(VIDEO_NUM_FRAMES) if VIDEO_NUM_FRAMES is not None else 60,
        video_fps=int(VIDEO_FPS) if VIDEO_FPS is not None else 30,
        use_viewdirs=True,
        raw_noise_std=0.0,
        lindisp=False,
        no_ndc=True,
        spherify=True,
        white_bkgd=bool(white_bkgd),
        lr_warmup_steps=min(50, max(0, iters // 10)),
        use_amp=bool(info["amp_enabled"]),
        keep_rays_on_gpu=(getattr(rt_dev, "type", "cpu") == "cuda"),
        i_telemetry=50,
        i_print=200,
        i_img=500,
        i_weights=1000,
        render_only=bool(RENDER_ONLY),
        render_test=bool(RENDER_TEST),
        run_extract_mesh=bool(RUN_EXTRACT_MESH),
        early_stop_patience=patience,
        early_stop_min_delta=float(EARLY_STOP_MIN_DELTA),
    )
    if "no_batching" in overrides and "use_batching" not in overrides:
        params["use_batching"] = not bool(overrides.pop("no_batching"))
    params.update(overrides)
    return NeRFConfig(**params)


def write_nerf_txt_config(
    path: str | os.PathLike | NeRFConfig | dict | None = None,
    cfg: NeRFConfig | dict | str | os.PathLike | None = None,
    *,
    preset: str | None = None,
    **overrides,
) -> str:
    """Write a NeRFConfig (or preset + overrides) to an upstream-compatible `key = value` `.txt` file."""
    presets = {
        "dslr_big": lambda: make_llff_config(
            os.path.join(WORK_DIR, "data/dslr_big"),
            expname="dslr_big",
            factor=2,
            training_iterations=100000,
            spherify=True,
        ),
        "fern": lambda: make_llff_config(
            os.path.join(WORK_DIR, "data/nerf_llff_data/fern"),
            expname="fern_test",
            factor=8,
            spherify=False,
        ),
        "lego": lambda: make_blender_config(
            os.path.join(WORK_DIR, "data/nerf_synthetic/lego"),
            expname="blender_paper_lego",
            half_res=True,
            white_bkgd=True,
        ),
        "llff": lambda: make_llff_config(os.path.join(WORK_DIR, "data/scene")),
        "blender": lambda: make_blender_config(os.path.join(WORK_DIR, "data/blender_scene")),
        "demo": lambda: make_demo_config(),
    }

    out_path = None
    src_cfg = None
    resolved_preset = preset

    if isinstance(path, (NeRFConfig, dict)):
        src_cfg = path
        if isinstance(cfg, (str, os.PathLike)):
            out_path = cfg
    elif isinstance(path, (str, os.PathLike)):
        out_path = path
        if isinstance(cfg, (NeRFConfig, dict)):
            src_cfg = cfg
        elif isinstance(cfg, str) and cfg in presets and resolved_preset is None:
            resolved_preset = cfg

    if out_path is None:
        raise ValueError("write_nerf_txt_config requires an output file path.")
    out_path_str = os.fspath(out_path)

    if isinstance(src_cfg, NeRFConfig):
        cfg_dict = asdict(src_cfg)
    elif isinstance(src_cfg, dict):
        cfg_dict = dict(src_cfg)
    elif resolved_preset is not None:
        if resolved_preset not in presets:
            raise ValueError(f"Unknown preset '{resolved_preset}'. Choose from {sorted(presets)}.")
        cfg_dict = asdict(presets[resolved_preset]())
    else:
        cfg_dict = asdict(NeRFConfig())

    if "no_batching" in overrides and "use_batching" not in overrides:
        cfg_dict["use_batching"] = not bool(overrides.pop("no_batching"))
    cfg_dict.update(overrides)

    parent = os.path.dirname(os.path.abspath(out_path_str))
    if parent:
        os.makedirs(parent, exist_ok=True)

    with open(out_path_str, "w", encoding="utf-8") as fh:
        fh.write("# Annoted NeRF Project Configuration\n")
        for key, val in cfg_dict.items():
            if isinstance(val, tuple):
                val_str = ",".join(str(x) for x in val) if val else "()"
            elif val is None:
                val_str = "None"
            else:
                val_str = str(val)
            fh.write(f"{key} = {val_str}\n")
    return out_path_str


def load_nerf_txt_config(
    path: str | os.PathLike,
    base_cfg: NeRFConfig | None = None,
    rt_info: dict | None = None,
    *,
    as_dataclass: bool = False,
    **overrides,
) -> dict | NeRFConfig:
    """Load an upstream `nerf-pytorch` or Annoted NeRF `.txt` config file into a typed dict (or `NeRFConfig`)."""
    cfg_path = os.fspath(path)
    if not os.path.isfile(cfg_path):
        raise FileNotFoundError(f"NeRF config file not found: {cfg_path}")

    def _parse_bool(raw: str) -> bool:
        low = raw.strip().lower()
        if low in ("1", "true", "yes", "on"):
            return True
        if low in ("0", "false", "no", "off"):
            return False
        raise ValueError(f"Cannot parse boolean value from '{raw}'")

    def _strip_quotes(raw: str) -> str:
        s = raw.strip()
        if len(s) >= 2 and ((s[0] == s[-1] == '"') or (s[0] == s[-1] == "'")):
            return s[1:-1]
        return s

    raw_entries: dict[str, str] = {}
    with open(cfg_path, "r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.split("#", 1)[0].strip()
            if not line:
                continue
            if "=" in line:
                k, v = [p.strip() for p in line.split("=", 1)]
            else:
                parts = line.split(None, 1)
                k = parts[0].strip()
                v = parts[1].strip() if len(parts) > 1 else "True"
            k = k.lstrip("-")
            raw_entries[k] = _strip_quotes(v)

    cap_mod = globals().get("configargparse")
    if cap_mod is not None and not raw_entries:
        parser = cap_mod.ArgumentParser(ignore_unknown_config_file_keys=True)
        parser.add_argument("--config", is_config_file=True)
        parsed_ns, _ = parser.parse_known_args(["--config", cfg_path])
        for k, v in vars(parsed_ns).items():
            if k != "config" and v is not None:
                raw_entries[k] = str(v)

    bool_fields = {
        "use_viewdirs", "pad_embed_to_16", "use_appearance_embed", "white_bkgd",
        "lindisp", "no_ndc", "scene_contraction", "use_occupancy_grid", "refine_poses",
        "premultiply_alpha", "balance_fg_bg_rays",
        "use_batching", "keep_rays_on_gpu", "use_amp", "use_compile", "use_fused_adam",
        "no_reload", "spherify", "auto_scene_geometry", "auto_scale_lrate_decay",
        "undistort_images", "path_zflat", "use_xz_spiral",
        "half_res", "auto_run_colmap", "restore_best_on_finish", "render_only",
        "render_test", "run_extract_mesh",
    }
    int_fields = {
        "netdepth", "netwidth", "netdepth_fine", "netwidth_fine", "i_embed",
        "multires", "multires_views", "appearance_dim", "N_samples", "N_importance",
        "occ_resolution", "occ_warmup_iters", "occ_update_interval", "chunk",
        "netchunk", "render_factor", "training_iterations", "N_rand", "lrate_decay",
        "lr_warmup_steps", "distortion_warmup_iters", "precrop_iters", "factor",
        "llffhold", "testskip",
        "i_telemetry", "i_print", "i_img", "i_weights", "i_testset", "i_video",
        "max_keep_ckpts", "val_num_views", "early_stop_patience",
        "orbit_render_factor", "video_num_frames", "video_fps",
    }
    float_fields = {
        "hash_bound", "perturb", "raw_noise_std", "occ_bound", "occ_thre",
        "lrate", "lr_warmup_init_factor", "grad_clip_norm", "opacity_loss_weight",
        "distortion_loss_weight", "fg_alpha_threshold", "disp_opacity_threshold",
        "pose_lr", "precrop_frac", "bd_factor",
        "early_stop_min_delta",
    }

    parsed_fields: dict = {}
    for k, v in raw_entries.items():
        if k == "no_batching":
            if "use_batching" not in raw_entries:
                parsed_fields["use_batching"] = not _parse_bool(v)
            continue
        if k == "N_iters":
            if "training_iterations" not in raw_entries:
                parsed_fields["training_iterations"] = int(float(v))
            continue
        if k == "skips":
            cleaned = v.strip().strip("()[]")
            if not cleaned:
                parsed_fields["skips"] = ()
            else:
                parsed_fields["skips"] = tuple(int(tok.strip()) for tok in cleaned.split(",") if tok.strip())
            continue
        if k == "bad_bg_img_ids":
            parsed_fields["bad_bg_img_ids"] = _parse_int_id_list(v)
            continue
        if k in ("ft_path", "i_val"):
            if v in ("None", "none", "null", ""):
                parsed_fields[k] = None
            else:
                parsed_fields[k] = int(float(v)) if k == "i_val" else v
            continue
        if k == "spherify" and v.strip().lower() == "auto":
            parsed_fields["spherify"] = "auto"
            continue
        if k in bool_fields:
            parsed_fields[k] = _parse_bool(v)
        elif k in int_fields:
            parsed_fields[k] = int(float(v))
        elif k in float_fields:
            parsed_fields[k] = float(v)
        else:
            parsed_fields[k] = v

    if "no_batching" in overrides and "use_batching" not in overrides:
        overrides["use_batching"] = not bool(overrides.pop("no_batching"))

    valid_cfg_fields = {f.name for f in fields(NeRFConfig)}
    extra_keys = {k: v for k, v in parsed_fields.items() if k not in valid_cfg_fields}
    known_parsed = {k: v for k, v in parsed_fields.items() if k in valid_cfg_fields}

    if base_cfg is not None:
        merged = asdict(base_cfg)
    else:
        ds_type = str(overrides.get("dataset_type", known_parsed.get("dataset_type", "llff")))
        datadir_hint = str(overrides.get("datadir", known_parsed.get("datadir", os.path.join(WORK_DIR, "data/scene"))))
        if ds_type == "blender":
            merged = asdict(make_blender_config(datadir_hint, rt_info=rt_info))
        elif ds_type == "synthetic_demo":
            merged = asdict(make_demo_config(rt_info=rt_info))
        else:
            raw_sph = known_parsed.get("spherify", False if "spherify" not in known_parsed and ds_type == "llff" and len(known_parsed) < 30 else True)
            sph = "auto" if str(raw_sph).strip().lower() == "auto" else bool(raw_sph)
            merged = asdict(make_llff_config(datadir_hint, spherify=sph, rt_info=rt_info))
            merged["dataset_type"] = ds_type

    if str(known_parsed.get("spherify", "")).strip().lower() == "auto":
        known_parsed["spherify"] = False
        known_parsed.setdefault("auto_scene_geometry", True)
    if str(overrides.get("spherify", "")).strip().lower() == "auto":
        overrides["spherify"] = False
        overrides.setdefault("auto_scene_geometry", True)

    merged.update(known_parsed)
    known_overrides = {k: v for k, v in overrides.items() if k in valid_cfg_fields}
    extra_overrides = {k: v for k, v in overrides.items() if k not in valid_cfg_fields}
    merged.update(known_overrides)
    cfg_obj = NeRFConfig(**merged)
    if as_dataclass:
        return cfg_obj
    out_dict = asdict(cfg_obj)
    out_dict.update(extra_keys)
    out_dict.update(extra_overrides)
    return out_dict
