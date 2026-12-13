"""Even-dimension MP4 video exporter and self-contained interactive 2D 360/forward HTML viewer."""

from __future__ import annotations

import base64
import html
import importlib.util
import io
import json
import os
import sys

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, features as pil_features

from .metrics import to8b
from .rendering import normalize_disparity_maps


def _write_mp4_safe(path: str, frames_u8: np.ndarray, fps: int = 30) -> str:
    """Write uint8 RGB/grayscale frame sequence to MP4 with even-dimension edge padding."""
    arr = np.asarray(frames_u8, dtype=np.uint8)
    if arr.ndim == 3:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    if arr.ndim != 4 or arr.shape[0] == 0:
        raise ValueError(f"_write_mp4_safe expected non-empty (T, H, W, C) frames, got {arr.shape}")
    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    elif arr.shape[-1] > 3:
        arr = arr[..., :3]
    h, w = int(arr.shape[1]), int(arr.shape[2])
    pad_h = h % 2
    pad_w = w % 2
    if pad_h or pad_w:
        arr = np.pad(arr, ((0, 0), (0, pad_h), (0, pad_w), (0, 0)), mode="edge")
    parent_dir = os.path.dirname(os.path.abspath(path))
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    imageio.mimwrite(path, list(arr), fps=int(fps), quality=8, macro_block_size=1)
    return path


def export_render_videos(
    rgbs: np.ndarray,
    disps: np.ndarray,
    output_dir: str,
    prefix: str = "render",
    fps: int = 30,
) -> dict:
    os.makedirs(output_dir, exist_ok=True)
    disps_norm = normalize_disparity_maps(disps)

    rgb_path = os.path.join(output_dir, f"{prefix}_rgb.mp4")
    disp_path = os.path.join(output_dir, f"{prefix}_disp.mp4")
    heatmap_path = os.path.join(output_dir, f"{prefix}_disp_heatmap.mp4")

    disp_frames_u8 = np.repeat(to8b(disps_norm)[..., None], 3, axis=-1)
    heat_frames = np.stack([np.uint8(plt.cm.inferno(d)[:, :, :3] * 255) for d in disps_norm], axis=0)

    _write_mp4_safe(rgb_path, to8b(rgbs), fps=fps)
    _write_mp4_safe(disp_path, disp_frames_u8, fps=fps)
    _write_mp4_safe(heatmap_path, heat_frames, fps=fps)
    return {"rgb": rgb_path, "disp": disp_path, "disp_heatmap": heatmap_path, "heat_frames": heat_frames}


def _viewer_to_uint8_rgb(frame: np.ndarray) -> np.ndarray:
    arr = np.asarray(frame)
    if arr.dtype != np.uint8:
        max_val = float(np.max(arr)) if arr.size > 0 else 1.0
        scale = 255.0 if np.issubdtype(arr.dtype, np.floating) and max_val <= 1.0 else 1.0
        arr = np.clip(arr.astype(np.float32) * scale, 0.0, 255.0).astype(np.uint8)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    elif arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    elif arr.shape[-1] > 3:
        arr = arr[..., :3]
    return np.ascontiguousarray(arr)


def _viewer_resolve_image_format(image_format: str) -> str:
    fmt = (image_format or "auto").lower()
    if fmt == "auto":
        return "webp" if pil_features.check("webp") else "jpeg"
    if fmt not in ("webp", "jpeg"):
        raise ValueError(f"Unsupported image_format '{image_format}'. Choose 'auto', 'webp', or 'jpeg'.")
    if fmt == "webp" and not pil_features.check("webp"):
        return "jpeg"
    return fmt


def _viewer_flatten_grid_frames(frames, num_rows: int | None = None, num_cols: int | None = None):
    if isinstance(frames, np.ndarray) and frames.ndim == 5:
        rows, cols = int(frames.shape[0]), int(frames.shape[1])
        return [frames[r, c] for r in range(rows) for c in range(cols)], rows, cols

    # Handle 2D grid of grayscale/disparity frames shaped (rows, cols, H, W)
    if isinstance(frames, np.ndarray) and frames.ndim == 4:
        is_2d_gray_grid = False
        if num_rows is not None and num_cols is not None:
            if int(frames.shape[0]) == int(num_rows) and int(frames.shape[1]) == int(num_cols):
                is_2d_gray_grid = True
        elif frames.shape[-1] not in (1, 3, 4):
            is_2d_gray_grid = True
        if is_2d_gray_grid:
            rows, cols = int(frames.shape[0]), int(frames.shape[1])
            return [frames[r, c] for r in range(rows) for c in range(cols)], rows, cols

    seq = list(frames)
    if not seq:
        raise ValueError("Cannot build 360 viewer from empty frames.")

    if isinstance(seq[0], (list, tuple)) or (isinstance(seq[0], np.ndarray) and seq[0].ndim == 4):
        rows = len(seq)
        cols = len(seq[0])
        flat = []
        for row in seq:
            row_seq = list(row)
            if len(row_seq) != cols:
                raise ValueError("All elevation rows must contain the same number of azimuth views.")
            flat.extend(row_seq)
        return flat, rows, cols

    total = len(seq)
    if num_rows is not None and num_rows > 1:
        if num_cols is not None:
            if int(num_rows) * int(num_cols) != total:
                raise ValueError(f"Expected {int(num_rows) * int(num_cols)} frames, got {total}.")
        else:
            if total % num_rows != 0:
                raise ValueError(f"Frame count {total} is not divisible by num_rows={num_rows}.")
            num_cols = total // num_rows
        return seq, int(num_rows), int(num_cols)

    if num_cols is not None and int(num_cols) != total:
        raise ValueError(f"Expected {int(num_cols)} frames, got {total}.")

    return seq, 1, total


def _viewer_encode_frames_data_uris(frames, quality: int = 84, image_format: str = "auto"):
    if len(frames) == 0:
        raise ValueError("Cannot build 360 viewer from 0 frames.")
    codec = _viewer_resolve_image_format(image_format)
    mime = "image/webp" if codec == "webp" else "image/jpeg"
    pil_fmt = "WEBP" if codec == "webp" else "JPEG"
    resample = Image.Resampling.LANCZOS if hasattr(Image, "Resampling") else Image.LANCZOS

    encoded = []
    target_w = target_h = 0
    for idx, frame in enumerate(frames):
        img = Image.fromarray(_viewer_to_uint8_rgb(frame), mode="RGB")
        if idx == 0:
            target_w, target_h = img.size
        elif img.size != (target_w, target_h):
            img = img.resize((target_w, target_h), resample)
        buf = io.BytesIO()
        if codec == "webp":
            img.save(buf, format=pil_fmt, quality=int(quality), method=4)
        else:
            img.save(buf, format=pil_fmt, quality=int(quality), optimize=True)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        encoded.append(f"data:{mime};base64,{b64}")
    return encoded, target_w, target_h, codec


def build_interactive_360_html(
    rgb_grid: np.ndarray,
    output_html: str,
    disp_grid: np.ndarray | None = None,
    elevation_angles_deg: list[float] | tuple[float, ...] | None = None,
    title: str = "NeRF 360° View",
    quality: int = 84,
    pingpong: bool | None = None,
    image_format: str = "auto",
    is_360: bool = True,
    yaw_range_deg: float = 25.0,
    pan_enabled: bool = True,
    horizontal_label: str | None = None,
    elevations_deg: list[float] | tuple[float, ...] | None = None,
    num_rows: int | None = None,
    num_cols: int | None = None,
) -> str:
    if sys.modules.get("export_360_viewer", 0) is not None and importlib.util.find_spec("export_360_viewer") is not None:
        try:
            from export_360_viewer import save_360_viewer
            return save_360_viewer(
                rgb_grid,
                output_html,
                disp_frames=disp_grid,
                title=title,
                quality=quality,
                pingpong=pingpong,
                elevation_angles_deg=elevation_angles_deg,
                num_rows=num_rows,
                num_cols=num_cols,
                image_format=image_format,
                is_360=is_360,
                yaw_range_deg=yaw_range_deg,
                pan_enabled=pan_enabled,
                horizontal_label=horizontal_label,
                elevations_deg=elevations_deg,
            )
        except ImportError:
            pass

    rgb_flat, rows, cols = _viewer_flatten_grid_frames(rgb_grid, num_rows=num_rows, num_cols=num_cols)
    rgb_urls, width, height, codec = _viewer_encode_frames_data_uris(rgb_flat, quality=quality, image_format=image_format)

    disp_urls = []
    if disp_grid is not None:
        disp_flat, d_rows, d_cols = _viewer_flatten_grid_frames(disp_grid, num_rows=rows, num_cols=cols)
        if len(disp_flat) > 0:
            if (d_rows, d_cols) != (rows, cols) or len(disp_flat) != len(rgb_flat):
                raise ValueError(
                    f"RGB grid ({rows}x{cols}={len(rgb_flat)}) does not match disparity grid ({d_rows}x{d_cols}={len(disp_flat)})."
                )
            disp_urls, _, _, _ = _viewer_encode_frames_data_uris(disp_flat, quality=quality, image_format=codec)

    resolved_elevations = elevation_angles_deg if elevation_angles_deg is not None else elevations_deg
    if resolved_elevations is not None:
        elev_list = [float(a) for a in resolved_elevations]
        if len(elev_list) != rows:
            raise ValueError(f"elevation_angles_deg length ({len(elev_list)}) must equal rows ({rows}).")
    elif rows == 1:
        elev_list = [0.0]
    else:
        elev_list = [float(x) for x in np.linspace(-20.0, 20.0, rows)]

    effective_pingpong = (not is_360) if pingpong is None else bool(pingpong)
    h_label = horizontal_label if horizontal_label is not None else ("Azimuth" if is_360 else "Yaw")
    yaw_lim = abs(float(yaw_range_deg))
    init_row = rows // 2
    init_col = 0 if is_360 else (cols // 2)

    if is_360:
        init_deg_text = f"{round((init_col / max(cols, 1)) * 360)}°"
    elif cols <= 1:
        init_deg_text = "0°"
    else:
        init_yaw = round(-yaw_lim + (init_col / (cols - 1)) * (2.0 * yaw_lim))
        init_deg_text = f"{'+' if init_yaw > 0 else ''}{init_yaw}°"

    if rows > 1:
        init_pitch = round(elev_list[init_row])
        init_badge_text = f"{h_label} {init_deg_text} · Pitch {'+' if init_pitch >= 0 else ''}{init_pitch}°"
    else:
        init_badge_text = f"View {init_col + 1} / {cols} · {h_label} {init_deg_text}"

    def _safe_json(obj) -> str:
        return json.dumps(obj).replace("</", "<\\/")

    pan_hint = " · Shift/right-drag or Pan to pan when zoomed" if pan_enabled else ""
    if rows > 1:
        hint_text = "Drag up/down & left/right to orbit · Scroll/pinch to zoom" + pan_hint
    else:
        hint_text = (
            "Drag or swipe left/right to orbit 360° · Scroll/pinch to zoom" + pan_hint
            if is_360
            else "Drag or swipe left/right to orbit · Scroll/pinch to zoom" + pan_hint
        )

    h_key_label = "azimuth" if is_360 else "yaw"
    pan_key_label = " · Shift/right-drag pan" if pan_enabled else ""
    footer_keys = (
        f"Keys: ←/→ {h_key_label} · ↑/↓ pitch · +/- zoom{pan_key_label} · Space auto-spin · R reset"
        if rows > 1
        else f"Keys: ←/→ step · +/- zoom{pan_key_label} · Space auto-spin · R reset"
    )
    loop_label = "Mode: Bounce" if effective_pingpong else ("Mode: 360° Loop" if is_360 else "Mode: Clamp")

    template = '''<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1, user-scalable=no" />
  <title>{title_html} — {viewer_subtitle}</title>
  <style>
    :root {{
      --bg: #0d1117;
      --panel: #161b22;
      --border: #30363d;
      --text: #e6edf3;
      --muted: #8b949e;
      --accent: #58a6ff;
      --accent-soft: rgba(88, 166, 255, 0.16);
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      min-height: 100vh;
      background: radial-gradient(circle at top, #171e29 0%, var(--bg) 65%);
      color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      padding: 16px;
      gap: 12px;
    }}
    .card {{
      width: min(900px, 100%);
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 16px;
      box-shadow: 0 20px 60px rgba(0, 0, 0, 0.45);
      display: flex;
      flex-direction: column;
      gap: 12px;
    }}
    .header {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
    }}
    .title {{
      font-size: 16px;
      font-weight: 600;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
    }}
    .badge {{
      font-size: 12px;
      font-weight: 500;
      color: var(--accent);
      background: var(--accent-soft);
      border: 1px solid rgba(88, 166, 255, 0.35);
      border-radius: 999px;
      padding: 2px 10px;
      font-variant-numeric: tabular-nums;
    }}
    .stage {{
      position: relative;
      width: 100%;
      height: min(68vh, 620px);
      background: #05070a;
      border: 1px solid var(--border);
      border-radius: 12px;
      overflow: hidden;
      display: flex;
      align-items: center;
      justify-content: center;
      cursor: grab;
      touch-action: none;
      user-select: none;
      -webkit-user-select: none;
    }}
    .card:fullscreen .stage {{ height: calc(100vh - 190px); }}
    .stage.dragging {{ cursor: grabbing; }}
    .stage.pan-ready {{ cursor: move; }}
    .stage.panning {{ cursor: grabbing; }}
    canvas {{
      display: block;
      width: 100%;
      height: 100%;
      object-fit: contain;
      pointer-events: none;
      transform-origin: center center;
      transition: transform 0.04s linear;
    }}
    canvas.panning {{ transition: none; }}
    .hint {{
      position: absolute;
      bottom: 12px;
      left: 50%;
      transform: translateX(-50%);
      background: rgba(13, 17, 23, 0.8);
      border: 1px solid rgba(255, 255, 255, 0.14);
      backdrop-filter: blur(6px);
      color: var(--text);
      font-size: 12px;
      padding: 5px 12px;
      border-radius: 999px;
      pointer-events: none;
      transition: opacity 0.35s ease;
      white-space: nowrap;
    }}
    .hint.hidden {{ opacity: 0; }}
    .scrubbers {{
      display: flex;
      flex-direction: column;
      gap: 6px;
    }}
    .scrubber-row {{
      display: flex;
      align-items: center;
      gap: 10px;
      font-size: 12px;
      color: var(--muted);
    }}
    .scrubber-row span {{ min-width: 58px; }}
    .scrubber-row input[type="range"] {{
      flex: 1;
      accent-color: var(--accent);
      cursor: pointer;
    }}
    .controls {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
    }}
    .btn-group {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 6px;
    }}
    button {{
      appearance: none;
      background: #21262d;
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 7px 11px;
      font-size: 13px;
      font-weight: 500;
      cursor: pointer;
      transition: background 0.15s ease, border-color 0.15s ease;
    }}
    button:hover {{ background: #2b313a; border-color: #484f58; }}
    button.active {{
      background: var(--accent-soft);
      border-color: var(--accent);
      color: var(--accent);
    }}
    .slider-label {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      font-size: 12px;
      color: var(--muted);
    }}
    .slider-label input {{ width: 80px; accent-color: var(--accent); }}
    .zoom-badge {{
      font-size: 12px;
      color: var(--muted);
      min-width: 38px;
      text-align: center;
      font-variant-numeric: tabular-nums;
    }}
    .footer-note {{
      font-size: 12px;
      color: var(--muted);
      text-align: center;
    }}
  </style>
</head>
<body>
  <div class="card" id="viewerCard">
    <div class="header">
      <div class="title">
        <span>{title_html}</span>
        <span class="badge" id="angleBadge">{init_badge_text}</span>
      </div>
      <div class="btn-group">
        <button id="modeRgbBtn" class="active" type="button" style="display:{disp_display};">RGB</button>
        <button id="modeDispBtn" type="button" style="display:{disp_display};">Disparity</button>
        <button id="fsBtn" type="button">Fullscreen</button>
      </div>
    </div>

    <div class="stage" id="stage" aria-label="Drag or swipe in any direction to orbit, scroll or pinch to zoom">
      <canvas id="canvas" width="{width}" height="{height}"></canvas>
      <div class="hint" id="hint">{hint_text}</div>
    </div>

    <div class="scrubbers">
      <div class="scrubber-row">
        <span>{horiz_label_html}</span>
        <input id="azScrubber" type="range" min="0" max="{max_col}" value="{init_col}" step="1" aria-label="Horizontal {horiz_label_html} angle" />
      </div>
      <div class="scrubber-row" style="display:{pitch_display};">
        <span>Pitch</span>
        <input id="elScrubber" type="range" min="0" max="{max_row}" value="{init_row}" step="1" aria-label="Vertical pitch elevation" />
      </div>
    </div>

    <div class="controls">
      <div class="btn-group">
        <button id="playBtn" type="button">▶ Auto-Spin</button>
        <button id="loopBtn" type="button">{loop_label}</button>
        <button id="resetBtn" type="button">Reset</button>
      </div>
      <div class="btn-group">
        <button id="panBtn" type="button" style="display:{pan_display};" aria-pressed="false" title="Toggle pan mode when zoomed (or Shift+drag / right-drag)">Pan</button>
        <button id="zoomOutBtn" type="button" aria-label="Zoom out">−</button>
        <span class="zoom-badge" id="zoomBadge">1.0×</span>
        <button id="zoomInBtn" type="button" aria-label="Zoom in">+</button>
        <label class="slider-label">
          Sens
          <input id="sensInput" type="range" min="0.4" max="2.5" step="0.1" value="1.1" />
        </label>
      </div>
    </div>

    <div class="footer-note">
      {footer_keys} · {width}×{height} · {rows}×{cols} ({total_views} views, {codec_label})
    </div>
  </div>

  <script>
    (() => {{
      const RGB_URLS = {rgb_json};
      const DISP_URLS = {disp_json};
      const ROWS = {rows};
      const COLS = {cols};
      const ELEV_DEGS = {elev_json};
      const IS_360 = {is_360_js};
      const YAW_RANGE_DEG = {yaw_range_js};
      const PAN_ENABLED = {pan_enabled_js};
      const HORIZ_LABEL = {horiz_label_json};
      const TOTAL = RGB_URLS.length;

      const stage = document.getElementById("stage");
      const canvas = document.getElementById("canvas");
      const ctx = canvas.getContext("2d");
      const hint = document.getElementById("hint");
      const badge = document.getElementById("angleBadge");
      const azScrubber = document.getElementById("azScrubber");
      const elScrubber = document.getElementById("elScrubber");
      const playBtn = document.getElementById("playBtn");
      const loopBtn = document.getElementById("loopBtn");
      const resetBtn = document.getElementById("resetBtn");
      const panBtn = document.getElementById("panBtn");
      const zoomInBtn = document.getElementById("zoomInBtn");
      const zoomOutBtn = document.getElementById("zoomOutBtn");
      const zoomBadge = document.getElementById("zoomBadge");
      const modeRgbBtn = document.getElementById("modeRgbBtn");
      const modeDispBtn = document.getElementById("modeDispBtn");
      const sensInput = document.getElementById("sensInput");
      const fsBtn = document.getElementById("fsBtn");
      const viewerCard = document.getElementById("viewerCard");

      const INIT_ROW = Math.floor(ROWS / 2);
      const INIT_COL = IS_360 ? 0 : Math.floor(COLS / 2);
      const state = {{
        phaseX: INIT_COL,
        phaseY: INIT_ROW,
        velX: 0,
        velY: 0,
        spinDir: 1,
        zoom: 1.0,
        panX: 0,
        panY: 0,
        panMode: false,
        dragAction: "orbit",
        mode: "rgb",
        autoSpin: false,
        pingpong: {pingpong_js},
        pointers: new Map(),
        pinchDist: 0,
        pinchMidX: 0,
        pinchMidY: 0,
        lastX: 0,
        lastY: 0,
        lastTime: 0,
      }};

      let rgbImgs = [];
      let dispImgs = [];
      const preload = (urls) => urls.map((src, idx) => {{
        const im = new Image();
        im.onload = () => {{
          if (idx === currentFlatIndex()) draw();
        }};
        im.src = src;
        return im;
      }});
      rgbImgs = preload(RGB_URLS);
      dispImgs = DISP_URLS.length === TOTAL ? preload(DISP_URLS) : [];

      function periodX() {{
        if (COLS <= 1) return 1;
        return state.pingpong ? 2 * (COLS - 1) : COLS;
      }}

      function normalizePhaseX(raw) {{
        if (COLS <= 1) return 0;
        const p = periodX();
        return ((raw % p) + p) % p;
      }}

      function clampX(raw) {{
        if (COLS <= 1) return 0;
        return Math.min(COLS - 1, Math.max(0, raw));
      }}

      function clampY(raw) {{
        if (ROWS <= 1) return 0;
        return Math.min(ROWS - 1, Math.max(0, raw));
      }}

      function currentCol() {{
        if (COLS <= 1) return 0;
        if (!IS_360) return Math.min(COLS - 1, Math.max(0, Math.round(state.phaseX)));
        const p = normalizePhaseX(state.phaseX);
        const f = !state.pingpong ? p : (p < COLS ? p : periodX() - p);
        return Math.min(COLS - 1, Math.max(0, Math.round(f) % COLS));
      }}

      function currentRow() {{
        return Math.min(ROWS - 1, Math.max(0, Math.round(state.phaseY)));
      }}

      function currentFlatIndex() {{
        return currentRow() * COLS + currentCol();
      }}

      function clampPan(px, py) {{
        if (state.zoom <= 1.001) return [0, 0];
        const sw = stage.clientWidth || canvas.clientWidth || 1;
        const sh = stage.clientHeight || canvas.clientHeight || 1;
        const iw = canvas.width || sw;
        const ih = canvas.height || sh;
        const fit = Math.min(sw / iw, sh / ih);
        const rw = iw * fit;
        const rh = ih * fit;
        const maxX = Math.max(0, (rw * state.zoom - sw) * 0.5);
        const maxY = Math.max(0, (rh * state.zoom - sh) * 0.5);
        return [
          Math.min(maxX, Math.max(-maxX, px)),
          Math.min(maxY, Math.max(-maxY, py)),
        ];
      }}

      function applyViewTransform(nextZoom, nextPanX, nextPanY) {{
        state.zoom = Math.min(3.0, Math.max(1.0, nextZoom));
        const [cx, cy] = clampPan(nextPanX, nextPanY);
        state.panX = cx;
        state.panY = cy;
        canvas.style.transform = `translate(${{state.panX.toFixed(2)}}px, ${{state.panY.toFixed(2)}}px) scale(${{state.zoom.toFixed(3)}})`;
        zoomBadge.textContent = `${{state.zoom.toFixed(1)}}×`;
      }}

      function applyZoom(nextZoom) {{
        applyViewTransform(nextZoom, state.panX, state.panY);
      }}

      function formatHorizontalDeg(col) {{
        if (IS_360) {{
          return `${{Math.round((col / Math.max(COLS, 1)) * 360)}}°`;
        }}
        if (COLS <= 1) return "0°";
        const yaw = Math.round(-YAW_RANGE_DEG + (col / (COLS - 1)) * (2 * YAW_RANGE_DEG));
        return `${{yaw > 0 ? "+" : ""}}${{yaw}}°`;
      }}

      function draw() {{
        const r = currentRow();
        const c = currentCol();
        const flatIdx = r * COLS + c;
        const pool = state.mode === "disp" && dispImgs.length === TOTAL ? dispImgs : rgbImgs;
        const im = pool[flatIdx];
        if (im && im.complete && im.naturalWidth > 0) {{
          ctx.drawImage(im, 0, 0, canvas.width, canvas.height);
        }}
        const degText = formatHorizontalDeg(c);
        if (ROWS > 1) {{
          const pitchDeg = Math.round(ELEV_DEGS[r] ?? 0);
          badge.textContent = `${{HORIZ_LABEL}} ${{degText}} · Pitch ${{pitchDeg >= 0 ? "+" : ""}}${{pitchDeg}}°`;
        }} else {{
          badge.textContent = `View ${{c + 1}} / ${{COLS}} · ${{HORIZ_LABEL}} ${{degText}}`;
        }}
        azScrubber.value = String(c);
        elScrubber.value = String(r);
      }}

      function stepTo(nextX, nextY) {{
        if (IS_360) {{
          state.phaseX = normalizePhaseX(nextX);
        }} else {{
          state.phaseX = clampX(nextX);
          if (state.phaseX <= 0 || state.phaseX >= COLS - 1) state.velX = 0;
        }}
        state.phaseY = clampY(nextY);
        draw();
      }}

      function hideHint() {{
        if (!hint.classList.contains("hidden")) hint.classList.add("hidden");
      }}

      function updatePlayButton() {{
        playBtn.textContent = state.autoSpin ? "❚❚ Pause" : "▶ Auto-Spin";
        playBtn.classList.toggle("active", state.autoSpin);
      }}

      function pointerPairDistance() {{
        const pts = Array.from(state.pointers.values());
        if (pts.length < 2) return 0;
        return Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
      }}

      function pointerPairMidpoint() {{
        const pts = Array.from(state.pointers.values());
        if (pts.length < 2) return {{ x: 0, y: 0 }};
        return {{ x: (pts[0].x + pts[1].x) * 0.5, y: (pts[0].y + pts[1].y) * 0.5 }};
      }}

      if (PAN_ENABLED) {{
        stage.addEventListener("contextmenu", (e) => e.preventDefault());
      }}

      stage.addEventListener("pointerdown", (e) => {{
        hideHint();
        if (e.button === 1 && PAN_ENABLED) e.preventDefault();
        state.pointers.set(e.pointerId, {{ x: e.clientX, y: e.clientY }});
        state.autoSpin = false;
        updatePlayButton();
        state.velX = 0;
        state.velY = 0;
        state.lastX = e.clientX;
        state.lastY = e.clientY;
        state.lastTime = performance.now();
        if (state.pointers.size === 2) {{
          state.pinchDist = pointerPairDistance();
          const mid = pointerPairMidpoint();
          state.pinchMidX = mid.x;
          state.pinchMidY = mid.y;
          stage.classList.remove("panning");
          canvas.classList.remove("panning");
          stage.classList.add("dragging");
        }} else if (state.pointers.size === 1) {{
          const wantsPan = PAN_ENABLED && (state.panMode || e.shiftKey || e.button === 1 || e.button === 2);
          state.dragAction = wantsPan ? "pan" : "orbit";
          if (wantsPan) {{
            stage.classList.add("panning");
            canvas.classList.add("panning");
          }} else {{
            stage.classList.add("dragging");
          }}
        }}
        stage.setPointerCapture(e.pointerId);
      }});

      stage.addEventListener("pointermove", (e) => {{
        if (!state.pointers.has(e.pointerId)) return;
        state.pointers.set(e.pointerId, {{ x: e.clientX, y: e.clientY }});
        if (state.pointers.size >= 2) {{
          const d = pointerPairDistance();
          const mid = pointerPairMidpoint();
          let nextZoom = state.zoom;
          if (state.pinchDist > 8 && d > 8) {{
            nextZoom = state.zoom * (d / state.pinchDist);
          }}
          const nextPanX = PAN_ENABLED ? state.panX + (mid.x - state.pinchMidX) : state.panX;
          const nextPanY = PAN_ENABLED ? state.panY + (mid.y - state.pinchMidY) : state.panY;
          applyViewTransform(nextZoom, nextPanX, nextPanY);
          state.pinchDist = d;
          state.pinchMidX = mid.x;
          state.pinchMidY = mid.y;
          return;
        }}
        const now = performance.now();
        const dx = e.clientX - state.lastX;
        const dy = e.clientY - state.lastY;
        if (state.dragAction === "pan" && PAN_ENABLED) {{
          state.velX = 0;
          state.velY = 0;
          applyViewTransform(state.zoom, state.panX + dx, state.panY + dy);
          state.lastX = e.clientX;
          state.lastY = e.clientY;
          state.lastTime = now;
          return;
        }}
        const dt = Math.max(now - state.lastTime, 8);
        const w = Math.max(stage.clientWidth, 240);
        const h = Math.max(stage.clientHeight, 240);
        const sens = parseFloat(sensInput.value) || 1.1;

        const dCols = -(dx / w) * COLS * sens;
        const dRows = ROWS > 1 ? (dy / h) * (ROWS * 1.4) * sens : 0;
        stepTo(state.phaseX + dCols, state.phaseY + dRows);

        state.velX = 0.65 * state.velX + 0.35 * ((dCols / dt) * 16.67);
        state.velY = 0.65 * state.velY + 0.35 * ((dRows / dt) * 16.67);
        state.lastX = e.clientX;
        state.lastY = e.clientY;
        state.lastTime = now;
      }});

      function endDrag(e) {{
        if (e) {{
          state.pointers.delete(e.pointerId);
          if (stage.hasPointerCapture && stage.hasPointerCapture(e.pointerId)) {{
            stage.releasePointerCapture(e.pointerId);
          }}
        }}
        if (state.pointers.size < 2) state.pinchDist = 0;
        if (state.pointers.size === 1) {{
          const [pt] = Array.from(state.pointers.values());
          state.lastX = pt.x;
          state.lastY = pt.y;
          state.lastTime = performance.now();
          state.dragAction = (PAN_ENABLED && state.panMode) ? "pan" : "orbit";
          stage.classList.toggle("panning", state.dragAction === "pan");
          canvas.classList.toggle("panning", state.dragAction === "pan");
          stage.classList.toggle("dragging", state.dragAction !== "pan");
        }}
        if (state.pointers.size === 0) {{
          state.dragAction = (PAN_ENABLED && state.panMode) ? "pan" : "orbit";
          stage.classList.remove("dragging");
          stage.classList.remove("panning");
          canvas.classList.remove("panning");
        }}
      }}
      stage.addEventListener("pointerup", endDrag);
      stage.addEventListener("pointercancel", endDrag);

      stage.addEventListener("wheel", (e) => {{
        hideHint();
        if (!e.ctrlKey && Math.abs(e.deltaX) > Math.abs(e.deltaY) && Math.abs(e.deltaX) > 0) {{
          e.preventDefault();
          state.autoSpin = false;
          state.velX = 0;
          updatePlayButton();
          const w = Math.max(stage.clientWidth, 240);
          const sens = parseFloat(sensInput.value) || 1.1;
          stepTo(state.phaseX + (e.deltaX / w) * COLS * 0.6 * sens, state.phaseY);
        }} else if (Math.abs(e.deltaY) > 0) {{
          e.preventDefault();
          applyZoom(state.zoom * Math.exp(-e.deltaY * 0.0022));
        }}
      }}, {{ passive: false }});

      stage.addEventListener("dblclick", () => applyViewTransform(1.0, 0, 0));

      azScrubber.addEventListener("input", () => {{
        hideHint();
        state.autoSpin = false;
        state.velX = 0;
        updatePlayButton();
        stepTo(parseInt(azScrubber.value, 10) || 0, state.phaseY);
      }});

      elScrubber.addEventListener("input", () => {{
        hideHint();
        state.velY = 0;
        stepTo(state.phaseX, parseInt(elScrubber.value, 10) || 0);
      }});

      playBtn.addEventListener("click", () => {{
        hideHint();
        state.autoSpin = !state.autoSpin;
        state.velX = 0;
        updatePlayButton();
      }});

      loopBtn.addEventListener("click", () => {{
        const c = currentCol();
        state.pingpong = !state.pingpong;
        state.phaseX = IS_360 ? normalizePhaseX(c) : clampX(c);
        state.velX = 0;
        state.spinDir = 1;
        loopBtn.textContent = state.pingpong ? "Mode: Bounce" : (IS_360 ? "Mode: 360° Loop" : "Mode: Clamp");
        draw();
      }});

      if (panBtn && PAN_ENABLED) {{
        panBtn.addEventListener("click", () => {{
          state.panMode = !state.panMode;
          panBtn.classList.toggle("active", state.panMode);
          panBtn.setAttribute("aria-pressed", state.panMode ? "true" : "false");
          stage.classList.toggle("pan-ready", state.panMode);
        }});
      }}

      resetBtn.addEventListener("click", () => {{
        state.autoSpin = false;
        state.velX = 0;
        state.velY = 0;
        state.spinDir = 1;
        state.panMode = false;
        if (panBtn) {{
          panBtn.classList.remove("active");
          panBtn.setAttribute("aria-pressed", "false");
        }}
        stage.classList.remove("pan-ready");
        updatePlayButton();
        applyViewTransform(1.0, 0, 0);
        stepTo(INIT_COL, INIT_ROW);
      }});

      zoomInBtn.addEventListener("click", () => applyZoom(state.zoom + 0.25));
      zoomOutBtn.addEventListener("click", () => applyZoom(state.zoom - 0.25));

      if (dispImgs.length === TOTAL) {{
        modeRgbBtn.addEventListener("click", () => {{
          state.mode = "rgb";
          modeRgbBtn.classList.add("active");
          modeDispBtn.classList.remove("active");
          draw();
        }});
        modeDispBtn.addEventListener("click", () => {{
          state.mode = "disp";
          modeDispBtn.classList.add("active");
          modeRgbBtn.classList.remove("active");
          draw();
        }});
      }}

      fsBtn.addEventListener("click", () => {{
        if (!document.fullscreenElement) {{
          viewerCard.requestFullscreen && viewerCard.requestFullscreen();
        }} else {{
          document.exitFullscreen && document.exitFullscreen();
        }}
      }});

      window.addEventListener("resize", () => applyViewTransform(state.zoom, state.panX, state.panY));
      document.addEventListener("fullscreenchange", () => applyViewTransform(state.zoom, state.panX, state.panY));

      window.addEventListener("keydown", (e) => {{
        if (e.key === "ArrowRight" || e.key === "ArrowLeft") {{
          hideHint();
          state.autoSpin = false;
          state.velX = 0;
          updatePlayButton();
          const step = e.key === "ArrowRight" ? 1 : -1;
          const c = currentCol();
          const nextC = (!IS_360 || state.pingpong) ? Math.min(COLS - 1, Math.max(0, c + step)) : c + step;
          stepTo(nextC, state.phaseY);
        }} else if ((e.key === "ArrowUp" || e.key === "ArrowDown") && ROWS > 1) {{
          e.preventDefault();
          hideHint();
          state.velY = 0;
          const step = e.key === "ArrowUp" ? 1 : -1;
          stepTo(state.phaseX, currentRow() + step);
        }} else if (e.key === "+" || e.key === "=") {{
          applyZoom(state.zoom + 0.25);
        }} else if (e.key === "-" || e.key === "_") {{
          applyZoom(state.zoom - 0.25);
        }} else if (e.key === "r" || e.key === "R") {{
          resetBtn.click();
        }} else if (e.key === " ") {{
          e.preventDefault();
          playBtn.click();
        }} else if (e.key === "Shift" && PAN_ENABLED && state.zoom > 1.001) {{
          stage.classList.add("pan-ready");
        }}
      }});

      window.addEventListener("keyup", (e) => {{
        if (e.key === "Shift" && PAN_ENABLED && !state.panMode) {{
          stage.classList.remove("pan-ready");
        }}
      }});

      function tick() {{
        if (state.pointers.size === 0) {{
          let changed = false;
          let nextX = state.phaseX;
          let nextY = state.phaseY;
          if (state.autoSpin) {{
            const speed = Math.max(COLS / 300, 0.04);
            if (IS_360) {{
              nextX += speed;
              changed = true;
            }} else if (COLS > 1) {{
              if (state.pingpong) {{
                let cand = nextX + state.spinDir * speed;
                if (cand >= COLS - 1) {{
                  cand = Math.max(0, 2 * (COLS - 1) - cand);
                  state.spinDir = -1;
                }} else if (cand <= 0) {{
                  cand = Math.min(COLS - 1, -cand);
                  state.spinDir = 1;
                }}
                nextX = cand;
                changed = true;
              }} else {{
                if (nextX >= COLS - 1) {{
                  state.autoSpin = false;
                  updatePlayButton();
                }} else {{
                  nextX = Math.min(COLS - 1, nextX + speed);
                  changed = true;
                }}
              }}
            }}
          }} else if (Math.abs(state.velX) > 0.015) {{
            nextX += state.velX;
            state.velX *= 0.92;
            changed = true;
          }} else {{
            state.velX = 0;
          }}
          if (ROWS > 1 && Math.abs(state.velY) > 0.01) {{
            nextY += state.velY;
            state.velY *= 0.88;
            if (nextY <= 0 || nextY >= ROWS - 1) state.velY = 0;
            changed = true;
          }} else {{
            state.velY = 0;
          }}
          if (changed) stepTo(nextX, nextY);
        }}
        requestAnimationFrame(tick);
      }}

      applyViewTransform(1.0, 0, 0);
      draw();
      requestAnimationFrame(tick);
    }})();
  </script>
</body>
</html>'''

    out_str = template.format(
        title_html=html.escape(title),
        viewer_subtitle="360° Interactive Viewer" if is_360 else "Interactive Orbit Viewer",
        init_badge_text=html.escape(init_badge_text),
        width=width,
        height=height,
        rows=rows,
        cols=cols,
        max_row=max(0, rows - 1),
        max_col=max(0, cols - 1),
        init_row=init_row,
        init_col=init_col,
        horiz_label_html=html.escape(h_label),
        total_views=len(rgb_urls),
        disp_display="inline-block" if disp_urls else "none",
        pitch_display="flex" if rows > 1 else "none",
        pan_display="inline-block" if pan_enabled else "none",
        loop_label=loop_label,
        pingpong_js="true" if effective_pingpong else "false",
        is_360_js="true" if is_360 else "false",
        yaw_range_js=json.dumps(yaw_lim),
        pan_enabled_js="true" if pan_enabled else "false",
        horiz_label_json=_safe_json(h_label),
        hint_text=hint_text,
        footer_keys=footer_keys,
        codec_label=codec.upper(),
        elev_json=_safe_json(elev_list),
        rgb_json=_safe_json(rgb_urls),
        disp_json=_safe_json(disp_urls),
    )
    os.makedirs(os.path.dirname(os.path.abspath(output_html)), exist_ok=True)
    with open(output_html, "w", encoding="utf-8") as f:
        f.write(out_str)
    return output_html


def display_interactive_360_viewer(viewer_html_or_path: str, height: int = 760):
    if not isinstance(viewer_html_or_path, str) or not viewer_html_or_path.strip():
        raise ValueError("Viewer HTML string or file path must be a non-empty string.")
    if os.path.isfile(viewer_html_or_path):
        with open(viewer_html_or_path, "r", encoding="utf-8") as f:
            raw_html = f.read()
    else:
        low = viewer_html_or_path.lower()
        if any(tag in low for tag in ("<html", "<!doctype", "<div", "<body")):
            raw_html = viewer_html_or_path
        else:
            raise FileNotFoundError(f"Viewer HTML file not found: {viewer_html_or_path}")

    escaped = html.escape(raw_html, quote=True)
    iframe_markup = (
        f'<iframe srcdoc="{escaped}" '
        f'style="width:100%;height:{int(height)}px;border:0;border-radius:16px;" '
        f'allowfullscreen></iframe>'
    )
    try:
        from IPython.display import HTML, display
        widget = HTML(iframe_markup)
        try:
            display(widget)
        except Exception:
            pass
        return widget
    except ImportError:
        return iframe_markup
