#!/usr/bin/env python3
"""Production trainer for the Topology-Invariant Rig Auto-Poser & In-Betweener (Milestone 3).

Supports:
  - `--config pilot_l4` (~24.3M: d_model=384, 6 layers) and `--config full_a100` (~55.6M: d_model=512, 8 layers)
  - Joint-count length bucketing (J<=32, <=64, <=96) + morphology-balanced sampling (biped capped ~42%)
  - Dual-speed batches (30% T=1, 70% T=16..64), 80/20 logit-normal + uniform tau sampling
  - BF16 autocast, optional `torch.compile`, EMA 0.999, paired twin topology consistency on 25% of batches
  - Strict skeleton-level held-out zero-shot validation reporting:
      inbetween_fk_mpjpe, autopose_pinned_err, autopose_fk_mpjpe, bone_len_drift, contact_acc
  - W&B logging (with `--no-wandb` fallback) + periodic 3D stick-figure preview renders/GIFs
  - Atomic `latest.pt` + `best_val.pt` checkpointing every 20 minutes and `--resume auto`
  - Disconnect-proof monitoring inside `--out` (Drive), written by a background thread and throttled to
    once every `--monitor-every` steps (default 100) or at validation:
      metrics.csv, status.json, previews/step_<N>.gif, loss_curve.png
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import io
import json
import math
import os
import random
import shutil
import struct
import sys
import tempfile
import threading
import time
import zlib
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.augment import (
    AugmentConfig,
    LoadedClip,
    MorphologyBalancedBucketSampler,
    PackedShardDataset,
    build_clip_sample,
    build_paired_twin_sample,
    collate_rig_batch,
    split_by_skeleton,
)
from src.fk import forward_kinematics
from src.losses import (
    LossConfig,
    RigFlowLoss,
    make_rectified_flow_step,
    paired_twin_consistency_loss,
)
from src.model import (
    COND_MASK_POS_IDX,
    COND_TARGET_POS_SLICE,
    CONTACT_SLICE,
    POS_SLICE,
    ROOT_JOINT_IDX,
    ROT_SLICE,
    ModelConfig,
    RigFlowTransformer,
)
from src.rig_io import canonical_6d_to_local_rot


# ---------------------------------------------------------------------------
# EMA helper (0.999 exponential moving average)
# ---------------------------------------------------------------------------


class ModelEMA:
    """Maintains an FP32 exponential moving average of model weights."""

    def __init__(self, model: RigFlowTransformer, decay: float = 0.999, warmup: bool = True) -> None:
        self.decay = float(decay)
        self.warmup = bool(warmup)
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: RigFlowTransformer, step: int) -> None:
        # Warm up EMA decay early only when training from scratch; disabled for --init-from fine-tuning
        eff_decay = min(self.decay, (1.0 + step) / (10.0 + step)) if self.warmup else self.decay
        src_sd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            src_v = src_sd[k].detach()
            if v.dtype.is_floating_point:
                v.mul_(eff_decay).add_(src_v.to(dtype=v.dtype), alpha=1.0 - eff_decay)
            else:
                v.copy_(src_v)

    def state_dict(self) -> dict[str, Any]:
        return {"decay": self.decay, "warmup": self.warmup, "state_dict": self.ema.state_dict()}

    def load_state_dict(self, payload: dict[str, Any]) -> None:
        self.decay = float(payload.get("decay", self.decay))
        if "warmup" in payload:
            self.warmup = bool(payload["warmup"])
        self.ema.load_state_dict(payload["state_dict"])


# ---------------------------------------------------------------------------
# Lightweight 3D Stick-Figure Preview Renderer (pure NumPy -> RGB frames / GIF)
# ---------------------------------------------------------------------------


def _draw_line(img: np.ndarray, x0: int, y0: int, x1: int, y1: int, color: tuple[int, int, int]) -> None:
    H, W, _ = img.shape
    steps = max(abs(x1 - x0), abs(y1 - y0), 1)
    xs = np.round(np.linspace(x0, x1, steps + 1)).astype(np.int32)
    ys = np.round(np.linspace(y0, y1, steps + 1)).astype(np.int32)
    valid = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
    img[ys[valid], xs[valid]] = color


def render_stick_figure_gif(
    p_pred: Tensor,
    p_gt: Tensor,
    parents: Tensor,
    out_path: Path,
    size: int = 256,
    fps: int = 15,
) -> Path | None:
    """Render side-by-side GT (green) vs Predicted (cyan) 3D stick-figure preview GIF/PNG."""
    T, J, _ = p_pred.shape
    p_p = p_pred.detach().cpu().numpy()
    p_g = p_gt.detach().cpu().numpy()
    par = parents.detach().cpu().tolist()

    # Slight 3/4 camera yaw so depth is legible
    ang = math.radians(28.0)
    ca, sa = math.cos(ang), math.sin(ang)

    frames: list[np.ndarray] = []
    for t in range(T):
        canvas = np.full((size, size * 2, 3), 22, dtype=np.uint8)
        for panel_i, (pts, col) in enumerate(((p_g[t], (90, 230, 140)), (p_p[t], (90, 200, 255)))):
            # Project (x, y, z) -> (u, v)
            x_rot = pts[:, 0] * ca + pts[:, 2] * sa
            y_val = pts[:, 1]
            u = ((x_rot * 0.85 + 0.5) * size).astype(np.int32) + panel_i * size
            v = ((0.55 - y_val * 0.85) * size).astype(np.int32)
            for j, pj in enumerate(par):
                if pj >= 0:
                    _draw_line(canvas, int(u[pj]), int(v[pj]), int(u[j]), int(v[j]), col)
            for j in range(J):
                ux, vy = int(u[j]), int(v[j])
                if 1 <= ux < size * 2 - 1 and 1 <= vy < size - 1:
                    canvas[vy - 1 : vy + 2, ux - 1 : ux + 2] = (255, 255, 255)
        frames.append(canvas)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import imageio.v2 as imageio  # type: ignore[import-not-found]

        imageio.mimsave(out_path, frames, fps=fps, loop=0)
        return out_path
    except Exception:
        pass
    try:
        from PIL import Image  # type: ignore[import-not-found]

        pil_frames = [Image.fromarray(f) for f in frames]
        pil_frames[0].save(
            out_path, format="GIF", save_all=True, append_images=pil_frames[1:], duration=int(1000 / fps), loop=0
        )
        return out_path
    except Exception:
        pass
    try:
        out_path.write_bytes(encode_gif(frames, fps=fps))
        return out_path
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Dependency-free GIF / PNG encoders (fallbacks when imageio/PIL/matplotlib are missing)
# ---------------------------------------------------------------------------


def _lzw_compress(data: bytes, min_code_size: int) -> bytes:
    """Variable-width GIF LZW encoder (codes up to 12 bits, clear-code reset when the table is full)."""
    clear, eoi = 1 << min_code_size, (1 << min_code_size) + 1
    out = bytearray()
    acc = 0
    nbits = 0
    code_size = min_code_size + 1
    next_code = eoi + 1
    table: dict[int, int] = {}

    def put(code: int) -> None:
        nonlocal acc, nbits
        acc |= code << nbits
        nbits += code_size
        while nbits >= 8:
            out.append(acc & 0xFF)
            acc >>= 8
            nbits -= 8

    put(clear)
    prefix = data[0]
    for k in data[1:]:
        key = (prefix << 8) | k
        code = table.get(key)
        if code is not None:
            prefix = code
            continue
        put(prefix)
        if next_code < 4096:
            table[key] = next_code
            next_code += 1
            # Decoder lags one entry behind the encoder -> widen once next_code passes 2^code_size
            if next_code == (1 << code_size) + 1 and code_size < 12:
                code_size += 1
        else:
            put(clear)
            table.clear()
            code_size = min_code_size + 1
            next_code = eoi + 1
        prefix = k
    put(prefix)
    # The decoder still adds one entry after the final code before reading EOI
    if next_code == (1 << code_size) and code_size < 12:
        code_size += 1
    put(eoi)
    if nbits:
        out.append(acc & 0xFF)
    return bytes(out)


def encode_gif(frames: Sequence[np.ndarray], fps: int = 15) -> bytes:
    """Encode (H, W, 3) uint8 RGB frames as a looping GIF89a with a shared global palette."""
    stack = np.stack([np.asarray(f, dtype=np.uint8) for f in frames])
    N, H, W, _ = stack.shape
    packed = (stack[..., 0].astype(np.int32) << 16) | (stack[..., 1].astype(np.int32) << 8) | stack[..., 2]
    colors, inverse = np.unique(packed.reshape(-1), return_inverse=True)
    if len(colors) > 256:  # quantize to 3-3-2 bits per channel
        q = (stack[..., 0] & 0xE0).astype(np.int32) << 16 | (stack[..., 1] & 0xE0).astype(np.int32) << 8 | (
            stack[..., 2] & 0xC0
        )
        colors, inverse = np.unique(q.reshape(-1), return_inverse=True)
    indices = inverse.reshape(N, H * W).astype(np.uint8)
    min_code_size = max(2, int(math.ceil(math.log2(max(len(colors), 2)))))
    palette = np.zeros((1 << min_code_size, 3), dtype=np.uint8)
    palette[: len(colors), 0] = (colors >> 16) & 0xFF
    palette[: len(colors), 1] = (colors >> 8) & 0xFF
    palette[: len(colors), 2] = colors & 0xFF

    out = bytearray(b"GIF89a")
    out += struct.pack("<HHBBB", W, H, 0xF0 | (min_code_size - 1), 0, 0)
    out += palette.tobytes()
    out += b"\x21\xFF\x0BNETSCAPE2.0\x03\x01" + struct.pack("<H", 0) + b"\x00"
    delay_cs = max(2, int(round(100.0 / max(fps, 1))))
    for n in range(N):
        out += b"\x21\xF9\x04\x00" + struct.pack("<H", delay_cs) + b"\x00\x00"
        out += b"\x2C" + struct.pack("<HHHH", 0, 0, W, H) + b"\x00"
        out.append(min_code_size)
        lzw = _lzw_compress(indices[n].tobytes(), min_code_size)
        for i in range(0, len(lzw), 255):
            block = lzw[i : i + 255]
            out.append(len(block))
            out += block
        out.append(0)
    out.append(0x3B)
    return bytes(out)


def encode_png(img: np.ndarray) -> bytes:
    """Encode an (H, W, 3) uint8 RGB image as PNG bytes using zlib only."""
    img = np.ascontiguousarray(img, dtype=np.uint8)
    H, W, _ = img.shape
    raw = np.concatenate([np.zeros((H, 1), dtype=np.uint8), img.reshape(H, W * 3)], axis=1).tobytes()

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 6))
        + chunk(b"IEND", b"")
    )


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write to a sibling temp file then rename, so Drive readers never see a half-written file."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


_VAL_CURVE_KEYS = (
    ("inbetween_fk_mpjpe_mm", "in-between FK MPJPE"),
    ("autopose_fk_mpjpe_mm", "auto-pose FK MPJPE"),
    ("autopose_pinned_err_mm", "auto-pose pin error"),
)


def render_loss_curve_png(
    train_hist: Sequence[tuple[int, float]], val_hist: Sequence[tuple[int, dict[str, float]]]
) -> bytes:
    """Two-panel PNG: train loss_total (log-y) and held-out unseen-rig validation errors (mm)."""
    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg  # type: ignore[import-not-found]
        from matplotlib.figure import Figure  # type: ignore[import-not-found]
    except Exception:
        return _render_loss_curve_fallback(train_hist, val_hist)

    fig = Figure(figsize=(11, 4.2), dpi=100)
    FigureCanvasAgg(fig)
    ax_tr, ax_val = fig.subplots(1, 2)
    if train_hist:
        s, l = zip(*train_hist)
        ax_tr.plot(s, l, lw=1.0, color="tab:blue")
        if min(l) > 0:
            ax_tr.set_yscale("log")
    ax_tr.set_title("train loss_total (window mean)")
    ax_tr.set_xlabel("step")
    ax_tr.grid(alpha=0.3)
    for key, label in _VAL_CURVE_KEYS:
        pts = [(s, m[key]) for s, m in val_hist if key in m]
        if pts:
            xs, ys = zip(*pts)
            ax_val.plot(xs, ys, marker="o", ms=3, lw=1.2, label=label)
    ax_val.set_title("held-out unseen-rig val (mm)")
    ax_val.set_xlabel("step")
    ax_val.grid(alpha=0.3)
    if val_hist:
        ax_val.legend(fontsize=8)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    return buf.getvalue()


def _render_loss_curve_fallback(
    train_hist: Sequence[tuple[int, float]], val_hist: Sequence[tuple[int, dict[str, float]]]
) -> bytes:
    """Unlabelled NumPy-rasterized curves (left: log train loss, right: val mm) when matplotlib is absent."""
    H, W = 300, 400
    canvas = np.full((H, 2 * W, 3), 255, dtype=np.uint8)
    series_by_panel: list[list[tuple[list[tuple[int, float]], tuple[int, int, int]]]] = [
        [([(s, math.log10(max(v, 1e-12))) for s, v in train_hist], (31, 119, 180))],
        [
            ([(s, m[k]) for s, m in val_hist if k in m], col)
            for (k, _), col in zip(_VAL_CURVE_KEYS, ((255, 127, 14), (44, 160, 44), (214, 39, 40)))
        ],
    ]
    pad = 20
    for panel, series in enumerate(series_by_panel):
        x_off = panel * W
        for x0, y0, x1, y1 in ((pad, pad, W - pad, pad), (pad, H - pad, W - pad, H - pad),
                               (pad, pad, pad, H - pad), (W - pad, pad, W - pad, H - pad)):
            _draw_line(canvas, x0 + x_off, y0, x1 + x_off, y1, (180, 180, 180))
        pts_all = [p for pts, _ in series for p in pts]
        if not pts_all:
            continue
        s_min, s_max = min(p[0] for p in pts_all), max(p[0] for p in pts_all)
        v_min, v_max = min(p[1] for p in pts_all), max(p[1] for p in pts_all)
        for pts, col in series:
            uv = [
                (
                    x_off + pad + int((s - s_min) / max(s_max - s_min, 1) * (W - 2 * pad)),
                    H - pad - int((v - v_min) / max(v_max - v_min, 1e-12) * (H - 2 * pad)),
                )
                for s, v in pts
            ]
            for (ua, va), (ub, vb) in zip(uv[:-1], uv[1:]):
                _draw_line(canvas, ua, va, ub, vb, col)
            for u, v in uv:
                canvas[max(v - 1, 0) : v + 2, max(u - 1, 0) : u + 2] = col
    return encode_png(canvas)


# ---------------------------------------------------------------------------
# Throttled, disconnect-proof run monitor writing into --out (Google Drive)
# ---------------------------------------------------------------------------


_CSV_LEAD_COLS = ("step", "split", "wall_time")


class RunMonitor:
    """Mirrors training progress into the `--out` folder so it can be watched from Google Drive.

    Files: `metrics.csv` (wide; one `train` row per flush window holding per-key means, one `val` row
    per validation), `status.json` (atomic overwrite), `previews/step_<N>.gif`, `loss_curve.png`.

    The per-step cost is a handful of float additions on already-host-side metrics. All filesystem
    I/O runs on one background writer thread and is only scheduled by `flush()` (every `every` steps,
    at validation and on exit). If the Drive mount stalls, new status/plot writes are skipped and CSV
    rows stay buffered until the writer catches up, so the GPU loop never waits on Drive FUSE.
    """

    _MAX_PENDING = 4

    def __init__(
        self,
        out_dir: Path,
        total_steps: int,
        start_step: int = 0,
        every: int = 100,
        run_info: dict[str, Any] | None = None,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.preview_dir = self.out_dir / "previews"
        self.csv_path = self.out_dir / "metrics.csv"
        self.status_path = self.out_dir / "status.json"
        self.curve_path = self.out_dir / "loss_curve.png"
        self.total_steps = int(total_steps)
        self.every = max(1, int(every))
        self.run_info = dict(run_info or {})

        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="run-monitor")
        self._pending: list[Future] = []
        self._lock = threading.Lock()
        self._rows: list[dict[str, str]] = []  # CSV rows not yet handed to the writer
        self._csv_header: list[str] | None = None  # owned by the writer thread after __init__
        self._staging = Path(tempfile.mkdtemp(prefix="neuralanim_previews_"))
        self._warned = False
        self._closed = False

        self._win_sum: dict[str, float] = {}
        self._win_cnt: dict[str, int] = {}
        self._win_steps = 0
        self.train_hist: list[tuple[int, float]] = []
        self.val_hist: list[tuple[int, dict[str, float]]] = []
        self.last_step = int(start_step)
        self.latest_train: dict[str, float] = {}
        self.latest_val: dict[str, float] = {}
        self.latest_val_step: int | None = None
        self.latest_preview: str | None = None
        self.best_val: float | None = None

        now = time.monotonic()
        self._session_t0, self._session_step0 = now, int(start_step)
        self._rate_t0, self._rate_step0 = now, int(start_step)
        self._paused_s = 0.0
        self._session_paused_s = 0.0
        self.steps_per_sec = 0.0

        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.preview_dir.mkdir(parents=True, exist_ok=True)
        self._load_existing(int(start_step))

    # -- startup ---------------------------------------------------------------------------

    def _load_existing(self, start_step: int) -> None:
        """Reload history for curves; drop rows newer than the resumed checkpoint (they will be redone)."""
        if not self.csv_path.exists():
            return
        try:
            with open(self.csv_path, "r", newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                header = list(reader.fieldnames or [])
                rows = list(reader)
        except Exception as exc:
            print(f"[monitor] could not read {self.csv_path} ({exc}); starting a fresh metrics.csv")
            with contextlib.suppress(Exception):
                os.replace(self.csv_path, self.csv_path.with_suffix(".csv.bak"))
            return
        kept: list[dict[str, str]] = []
        for r in rows:
            try:
                s = int(float(r.get("step") or "nan"))
            except ValueError:
                continue
            if s > start_step:
                continue
            kept.append(r)
            vals = {}
            for k, v in r.items():
                if k in _CSV_LEAD_COLS or k is None or v in ("", None):
                    continue
                with contextlib.suppress(ValueError, TypeError):
                    vals[k] = float(v)
            if r.get("split") == "train" and "loss_total" in vals:
                self.train_hist.append((s, vals["loss_total"]))
            elif r.get("split") == "val":
                self.val_hist.append((s, vals))
        if self.val_hist:
            self.latest_val_step, self.latest_val = self.val_hist[-1]
        self._csv_header = header or None
        if len(kept) != len(rows):
            try:
                self._rewrite_csv(header, kept)
            except Exception as exc:
                print(f"[monitor] could not truncate {self.csv_path} to step {start_step} ({exc})")

    # -- per-step (hot path, no I/O) ---------------------------------------------------------

    def observe(self, step: int, metrics: dict[str, float]) -> None:
        self.last_step = int(step)
        self._win_steps += 1
        for k, v in metrics.items():
            if k == "step":
                continue
            self._win_sum[k] = self._win_sum.get(k, 0.0) + v
            self._win_cnt[k] = self._win_cnt.get(k, 0) + 1

    def should_flush(self, step: int) -> bool:
        return step % self.every == 0

    @contextlib.contextmanager
    def paused(self):
        """Exclude validation / checkpoint time from the reported training throughput."""
        t0 = time.monotonic()
        try:
            yield
        finally:
            dt = time.monotonic() - t0
            self._paused_s += dt
            self._session_paused_s += dt

    def staging_preview_path(self, step: int) -> Path:
        """Local (non-Drive) path to render a preview into; `record_val` publishes it to Drive."""
        return self._staging / f"step_{step:06d}.gif"

    # -- validation ------------------------------------------------------------------------

    def record_val(self, step: int, metrics: dict[str, float], preview_local: Path | None = None) -> None:
        self.latest_val, self.latest_val_step = dict(metrics), int(step)
        self.val_hist.append((int(step), dict(metrics)))
        self._rows.append(self._make_row(step, "val", metrics))
        if preview_local is not None and preview_local.exists():
            dst = self.preview_dir / preview_local.name
            self.latest_preview = str(dst.relative_to(self.out_dir)).replace("\\", "/")
            self._submit(self._copy_preview, preview_local, dst, force=True)

    # -- flushing --------------------------------------------------------------------------

    @staticmethod
    def _make_row(step: int, split: str, metrics: dict[str, float]) -> dict[str, str]:
        row = {"step": str(int(step)), "split": split, "wall_time": datetime.now().isoformat(timespec="seconds")}
        for k, v in metrics.items():
            if k != "step":
                row[k] = f"{float(v):.6g}"
        return row

    def _close_window(self, step: int) -> None:
        if self._win_steps == 0:
            return
        means = {k: self._win_sum[k] / self._win_cnt[k] for k in self._win_sum}
        self.latest_train = means
        if "loss_total" in means:
            self.train_hist.append((int(step), means["loss_total"]))
        self._rows.append(self._make_row(step, "train", means))
        self._win_sum, self._win_cnt, self._win_steps = {}, {}, 0

    def _status(self, step: int, state: str, error: str | None) -> dict[str, Any]:
        now = time.monotonic()
        dt_train = (now - self._rate_t0) - self._paused_s
        if step > self._rate_step0 and dt_train > 0:
            self.steps_per_sec = (step - self._rate_step0) / dt_train
        self._rate_t0, self._rate_step0, self._paused_s = now, step, 0.0
        elapsed = now - self._session_t0
        done = step - self._session_step0
        eff_rate = done / elapsed if (done > 0 and elapsed > 0) else 0.0
        remaining = max(self.total_steps - step, 0)
        eta_h = (remaining / eff_rate / 3600.0) if eff_rate > 0 else None
        status: dict[str, Any] = {
            "state": state,
            "step": int(step),
            "total_steps": self.total_steps,
            "progress_pct": round(100.0 * step / max(self.total_steps, 1), 2),
            "steps_per_sec": round(self.steps_per_sec, 3),
            "effective_steps_per_sec": round(eff_rate, 3),
            "eta_hours": round(eta_h, 3) if eta_h is not None else None,
            "eta_finish": (datetime.now() + timedelta(hours=eta_h)).isoformat(timespec="minutes")
            if eta_h is not None
            else None,
            "elapsed_hours": round(elapsed / 3600.0, 3),
            "train_loss": self.latest_train.get("loss_total"),
            "train": {k: round(v, 6) for k, v in self.latest_train.items()},
            "val_step": self.latest_val_step,
            "val": {k: round(v, 6) for k, v in self.latest_val.items()},
            "best_val": self.best_val,
            "latest_preview": self.latest_preview,
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            **self.run_info,
        }
        if error is not None:
            status["error"] = error
        return status

    def flush(
        self,
        step: int,
        best_val: float | None = None,
        plot: bool = False,
        state: str = "training",
        error: str | None = None,
        force: bool = False,
    ) -> None:
        """Schedule CSV append + status.json (+ loss_curve.png) writes on the background thread."""
        if best_val is not None and math.isfinite(best_val):
            self.best_val = float(best_val)
        self._close_window(step)
        status = self._status(step, state, error)
        self._reap()
        if not force and len(self._pending) >= self._MAX_PENDING:
            return  # Drive is lagging: keep rows buffered, skip this status/plot refresh
        with self._lock:
            rows, self._rows = self._rows, []
        if rows:
            self._submit(self._write_csv_rows, rows, force=True)
        self._submit(self._write_status, status, force=True)
        if plot:
            self._submit(self._write_curve, list(self.train_hist), list(self.val_hist), force=True)

    def close(
        self,
        step: int | None = None,
        best_val: float | None = None,
        state: str = "finished",
        error: str | None = None,
    ) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.flush(self.last_step if step is None else step, best_val=best_val, plot=True, state=state,
                       error=error, force=True)
        finally:
            self._pool.shutdown(wait=True)
            shutil.rmtree(self._staging, ignore_errors=True)

    # -- background writer -----------------------------------------------------------------

    def _submit(self, fn, *a: Any, force: bool = False) -> None:
        if not force and len(self._pending) >= self._MAX_PENDING:
            return
        self._pending.append(self._pool.submit(self._guard, fn, *a))

    def _reap(self) -> None:
        self._pending = [f for f in self._pending if not f.done()]

    def _guard(self, fn, *a: Any) -> None:
        try:
            fn(*a)
        except Exception as exc:  # Drive hiccups must never kill training
            if not self._warned:
                print(f"[monitor] write to {self.out_dir} failed ({type(exc).__name__}: {exc}); will retry")
                self._warned = True

    def _rewrite_csv(self, header: list[str], rows: list[dict[str, str]]) -> None:
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=header, extrasaction="ignore", restval="", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
        _atomic_write_bytes(self.csv_path, buf.getvalue().encode("utf-8"))
        self._csv_header = list(header)

    def _write_csv_rows(self, rows: list[dict[str, str]]) -> None:
        try:
            header = self._csv_header if (self._csv_header and self.csv_path.exists()) else None
            base = header or list(_CSV_LEAD_COLS)
            extra: list[str] = []
            for r in rows:
                for k in r:
                    if k not in base and k not in extra:
                        extra.append(k)
            if header is not None and not extra:
                with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
                    csv.DictWriter(
                        f, fieldnames=header, extrasaction="ignore", restval="", lineterminator="\n"
                    ).writerows(rows)
                return
            # New file or new metric columns appeared: rewrite once with the widened header
            old: list[dict[str, str]] = []
            if header is not None:
                with open(self.csv_path, "r", newline="", encoding="utf-8") as f:
                    old = list(csv.DictReader(f))
            self._rewrite_csv(base + extra, old + rows)
        except Exception:
            with self._lock:  # re-queue so the next flush retries these rows
                self._rows = rows + self._rows
            raise

    def _write_status(self, status: dict[str, Any]) -> None:
        _atomic_write_bytes(self.status_path, json.dumps(status, indent=2).encode("utf-8"))

    def _write_curve(self, train_hist: list[tuple[int, float]], val_hist: list[tuple[int, dict[str, float]]]) -> None:
        _atomic_write_bytes(self.curve_path, render_loss_curve_png(train_hist, val_hist))

    def _copy_preview(self, src: Path, dst: Path) -> None:
        _atomic_write_bytes(dst, src.read_bytes())


# ---------------------------------------------------------------------------
# Held-Out Zero-Shot Rig Validation
# ---------------------------------------------------------------------------


def _select_stratified_val_clips(val_clips: Sequence[LoadedClip], max_clips: int) -> list[LoadedClip]:
    """Deterministically select a morphology-stratified subset of held-out validation clips."""
    if len(val_clips) <= max_clips:
        return list(val_clips)
    by_morph: dict[int, list[LoadedClip]] = {}
    for c in val_clips:
        by_morph.setdefault(int(c.rig_morphology_id), []).append(c)
    # Round-robin across morphology buckets, evenly strided within each bucket
    selected: list[LoadedClip] = []
    morph_keys = sorted(by_morph.keys())
    cursors = {m: 0 for m in morph_keys}
    strides = {m: max(1, len(by_morph[m]) // max(1, max_clips // max(len(morph_keys), 1))) for m in morph_keys}
    while len(selected) < max_clips:
        progressed = False
        for m in morph_keys:
            if len(selected) >= max_clips:
                break
            bucket = by_morph[m]
            idx = cursors[m]
            if idx < len(bucket):
                selected.append(bucket[idx])
                cursors[m] = idx + strides[m]
                progressed = True
        if not progressed:
            break
    if len(selected) < max_clips:
        seen = {id(c) for c in selected}
        for c in val_clips:
            if id(c) not in seen:
                selected.append(c)
                if len(selected) >= max_clips:
                    break
    return selected


@torch.no_grad()
def evaluate_zero_shot_val(
    model: RigFlowTransformer,
    val_clips: Sequence[LoadedClip],
    aug_cfg: AugmentConfig,
    device: torch.device,
    eval_T: int = 16,
    autopose_steps: int = 6,
    inbetween_steps: int = 30,
    max_val_clips: int = 32,
    preview_out: Path | None = None,
    seed: int = 2026,
) -> dict[str, float]:
    """Held-out zero-shot rig validation reporting all 5 Milestone 3 metrics."""
    model.eval()
    subset = _select_stratified_val_clips(val_clips, max_val_clips)
    if not subset:
        return {}

    # 1. Auto-Poser validation (T=1 on mid-clip active poses `num_frames // 2`, 6-step Euler)
    samples_t1 = [
        build_clip_sample(
            c,
            target_T=1,
            cfg=aug_cfg,
            rng=random.Random(seed + i),
            deterministic=True,
            frame_index=c.num_frames // 2,
        )
        for i, c in enumerate(subset)
    ]
    b_t1 = {k: v.to(device) for k, v in collate_rig_batch(samples_t1).items()}
    val_gen_t1 = torch.Generator(device=device).manual_seed(seed + 11)
    x_init_t1 = torch.randn(b_t1["x"].shape, device=device, dtype=torch.float32, generator=val_gen_t1)

    with torch.amp.autocast(
        device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
    ):
        x_ap = model.sample_euler(
            c=b_t1["c"],
            d_geo=b_t1["dist_geo"],
            d_euc=b_t1["dist_euc"],
            rel_type=b_t1["rel_type"],
            chain_ids=b_t1["chain_ids"],
            joint_mask=b_t1["joint_mask"],
            num_steps=autopose_steps,
            x_init=x_init_t1,
            clamp_keyframes=False,
            rig_morphology_id=b_t1["rig_morphology_id"],
            rig_build_id=b_t1["rig_build_id"],
            anim_tags=b_t1["anim_tags"],
            joint_role_ids=b_t1["joint_role_ids"],
        )

    x_ap_f = x_ap.float()
    L_ap = canonical_6d_to_local_rot(x_ap_f[..., ROT_SLICE], b_t1["parents"], Q_dcc=None, return_6d=True)
    p_ap = forward_kinematics(L_ap, b_t1["offsets_canon"].unsqueeze(1), b_t1["parents"], root_pos=None)

    child_m = b_t1["joint_mask"].clone()
    child_m[:, ROOT_JOINT_IDX] = False
    ap_err = torch.linalg.vector_norm(p_ap - b_t1["p_root_gt"], dim=-1)  # (B, 1, J)
    autopose_fk_mpjpe = float(((ap_err * child_m.unsqueeze(1)).sum() / child_m.sum().clamp(min=1)).item())

    pin_m = (b_t1["c"][..., COND_MASK_POS_IDX] > 0.5) & child_m.unsqueeze(1)
    if pin_m.any():
        autopose_pinned_err = float(((ap_err * pin_m).sum() / pin_m.sum().clamp(min=1)).item())
    else:
        autopose_pinned_err = autopose_fk_mpjpe

    # 2. In-Betweener validation (T=eval_T, 30-step Heun w/ bridge clamping)
    samples_seq = [
        build_clip_sample(c, target_T=eval_T, cfg=aug_cfg, rng=random.Random(seed + 100 + i), deterministic=True)
        for i, c in enumerate(subset)
    ]
    b_seq = {k: v.to(device) for k, v in collate_rig_batch(samples_seq).items()}
    val_gen_seq = torch.Generator(device=device).manual_seed(seed + 22)
    x_init_seq = torch.randn(b_seq["x"].shape, device=device, dtype=torch.float32, generator=val_gen_seq)

    with torch.amp.autocast(
        device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
    ):
        x_ib = model.sample_heun(
            c=b_seq["c"],
            d_geo=b_seq["dist_geo"],
            d_euc=b_seq["dist_euc"],
            rel_type=b_seq["rel_type"],
            chain_ids=b_seq["chain_ids"],
            joint_mask=b_seq["joint_mask"],
            num_steps=inbetween_steps,
            x_init=x_init_seq,
            clamp_keyframes=True,
            rig_morphology_id=b_seq["rig_morphology_id"],
            rig_build_id=b_seq["rig_build_id"],
            anim_tags=b_seq["anim_tags"],
            joint_role_ids=b_seq["joint_role_ids"],
            target_root_vel=b_seq["target_root_vel"],
            mask_root_vel=b_seq["mask_root_vel"],
        )

    x_ib_f = x_ib.float()
    L_ib = canonical_6d_to_local_rot(x_ib_f[..., ROT_SLICE], b_seq["parents"], Q_dcc=None, return_6d=True)
    p_ib = forward_kinematics(L_ib, b_seq["offsets_canon"].unsqueeze(1), b_seq["parents"], root_pos=None)

    child_seq = b_seq["joint_mask"].clone()
    child_seq[:, ROOT_JOINT_IDX] = False
    ib_err = torch.linalg.vector_norm(p_ib - b_seq["p_root_gt"], dim=-1)  # (B, T, J)
    inbetween_fk_mpjpe = float(
        ((ib_err * child_seq.unsqueeze(1)).sum() / (child_seq.sum() * eval_T).clamp(min=1)).item()
    )

    # 2b. Temporal smoothness metric: 2nd-order finite-difference acceleration on in-between FK positions
    if eval_T >= 3:
        acc_pred = p_ib[:, 2:] - 2.0 * p_ib[:, 1:-1] + p_ib[:, :-2]
        acc_gt = b_seq["p_root_gt"][:, 2:] - 2.0 * b_seq["p_root_gt"][:, 1:-1] + b_seq["p_root_gt"][:, :-2]
        acc_pred_n = torch.linalg.vector_norm(acc_pred, dim=-1)
        acc_gt_n = torch.linalg.vector_norm(acc_gt, dim=-1)
        denom_acc = (child_seq.sum() * (eval_T - 2)).clamp(min=1)
        inbetween_accel = float(((acc_pred_n * child_seq.unsqueeze(1)).sum() / denom_acc).item())
        inbetween_accel_gt = float(((acc_gt_n * child_seq.unsqueeze(1)).sum() / denom_acc).item())
        inbetween_accel_ratio = inbetween_accel / max(inbetween_accel_gt, 1e-8)
    else:
        inbetween_accel = 0.0
        inbetween_accel_gt = 0.0
        inbetween_accel_ratio = 1.0

    # 3. Bone-length drift check across FK outputs
    max_bl_drift = 0.0
    for bi in range(len(subset)):
        J_i = subset[bi].num_joints
        p_i = b_seq["parents"][bi, :J_i]
        nr = p_i >= 0
        rest_bl = torch.linalg.vector_norm(b_seq["offsets_canon"][bi, :J_i][nr], dim=-1)
        pred_bl = torch.linalg.vector_norm(p_ib[bi, :, :J_i][:, nr] - p_ib[bi, :, :J_i][:, p_i[nr]], dim=-1)
        max_bl_drift = max(max_bl_drift, float((pred_bl - rest_bl.unsqueeze(0)).abs().max().item()))

    # 4. Contact accuracy across valid joints
    c_pred = x_ib_f[..., CONTACT_SLICE] > 0.5
    c_gt = b_seq["x"][..., CONTACT_SLICE] > 0.5
    vm = b_seq["joint_mask"].view(len(subset), 1, -1, 1)
    contact_acc = float((((c_pred == c_gt) & vm).sum() / (vm.sum() * eval_T).clamp(min=1)).item())

    if preview_out is not None:
        J0 = subset[0].num_joints
        render_stick_figure_gif(
            p_pred=p_ib[0, :, :J0],
            p_gt=b_seq["p_root_gt"][0, :, :J0],
            parents=b_seq["parents"][0, :J0],
            out_path=preview_out,
        )

    return {
        "inbetween_fk_mpjpe": inbetween_fk_mpjpe,
        "inbetween_fk_mpjpe_mm": inbetween_fk_mpjpe * 2400.0,
        "inbetween_accel": inbetween_accel,
        "inbetween_accel_mm": inbetween_accel * 2400.0,
        "inbetween_accel_gt_mm": inbetween_accel_gt * 2400.0,
        "inbetween_accel_ratio": inbetween_accel_ratio,
        "autopose_pinned_err": autopose_pinned_err,
        "autopose_pinned_err_mm": autopose_pinned_err * 2400.0,
        "autopose_fk_mpjpe": autopose_fk_mpjpe,
        "autopose_fk_mpjpe_mm": autopose_fk_mpjpe * 2400.0,
        "bone_len_drift": max_bl_drift,
        "contact_acc": contact_acc,
    }


# ---------------------------------------------------------------------------
# Atomic Checkpointing & --resume auto
# ---------------------------------------------------------------------------


def save_train_checkpoint(
    out_dir: Path,
    filename: str,
    step: int,
    model: RigFlowTransformer,
    ema: ModelEMA,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    best_val: float,
    metrics: dict[str, float],
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / filename
    tmp = out_dir / f"{filename}.tmp"
    # Unwrap torch.compile _orig_mod if present
    raw_model = getattr(model, "_orig_mod", model)
    payload = {
        "step": step,
        "best_val": best_val,
        "cfg": raw_model.cfg.__dict__,
        "model": raw_model.state_dict(),
        "ema": ema.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "metrics": metrics,
    }
    torch.save(payload, tmp)
    tmp.replace(target)
    return target


def resolve_resume_path(out_dir: Path, resume_arg: str) -> Path | None:
    if resume_arg == "none":
        return None
    if resume_arg == "auto":
        latest = out_dir / "latest.pt"
        return latest if latest.exists() else None
    p = Path(resume_arg)
    if not p.exists():
        raise FileNotFoundError(f"Checkpoint not found: {p}")
    return p


# ---------------------------------------------------------------------------
# Paired Twin Collation Helper
# ---------------------------------------------------------------------------


def _collate_twin_mappings(mappings: Sequence[Tensor], j_s_max: int) -> Tensor:
    B = len(mappings)
    out = torch.full((B, j_s_max), -1, dtype=torch.long)
    for b, m in enumerate(mappings):
        out[b, : len(m)] = m
    return out


def _split_chunks(idxs: Sequence[int], n_chunks: int) -> list[list[int]]:
    n_chunks = max(1, min(n_chunks, len(idxs)))
    size = math.ceil(len(idxs) / n_chunks)
    return [list(idxs[i : i + size]) for i in range(0, len(idxs), size)]


class _StepPlannedMicroBatchSampler:
    """Plans micro-batch specs `(clip_idxs, target_T, use_twin, micro_seed)` per epoch.

    Critically rolls the `twin_prob` decision ONCE per optimizer step (shared across all
    `grad_accum` micro-batches of that step) so the effective twin rate stays strictly
    equal to `twin_prob` (e.g. 0.25) regardless of `--grad-accum`.
    """

    def __init__(
        self,
        base_sampler: MorphologyBalancedBucketSampler,
        grad_accum: int,
        twin_prob: float,
        no_aug: bool,
        seed: int = 42,
    ) -> None:
        self.base_sampler = base_sampler
        self.grad_accum = max(1, int(grad_accum))
        self.twin_prob = float(twin_prob)
        self.no_aug = bool(no_aug)
        self.seed = int(seed)
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)
        self.base_sampler.set_epoch(self._epoch)

    def __len__(self) -> int:
        n_base = len(self.base_sampler)
        return max(self.grad_accum, math.ceil(n_base / self.grad_accum) * self.grad_accum)

    def __iter__(self):
        rng = random.Random(self.seed + 10007 * (self._epoch + 1))
        raw_batches = list(self.base_sampler)
        if not raw_batches:
            return
        # Pad tail so every epoch yields an exact multiple of grad_accum micro-batches
        rem = len(raw_batches) % self.grad_accum
        if rem != 0:
            raw_batches.extend(raw_batches[: self.grad_accum - rem])

        for step_group in range(0, len(raw_batches), self.grad_accum):
            use_twin_step = (rng.random() < self.twin_prob) and (not self.no_aug)
            for acc_i in range(self.grad_accum):
                clip_idxs, target_T = raw_batches[step_group + acc_i]
                micro_seed = rng.randint(0, 2**31 - 1)
                yield (tuple(clip_idxs), int(target_T), bool(use_twin_step), int(micro_seed))


class _RigMicroBatchDataset(Dataset):
    """Picklable worker dataset that performs CPU augmentation & collation off the main thread.

    Used with `DataLoader(..., batch_size=None, sampler=_StepPlannedMicroBatchSampler)` so
    persistent workers stay alive across epochs without respawning.
    """

    def __init__(
        self,
        clips: Sequence[LoadedClip],
        aug_cfg: AugmentConfig,
        pad_to_bucket: bool = True,
        chunk_heavy_batches: bool = True,
    ) -> None:
        self.clips = list(clips)
        self.aug_cfg = aug_cfg
        self.pad_to_bucket = bool(pad_to_bucket)
        self.chunk_heavy_batches = bool(chunk_heavy_batches)

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, spec: tuple[tuple[int, ...], int, bool, int]) -> dict[str, Any]:
        clip_idxs, target_T, use_twin, micro_seed = spec
        rng = random.Random(micro_seed)
        max_j_in_batch = max(self.clips[idx].num_joints for idx in clip_idxs)
        is_heavy = (target_T >= 48) or (max_j_in_batch > 64)

        def _clip_meta(idxs: Sequence[int]) -> list[dict[str, Any]]:
            return [
                {
                    "clip_id": self.clips[i].clip_id,
                    "skeleton_id": self.clips[i].skeleton_id,
                    "source": self.clips[i].source,
                    "num_joints": int(self.clips[i].num_joints),
                    "num_frames": int(self.clips[i].num_frames),
                }
                for i in idxs
            ]

        if use_twin:
            # Cap twin consistency sub-batch to <= B // 2 so paired (S, S') never exceeds normal VRAM.
            twin_idxs = list(clip_idxs[: max(1, len(clip_idxs) // 2)])
            n_chunks = 2 if (self.chunk_heavy_batches and is_heavy and len(twin_idxs) >= 2) else 1
            chunks_out: list[dict[str, Any]] = []
            total_n = float(len(twin_idxs))
            for ch in _split_chunks(twin_idxs, n_chunks):
                s_list, t_list, map_list = [], [], []
                for idx in ch:
                    s_item, t_item, m_item = build_paired_twin_sample(
                        self.clips[idx],
                        target_T=target_T,
                        cfg=self.aug_cfg,
                        rng=rng,
                        apply_tag_dropout=True,
                    )
                    s_list.append(s_item)
                    t_list.append(t_item)
                    map_list.append(m_item)
                b_s = collate_rig_batch(s_list, pad_to_bucket=self.pad_to_bucket)
                b_t = collate_rig_batch(t_list, pad_to_bucket=self.pad_to_bucket)
                shared_map = _collate_twin_mappings(map_list, b_s["x"].shape[2])
                chunks_out.append(
                    {
                        "b_s": b_s,
                        "b_t": b_t,
                        "shared_map": shared_map,
                        "weight": len(ch) / total_n,
                    }
                )
            return {
                "use_twin": True,
                "target_T": target_T,
                "chunks": chunks_out,
                "clip_meta": _clip_meta(twin_idxs),
            }

        n_chunks = (
            2
            if (self.chunk_heavy_batches and (target_T * max_j_in_batch >= 3072) and len(clip_idxs) >= 4)
            else 1
        )
        chunks_out = []
        total_n = float(len(clip_idxs))
        for ch in _split_chunks(clip_idxs, n_chunks):
            samples = [
                build_clip_sample(
                    self.clips[idx],
                    target_T=target_T,
                    cfg=self.aug_cfg,
                    rng=rng,
                    deterministic=False,
                    apply_tag_dropout=True,
                )
                for idx in ch
            ]
            batch = collate_rig_batch(samples, pad_to_bucket=self.pad_to_bucket)
            chunks_out.append({"batch": batch, "weight": len(ch) / total_n})
        return {
            "use_twin": False,
            "target_T": target_T,
            "chunks": chunks_out,
            "clip_meta": _clip_meta(clip_idxs),
        }


def _to_device_dict(d: dict[str, Tensor], device: torch.device) -> dict[str, Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in d.items()}


# ---------------------------------------------------------------------------
# Main Production Training Loop
# ---------------------------------------------------------------------------


def train(args: argparse.Namespace) -> dict[str, Any]:
    ctx: dict[str, Any] = {}
    try:
        return _train(args, ctx)
    except BaseException as exc:
        monitor: RunMonitor | None = ctx.get("monitor")
        if monitor is not None:
            state = "interrupted" if isinstance(exc, KeyboardInterrupt) else "crashed"
            with contextlib.suppress(Exception):
                monitor.close(state=state, error=f"{type(exc).__name__}: {exc}")
        raise


def _train(args: argparse.Namespace, ctx: dict[str, Any]) -> dict[str, Any]:
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"

    dataset = PackedShardDataset(args.data, max_joints=args.max_joints, min_frames=1)
    train_clips, val_clips = split_by_skeleton(dataset.clips, val_fraction=args.val_fraction, seed=args.seed)
    train_skels = {c.skeleton_id for c in train_clips}
    val_skels = {c.skeleton_id for c in val_clips}
    assert train_skels.isdisjoint(val_skels), "Skeleton leakage detected between train and val!"

    print(
        f"Device: {gpu_name} | Preset: {args.config} | "
        f"Train: {len(train_clips)} clips ({len(train_skels)} skels) | "
        f"Val: {len(val_clips)} clips ({len(val_skels)} skels)"
    )

    cfg = ModelConfig.from_preset(args.config)
    model = RigFlowTransformer(cfg).to(device)
    use_grad_ckpt = True if args.grad_checkpoint else False
    model.set_grad_checkpointing(use_grad_ckpt)
    init_from_path = Path(args.init_from) if args.init_from else None
    ema = ModelEMA(model, decay=args.ema_decay, warmup=(init_from_path is None))
    grad_accum = max(1, int(args.grad_accum))
    num_workers = max(0, int(args.num_workers))
    compile_backend = "none"
    if args.compile and device.type == "cuda":
        # Raise BOTH recompile_limit and cache_size_limit (separate knobs in PyTorch 2.6+)
        # so all shape/block variants stay compiled without ever falling back to eager.
        if hasattr(torch._dynamo.config, "recompile_limit"):
            torch._dynamo.config.recompile_limit = max(64, int(torch._dynamo.config.recompile_limit))
        torch._dynamo.config.cache_size_limit = max(64, int(torch._dynamo.config.cache_size_limit))
        try:
            import triton  # type: ignore[import-not-found]  # noqa: F401

            compile_backend = "inductor"
        except ImportError:
            compile_backend = "aot_eager"
        # Use dynamic=True (default mode, NEVER reduce-overhead CUDA Graphs for variable (T, J)).
        # When activation checkpointing is enabled, compile per-block so Inductor cannot merge all
        # layers' recomputations into one monolithic backward graph (which spikes peak VRAM to OOM).
        if use_grad_ckpt:
            model.compile_blocks(backend=compile_backend, dynamic=True)
            compile_backend = f"{compile_backend}(per-block)"
        else:
            model = torch.compile(model, backend=compile_backend, dynamic=True)  # type: ignore[assignment]

    print(
        f"RigFlowTransformer params: {model.num_parameters():,} ({model.num_parameters() / 1e6:.2f}M) | "
        f"grad_checkpoint={use_grad_ckpt} | compile={compile_backend} | "
        f"batch_size={args.batch_size} x grad_accum={grad_accum} (eff_B={args.batch_size * grad_accum}) | "
        f"num_workers={num_workers}"
    )

    aug_cfg = AugmentConfig(
        prob_single_frame=0.30,
        temporal_min_frames=args.temporal_min_T,
        temporal_max_frames=args.temporal_max_T,
        max_joints=args.max_joints,
        enable_kinematic_aug=not args.no_aug,
    )
    sampler = MorphologyBalancedBucketSampler(
        train_clips,
        batch_size=args.batch_size,
        aug_cfg=aug_cfg,
        biped_cap=args.biped_cap,
        steps_per_epoch=max(1, math.ceil(len(train_clips) / args.batch_size)),
        seed=args.seed,
        t1_batch_mult=args.t1_batch_mult,
    )
    step_sampler = _StepPlannedMicroBatchSampler(
        base_sampler=sampler,
        grad_accum=grad_accum,
        twin_prob=args.twin_prob,
        no_aug=args.no_aug,
        seed=args.seed + 17,
    )
    worker_dataset = _RigMicroBatchDataset(
        clips=train_clips,
        aug_cfg=aug_cfg,
        pad_to_bucket=True,
        chunk_heavy_batches=True,
    )
    loader_kwargs: dict[str, Any] = {
        "batch_size": None,
        "sampler": step_sampler,
        "num_workers": num_workers,
        "pin_memory": (device.type == "cuda"),
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = max(1, int(args.prefetch_factor))
    train_loader = DataLoader(worker_dataset, **loader_kwargs)

    loss_cfg = LossConfig(use_logit_normal_tau=True)
    loss_fn = RigFlowLoss(loss_cfg)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay
    )

    warmup_steps = min(args.warmup_steps, max(1, args.steps // 10))

    def _lr_lambda(s: int) -> float:
        if s < warmup_steps:
            return float(s + 1) / float(max(warmup_steps, 1))
        progress = float(s - warmup_steps) / float(max(args.steps - warmup_steps, 1))
        progress = min(max(progress, 0.0), 1.0)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    out_dir = Path(args.out)
    start_step = 0
    best_val = math.inf

    resume_path = resolve_resume_path(out_dir, args.resume)
    if resume_path is not None:
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        raw_model = getattr(model, "_orig_mod", model)
        raw_model.load_state_dict(ckpt["model"])
        if "ema" in ckpt:
            ema.load_state_dict(ckpt["ema"])
        if init_from_path is not None:
            ema.warmup = False
            ema.decay = float(args.ema_decay)
        optimizer.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])
        start_step = int(ckpt["step"])
        best_val = float(ckpt.get("best_val", math.inf))
        print(f"Resumed cleanly from {resume_path} at step {start_step} (best_val={best_val:.5f})")
    elif init_from_path is not None:
        if not init_from_path.exists():
            raise FileNotFoundError(f"--init-from checkpoint not found: {init_from_path}")
        init_ckpt = torch.load(init_from_path, map_location=device, weights_only=False)
        ema_payload = init_ckpt.get("ema")
        if isinstance(ema_payload, dict) and isinstance(ema_payload.get("state_dict"), dict):
            init_sd = ema_payload["state_dict"]
            src_kind = "ema"
        elif isinstance(init_ckpt.get("model"), dict):
            init_sd = init_ckpt["model"]
            src_kind = "model"
        else:
            raise ValueError(f"--init-from checkpoint {init_from_path} has neither 'ema' nor 'model' weights")
        # Strip any accidental torch.compile _orig_mod prefix
        clean_sd = {k.replace("_orig_mod.", ""): v for k, v in init_sd.items()}
        raw_model = getattr(model, "_orig_mod", model)
        raw_model.load_state_dict(clean_sd)
        ema.ema.load_state_dict(clean_sd)
        ema.warmup = False
        ema.decay = float(args.ema_decay)
        src_step = init_ckpt.get("step", "?")
        print(
            f"Initialized model + EMA from {init_from_path} "
            f"(source={src_kind}, source_step={src_step}, ema_warmup=False, ema_decay={ema.decay})"
        )

    # Optional Weights & Biases logging
    wandb_run = None
    if not args.no_wandb:
        try:
            import wandb  # type: ignore[import-not-found]

            wandb_run = wandb.init(
                project=args.wandb_project,
                name=args.run_name or out_dir.name,
                config={**vars(args), **cfg.__dict__},
                resume="allow",
            )
        except Exception as exc:
            print(f"W&B unavailable ({exc}); continuing with local logging only.")

    monitor = RunMonitor(
        out_dir,
        total_steps=args.steps,
        start_step=start_step,
        every=args.monitor_every,
        run_info={"config": args.config, "gpu": gpu_name, "run_name": args.run_name or out_dir.name},
    )
    ctx["monitor"] = monitor
    if best_val < math.inf:
        monitor.best_val = best_val
    render_previews = not args.no_previews

    step = start_step
    epoch = start_step  # advance epoch seed cleanly on resume so data order doesn't repeat
    last_save_time = time.monotonic()
    last_metrics: dict[str, float] = {}
    last_val_metrics: dict[str, float] = {}

    def _backward_twin_chunk(chunk_payload: dict[str, Any], loss_scale: float) -> dict[str, float]:
        b_s = _to_device_dict(chunk_payload["b_s"], device)
        b_t = _to_device_dict(chunk_payload["b_t"], device)
        shared_map = chunk_payload["shared_map"].to(device, non_blocking=True)

        x_tau_s, v_tgt_s, tau = make_rectified_flow_step(b_s["x"], b_s["joint_mask"], logit_normal=True)
        x_tau_t, v_tgt_t, _ = make_rectified_flow_step(b_t["x"], b_t["joint_mask"], tau=tau)

        with torch.amp.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
        ):
            v_pred_s, clat_s = model(
                x_tau=x_tau_s, c=b_s["c"], tau=tau,
                d_geo=b_s["dist_geo"], d_euc=b_s["dist_euc"], rel_type=b_s["rel_type"],
                chain_ids=b_s["chain_ids"], joint_mask=b_s["joint_mask"],
                rig_morphology_id=b_s["rig_morphology_id"], rig_build_id=b_s["rig_build_id"],
                anim_tags=b_s["anim_tags"], joint_role_ids=b_s["joint_role_ids"],
                target_root_vel=b_s["target_root_vel"], mask_root_vel=b_s["mask_root_vel"],
                return_chain_latents=True,
            )
            v_pred_t, clat_t = model(
                x_tau=x_tau_t, c=b_t["c"], tau=tau,
                d_geo=b_t["dist_geo"], d_euc=b_t["dist_euc"], rel_type=b_t["rel_type"],
                chain_ids=b_t["chain_ids"], joint_mask=b_t["joint_mask"],
                rig_morphology_id=b_t["rig_morphology_id"], rig_build_id=b_t["rig_build_id"],
                anim_tags=b_t["anim_tags"], joint_role_ids=b_t["joint_role_ids"],
                target_root_vel=b_t["target_root_vel"], mask_root_vel=b_t["mask_root_vel"],
                return_chain_latents=True,
            )
            loss_s, met_s, aux_s = loss_fn(
                v_pred_s, v_tgt_s, x_tau_s, b_s["x"], tau,
                b_s["p_root_gt"], b_s["parents"], b_s["offsets_canon"], b_s["joint_mask"],
                c=b_s["c"],
                return_aux=True,
            )
            loss_t, _met_t, aux_t = loss_fn(
                v_pred_t, v_tgt_t, x_tau_t, b_t["x"], tau,
                b_t["p_root_gt"], b_t["parents"], b_t["offsets_canon"], b_t["joint_mask"],
                c=b_t["c"],
                return_aux=True,
            )
            loss_twin, met_twin = paired_twin_consistency_loss(
                x1_hat_s=aux_s["x1_hat"],
                x1_hat_twin=aux_t["x1_hat"],
                p_fk_s=aux_s["p_fk_hat"],
                p_fk_twin=aux_t["p_fk_hat"],
                chain_latents_s=clat_s,
                chain_latents_twin=clat_t,
                chain_ids_s=b_s["chain_ids"],
                chain_ids_twin=b_t["chain_ids"],
                shared_orig_to_twin=shared_map,
                joint_mask_s=b_s["joint_mask"],
                tau=tau,
                w_chain=loss_cfg.w_twin_chain,
                w_traj=loss_cfg.w_twin_traj,
            )
            loss = 0.5 * (loss_s + loss_t) + loss_twin
        met_out = {k: float(v.item()) for k, v in {**met_s, **met_twin}.items()}
        if not torch.isfinite(loss):
            met_out["__non_finite__"] = 1.0
            return met_out
        (loss * loss_scale).backward()
        return met_out

    def _backward_std_chunk(chunk_payload: dict[str, Any], loss_scale: float) -> dict[str, float]:
        batch = _to_device_dict(chunk_payload["batch"], device)
        x_tau, v_tgt, tau = make_rectified_flow_step(batch["x"], batch["joint_mask"], logit_normal=True)

        with torch.amp.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
        ):
            v_pred = model(
                x_tau=x_tau, c=batch["c"], tau=tau,
                d_geo=batch["dist_geo"], d_euc=batch["dist_euc"], rel_type=batch["rel_type"],
                chain_ids=batch["chain_ids"], joint_mask=batch["joint_mask"],
                rig_morphology_id=batch["rig_morphology_id"], rig_build_id=batch["rig_build_id"],
                anim_tags=batch["anim_tags"], joint_role_ids=batch["joint_role_ids"],
                target_root_vel=batch["target_root_vel"], mask_root_vel=batch["mask_root_vel"],
            )
            loss, metrics = loss_fn(
                v_pred, v_tgt, x_tau, batch["x"], tau,
                batch["p_root_gt"], batch["parents"], batch["offsets_canon"], batch["joint_mask"],
                c=batch["c"],
            )
        met_out = {k: float(v.item()) for k, v in metrics.items()}
        if not torch.isfinite(loss):
            met_out["__non_finite__"] = 1.0
            return met_out
        (loss * loss_scale).backward()
        return met_out

    grad_clip = float(args.grad_clip)
    spike_thresh = float(args.spike_grad_thresh)
    spikes_path = out_dir / "skipped_spikes.jsonl"
    skipped_spikes = 0

    def _log_skipped_spike(
        offending_step: int,
        target_T_val: int,
        used_twin: bool,
        non_finite: bool,
        grad_norm_val: float,
        avg_metrics: dict[str, float],
        clips_meta: list[dict[str, Any]],
    ) -> None:
        loss_terms = {
            k: avg_metrics.get(k)
            for k in (
                "loss_total",
                "loss_v_child_pos",
                "loss_v_root_delta",
                "loss_v_rot",
                "loss_v_vel",
                "loss_v_contact",
                "loss_fk_pos",
                "loss_pin_fk_pos",
                "loss_pin_rot",
                "loss_fk_vel",
                "loss_fk_accel",
                "loss_twin_total",
                "loss_twin_chain",
                "loss_twin_traj",
            )
            if k in avg_metrics
        }
        rec = {
            "step": int(offending_step),
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "T": int(target_T_val),
            "twin": bool(used_twin),
            "non_finite": bool(non_finite),
            "grad_norm": float(grad_norm_val) if math.isfinite(grad_norm_val) else str(grad_norm_val),
            "spike_grad_thresh": float(spike_thresh),
            "losses": loss_terms,
            "clips": clips_meta,
        }
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(spikes_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
            f.flush()
        clip_ids_preview = [c.get("clip_id", "?") for c in clips_meta[:8]]
        more = f" (+{len(clips_meta) - 8} more)" if len(clips_meta) > 8 else ""
        print(
            f"[SPIKE SKIP step {offending_step:6d}] T={target_T_val:2d} twin={used_twin} "
            f"non_finite={non_finite} gn={grad_norm_val:.2f} (thresh={spike_thresh:.2f}) | "
            f"v_rot={avg_metrics.get('loss_v_rot', 0.0):.4f} v_vel={avg_metrics.get('loss_v_vel', 0.0):.4f} "
            f"fk_vel={avg_metrics.get('loss_fk_vel', 0.0):.5f} fk_acc={avg_metrics.get('loss_fk_accel', 0.0):.5f} "
            f"twin={avg_metrics.get('loss_twin_total', 0.0):.5f} | clips={clip_ids_preview}{more}"
        )

    # Optional step-0 baseline validation before any updates (useful with --init-from)
    if args.val_step_zero and step == 0:
        preview_path = monitor.staging_preview_path(0) if render_previews else None
        with monitor.paused():
            last_val_metrics = evaluate_zero_shot_val(
                model=ema.ema,
                val_clips=val_clips,
                aug_cfg=aug_cfg,
                device=device,
                eval_T=min(16, args.temporal_max_T),
                autopose_steps=6,
                inbetween_steps=args.val_heun_steps,
                preview_out=preview_path,
                seed=args.seed,
            )
        print(
            f"  [VAL step {0:6d}] "
            f"inbetween_fk={last_val_metrics['inbetween_fk_mpjpe']:.4f} ({last_val_metrics['inbetween_fk_mpjpe_mm']:.1f}mm) | "
            f"ib_accel={last_val_metrics['inbetween_accel_mm']:.2f}mm ({last_val_metrics['inbetween_accel_ratio']:.2f}x GT) | "
            f"ap_pin={last_val_metrics['autopose_pinned_err']:.4f} ({last_val_metrics['autopose_pinned_err_mm']:.1f}mm) | "
            f"ap_fk={last_val_metrics['autopose_fk_mpjpe']:.4f} ({last_val_metrics['autopose_fk_mpjpe_mm']:.1f}mm) | "
            f"bl_drift={last_val_metrics['bone_len_drift']:.2e} | "
            f"contact_acc={last_val_metrics['contact_acc']:.3f}"
        )
        monitor.record_val(0, last_val_metrics, preview_local=preview_path)
        monitor.flush(0, best_val=best_val, plot=False)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    accum_count = 0
    accum_metrics_sum: dict[str, float] = {}
    accum_metrics_cnt: dict[str, int] = {}
    accum_used_twin = False
    accum_non_finite = False
    accum_last_T = 1
    accum_clips_meta: list[dict[str, Any]] = []

    while step < args.steps:
        step_sampler.set_epoch(epoch)
        epoch += 1
        for micro_payload in train_loader:
            if step >= args.steps:
                break

            use_twin = bool(micro_payload["use_twin"])
            target_T = int(micro_payload["target_T"])
            chunks = micro_payload["chunks"]
            accum_clips_meta.extend(micro_payload.get("clip_meta", []))
            micro_met: dict[str, float] = {}
            for ch in chunks:
                w_ch = float(ch["weight"])
                if use_twin:
                    cm = _backward_twin_chunk(ch, loss_scale=w_ch / float(grad_accum))
                else:
                    cm = _backward_std_chunk(ch, loss_scale=w_ch / float(grad_accum))
                if cm.pop("__non_finite__", 0.0) > 0.5:
                    accum_non_finite = True
                for k, v in cm.items():
                    micro_met[k] = micro_met.get(k, 0.0) + v * w_ch

            for k, v in micro_met.items():
                accum_metrics_sum[k] = accum_metrics_sum.get(k, 0.0) + v
                accum_metrics_cnt[k] = accum_metrics_cnt.get(k, 0) + 1
            accum_used_twin = accum_used_twin or use_twin
            accum_last_T = target_T
            accum_count += 1

            if accum_count < grad_accum:
                continue

            max_clip = grad_clip if grad_clip > 0.0 else float("inf")
            if accum_non_finite:
                grad_norm = float("nan")
            else:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_clip).item())

            avg_met = {k: accum_metrics_sum[k] / accum_metrics_cnt[k] for k in accum_metrics_sum}
            spike_guard_active = (spike_thresh > 0.0) and (
                init_from_path is not None or step >= int(args.warmup_steps)
            )
            is_non_finite = accum_non_finite or (not math.isfinite(grad_norm))
            is_spike = is_non_finite or (spike_guard_active and grad_norm > spike_thresh)

            if is_spike:
                if is_non_finite and not spike_guard_active:
                    raise AssertionError(f"Non-finite loss/grad at step {step + 1} (gn={grad_norm})")
                skipped_spikes += 1
                optimizer.zero_grad(set_to_none=True)
                step += 1
                _log_skipped_spike(
                    offending_step=step,
                    target_T_val=accum_last_T,
                    used_twin=accum_used_twin,
                    non_finite=is_non_finite,
                    grad_norm_val=grad_norm,
                    avg_metrics=avg_met,
                    clips_meta=accum_clips_meta,
                )
            else:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                raw_model = getattr(model, "_orig_mod", model)
                step += 1
                ema.update(raw_model, step)

            last_metrics = {
                "step": float(step),
                "lr": float(scheduler.get_last_lr()[0]),
                "T": float(accum_last_T),
                "twin": float(accum_used_twin),
                "grad_norm": grad_norm if math.isfinite(grad_norm) else -1.0,
                "skipped_spikes": float(skipped_spikes),
                **avg_met,
            }
            use_twin_log = accum_used_twin
            target_T_log = accum_last_T
            accum_count = 0
            accum_metrics_sum = {}
            accum_metrics_cnt = {}
            accum_used_twin = False
            accum_non_finite = False
            accum_clips_meta = []

            if not is_spike:
                monitor.observe(step, last_metrics)

            if (not is_spike) and (step == 1 or step % args.log_every == 0 or step == args.steps):
                twin_str = f" twin={last_metrics.get('loss_twin_total', 0.0):.4f}" if use_twin_log else ""
                print(
                    f"[step {step:6d}/{args.steps}] T={target_T_log:2d} lr={last_metrics['lr']:.2e} "
                    f"loss={last_metrics['loss_total']:.4f} fk={last_metrics['loss_fk_pos']:.4f} "
                    f"mpjpe={last_metrics['fk_mpjpe_norm']*2400:.1f}mm{twin_str} gn={grad_norm:.2f}"
                )
                if wandb_run is not None:
                    wandb_run.log({f"train/{k}": v for k, v in last_metrics.items()}, step=step)

            # Periodic zero-shot held-out skeleton validation
            if step % args.val_every == 0 or step == args.steps:
                # Previews render to local disk first; the monitor copies them to <out>/previews in the background
                preview_path = monitor.staging_preview_path(step) if render_previews else None
                with monitor.paused():
                    last_val_metrics = evaluate_zero_shot_val(
                        model=ema.ema,
                        val_clips=val_clips,
                        aug_cfg=aug_cfg,
                        device=device,
                        eval_T=min(16, args.temporal_max_T),
                        autopose_steps=6,
                        inbetween_steps=args.val_heun_steps,
                        preview_out=preview_path,
                        seed=args.seed,
                    )
                print(
                    f"  [VAL step {step:6d}] "
                    f"inbetween_fk={last_val_metrics['inbetween_fk_mpjpe']:.4f} ({last_val_metrics['inbetween_fk_mpjpe_mm']:.1f}mm) | "
                    f"ib_accel={last_val_metrics['inbetween_accel_mm']:.2f}mm ({last_val_metrics['inbetween_accel_ratio']:.2f}x GT) | "
                    f"ap_pin={last_val_metrics['autopose_pinned_err']:.4f} ({last_val_metrics['autopose_pinned_err_mm']:.1f}mm) | "
                    f"ap_fk={last_val_metrics['autopose_fk_mpjpe']:.4f} ({last_val_metrics['autopose_fk_mpjpe_mm']:.1f}mm) | "
                    f"bl_drift={last_val_metrics['bone_len_drift']:.2e} | "
                    f"contact_acc={last_val_metrics['contact_acc']:.3f}"
                )
                if wandb_run is not None:
                    log_dict: dict[str, Any] = {f"val/{k}": v for k, v in last_val_metrics.items()}
                    if preview_path is not None and preview_path.exists():
                        import wandb  # type: ignore[import-not-found]

                        log_dict["val/preview"] = wandb.Video(str(preview_path), fps=15, format="gif")
                    wandb_run.log(log_dict, step=step)

                val_score = last_val_metrics["inbetween_fk_mpjpe"] + last_val_metrics["autopose_fk_mpjpe"]
                if val_score < best_val:
                    best_val = val_score
                    with monitor.paused():
                        save_train_checkpoint(
                            out_dir, "best_val.pt", step, model, ema, optimizer, scheduler, best_val,
                            {**last_metrics, **last_val_metrics},
                        )
                if args.save_val_checkpoints:
                    with monitor.paused():
                        save_train_checkpoint(
                            out_dir, f"step_{step:06d}.pt", step, model, ema, optimizer, scheduler, best_val,
                            {**last_metrics, **last_val_metrics},
                        )
                monitor.record_val(step, last_val_metrics, preview_local=preview_path)
                monitor.flush(step, best_val=best_val, plot=True)
                model.train()
            elif monitor.should_flush(step):
                monitor.flush(step, best_val=best_val)

            # Atomic latest.pt checkpoint every 20 minutes (per AGENTS.md Hard Rule #3)
            if (time.monotonic() - last_save_time) >= args.save_interval_min * 60.0:
                with monitor.paused():
                    save_train_checkpoint(
                        out_dir, "latest.pt", step, model, ema, optimizer, scheduler, best_val, last_metrics
                    )
                last_save_time = time.monotonic()

    # Final atomic save
    save_train_checkpoint(
        out_dir, "latest.pt", step, model, ema, optimizer, scheduler, best_val,
        {**last_metrics, **last_val_metrics},
    )
    if wandb_run is not None:
        wandb_run.finish()
    monitor.close(step, best_val=best_val, state="finished")

    summary = {
        "step": step,
        "best_val": best_val,
        "skipped_spikes": skipped_spikes,
        "train": last_metrics,
        "val": last_val_metrics,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Production trainer for Topology-Invariant RigFlowTransformer.")
    p.add_argument("--data", type=Path, required=True, help="Directory containing packed shard_*.pt files.")
    p.add_argument("--out", type=Path, required=True, help="Output directory for checkpoints and logs.")
    p.add_argument("--config", choices=("pilot_l4", "full_a100"), default="pilot_l4")
    p.add_argument("--steps", type=int, default=100_000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation micro-batches per optimizer step.")
    p.add_argument("--t1-batch-mult", type=int, default=4, help="Batch-size multiplier for cheap T=1 Auto-Poser steps.")
    p.add_argument(
        "--num-workers",
        type=int,
        default=(0 if os.name == "nt" else 4),
        help="DataLoader worker processes for CPU augmentation/collation (default 4 on Linux, 0 on Windows).",
    )
    p.add_argument(
        "--prefetch-factor",
        type=int,
        default=4,
        help="Batches prefetched per DataLoader worker when --num-workers > 0.",
    )
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--warmup-steps", type=int, default=1000)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument(
        "--grad-clip",
        type=float,
        default=1.0,
        help="Max global L2 gradient norm for clipping (<= 0 disables clipping; default 1.0).",
    )
    p.add_argument(
        "--spike-grad-thresh",
        type=float,
        default=5.0,
        help="Skip optimizer+EMA step when unclipped grad norm exceeds this threshold after warmup "
        "(or from step 1 when --init-from is set). <= 0 disables spike skipping.",
    )
    p.add_argument(
        "--init-from",
        type=Path,
        default=None,
        help="Initialize model & EMA from checkpoint EMA (fallback to model) at step 0 with fresh "
        "optimizer/LR schedule and fixed --ema-decay (disables from-scratch EMA warmup).",
    )
    p.add_argument(
        "--save-val-checkpoints",
        action="store_true",
        help="Save <out>/step_{step:06d}.pt at every validation step without overwriting previous ones.",
    )
    p.add_argument(
        "--val-step-zero",
        action="store_true",
        help="Run a baseline held-out validation at step 0 before the first optimizer update.",
    )
    p.add_argument("--twin-prob", type=float, default=0.25, help="Probability of paired twin consistency batch.")
    p.add_argument("--biped-cap", type=float, default=0.42, help="Max biped share in morphology-balanced batches.")
    p.add_argument("--max-joints", type=int, default=96)
    p.add_argument("--temporal-min-T", type=int, default=16)
    p.add_argument("--temporal-max-T", type=int, default=64)
    p.add_argument("--val-fraction", type=float, default=0.10)
    p.add_argument("--val-every", type=int, default=2000)
    p.add_argument("--val-heun-steps", type=int, default=30)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--save-interval-min", type=float, default=20.0, help="Checkpoint interval in minutes (default 20).")
    p.add_argument("--resume", type=str, default="auto", help="'auto', 'none', or explicit checkpoint path.")
    p.add_argument("--compile", action="store_true", help="Enable torch.compile(dynamic=True) on CUDA.")
    p.add_argument(
        "--grad-checkpoint", action="store_true",
        help="Enable activation checkpointing on Transformer blocks (off by default; use to fit larger B).",
    )
    p.add_argument(
        "--no-grad-checkpoint", action="store_true",
        help="(Default) Disable activation checkpointing on Transformer blocks.",
    )
    p.add_argument("--no-aug", action="store_true", help="Disable online topology augmentations.")
    p.add_argument("--no-wandb", action="store_true", help="Disable W&B logging.")
    p.add_argument(
        "--render-previews", action="store_true",
        help="(Kept for compatibility; previews are now on by default, see --no-previews.)",
    )
    p.add_argument(
        "--no-previews", action="store_true",
        help="Disable held-out 3D stick-figure preview GIFs (<out>/previews/step_<N>.gif) at validation.",
    )
    p.add_argument(
        "--monitor-every", type=int, default=100,
        help="Steps between metrics.csv/status.json writes to --out (also written at every validation).",
    )
    p.add_argument("--wandb-project", type=str, default="neural-anim")
    p.add_argument("--run-name", type=str, default=None)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
