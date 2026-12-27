#!/usr/bin/env python3
"""Export 3 visual sanity previews (GIF + Blender-readable wireframe OBJ) from a checkpoint.

Generates side-by-side GT (green) vs. Predicted (cyan) stick-figure previews in `outputs/previews/`:
  1. `autoposer_t1.gif` (+ `.obj`): T=1 Auto-Poser 360-degree turntable with target pin markers
     (magenta) and predicted pin markers (yellow), showing both pre-IK and post-DLS-IK alignment.
  2. `inbetweener_t16.gif` (+ `.obj`): T=16 offline Heun In-Betweener side-by-side GT vs. Pred.
  3. `seamless_loop.gif` (+ `.obj`): Seamless periodic loop tiled over 2 full wrap cycles to verify
     boundary continuity across wrap frames.
"""

from __future__ import annotations

import argparse
import math
import random
import struct
import sys
import zlib
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import Tensor

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.augment import (
    AugmentConfig,
    LoadedClip,
    PackedShardDataset,
    build_clip_sample,
    collate_rig_batch,
)
from src.fk import forward_kinematics, forward_kinematics_rotmat
from src.infer import InBetweenerEngine, damped_least_squares_ik
from src.model import (
    COND_MASK_POS_IDX,
    COND_TARGET_POS_SLICE,
    ROOT_JOINT_IDX,
    ROT_SLICE,
    ModelConfig,
    RigFlowTransformer,
)
from src.rig_io import build_rig_topology, canonical_6d_to_local_rot


# ---------------------------------------------------------------------------
# Minimal Zero-Dependency GIF Writer (plus PIL/imageio if installed)
# ---------------------------------------------------------------------------


def _draw_line(img: np.ndarray, x0: int, y0: int, x1: int, y1: int, color: tuple[int, int, int], thickness: int = 1) -> None:
    H, W, _ = img.shape
    steps = max(abs(x1 - x0), abs(y1 - y0), 1)
    xs = np.round(np.linspace(x0, x1, steps + 1)).astype(np.int32)
    ys = np.round(np.linspace(y0, y1, steps + 1)).astype(np.int32)
    for dy in range(-thickness + 1, thickness):
        for dx in range(-thickness + 1, thickness):
            xx = xs + dx
            yy = ys + dy
            valid = (xx >= 0) & (xx < W) & (yy >= 0) & (yy < H)
            img[yy[valid], xx[valid]] = color


def _draw_marker(img: np.ndarray, cx: int, cy: int, color: tuple[int, int, int], radius: int = 4, cross: bool = False) -> None:
    H, W, _ = img.shape
    if cross:
        for d in range(-radius, radius + 1):
            if 0 <= cy < H and 0 <= cx + d < W:
                img[cy, cx + d] = color
            if 0 <= cy + d < H and 0 <= cx < W:
                img[cy + d, cx] = color
    else:
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                if dx * dx + dy * dy <= radius * radius:
                    yy, xx = cy + dy, cx + dx
                    if 0 <= yy < H and 0 <= xx < W:
                        img[yy, xx] = color


def _write_gif_pure_python(frames: list[np.ndarray], out_path: Path, fps: int = 15) -> None:
    """Write an animated GIF89a with a fixed 6x6x6 RGB palette (zero external dependencies)."""
    # Build 216-color RGB cube palette + 40 gray/extra entries = 256 colors
    palette = bytearray()
    levels = [0, 51, 102, 153, 204, 255]
    for r in levels:
        for g in levels:
            for b in levels:
                palette.extend((r, g, b))
    while len(palette) < 256 * 3:
        palette.extend((0, 0, 0))

    H, W, _ = frames[0].shape
    delay_cs = max(2, int(round(100.0 / max(fps, 1))))

    def _quantize(rgb: np.ndarray) -> bytes:
        q = np.round(rgb.astype(np.float32) / 51.0).astype(np.int32).clip(0, 5)
        idx = q[..., 0] * 36 + q[..., 1] * 6 + q[..., 2]
        return idx.astype(np.uint8).tobytes()

    def _lzw_encode(data: bytes, min_code_size: int = 8) -> bytes:
        clear_code = 1 << min_code_size
        eoi_code = clear_code + 1
        code_size = min_code_size + 1
        next_code = eoi_code + 1
        table: dict[bytes, int] = {bytes([i]): i for i in range(clear_code)}

        bit_buf = 0
        bit_cnt = 0
        out = bytearray()

        def _emit(code: int) -> None:
            nonlocal bit_buf, bit_cnt
            bit_buf |= code << bit_cnt
            bit_cnt += code_size
            while bit_cnt >= 8:
                out.append(bit_buf & 0xFF)
                bit_buf >>= 8
                bit_cnt -= 8

        _emit(clear_code)
        w = b""
        for b in data:
            wk = w + bytes([b])
            if wk in table:
                w = wk
            else:
                _emit(table[w])
                if next_code < 4096:
                    table[wk] = next_code
                    next_code += 1
                    if next_code > (1 << code_size) and code_size < 12:
                        code_size += 1
                else:
                    _emit(clear_code)
                    table = {bytes([i]): i for i in range(clear_code)}
                    code_size = min_code_size + 1
                    next_code = eoi_code + 1
                w = bytes([b])
        if w:
            _emit(table[w])
        _emit(eoi_code)
        if bit_cnt > 0:
            out.append(bit_buf & 0xFF)

        # Pack into GIF sub-blocks of <=255 bytes
        sub = bytearray([min_code_size])
        for i in range(0, len(out), 255):
            blk = out[i : i + 255]
            sub.append(len(blk))
            sub.extend(blk)
        sub.append(0)
        return bytes(sub)

    buf = bytearray()
    buf.extend(b"GIF89a")
    buf.extend(struct.pack("<HHBBB", W, H, 0xF7, 0, 0))  # global color table, 256 colors
    buf.extend(palette)
    # Netscape 2.0 looping extension
    buf.extend(b"\x21\xFF\x0BNETSCAPE2.0\x03\x01\x00\x00\x00")

    for frame in frames:
        buf.extend(struct.pack("<BBBBHBB", 0x21, 0xF9, 4, 0, delay_cs, 0, 0))
        buf.extend(struct.pack("<BHHHHB", 0x2C, 0, 0, W, H, 0))
        buf.extend(_lzw_encode(_quantize(frame), 8))

    buf.append(0x3B)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(bytes(buf))


def save_gif(frames: list[np.ndarray], out_path: Path, fps: int = 15) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import imageio.v2 as imageio  # type: ignore[import-not-found]

        imageio.mimsave(out_path, frames, fps=fps, loop=0)
        return out_path
    except Exception:
        try:
            from PIL import Image  # type: ignore[import-not-found]

            imgs = [Image.fromarray(f) for f in frames]
            imgs[0].save(out_path, save_all=True, append_images=imgs[1:], duration=int(1000 / fps), loop=0)
            return out_path
        except Exception:
            _write_gif_pure_python(frames, out_path, fps=fps)
            return out_path


def export_skeleton_obj(p_seq: Tensor, parents: Tensor, out_path: Path, x_offset: float = 0.0) -> Path:
    """Export a pose or multi-frame sequence as a Blender-readable wireframe .obj (lines + vertices)."""
    pts = p_seq.detach().cpu().numpy()
    if pts.ndim == 2:
        pts = pts[None, ...]
    T, J, _ = pts.shape
    par = parents.detach().cpu().tolist()

    lines: list[str] = [f"# NeuralAnim skeleton wireframe preview: T={T}, J={J}"]
    v_offset = 1
    for t in range(T):
        lines.append(f"o frame_{t:03d}")
        shift_x = x_offset + t * 0.65 if T > 1 else x_offset
        for j in range(J):
            x, y, z = pts[t, j]
            lines.append(f"v {x + shift_x:.6f} {y:.6f} {z:.6f}")
        for j, pj in enumerate(par):
            if pj >= 0:
                lines.append(f"l {v_offset + pj} {v_offset + j}")
        v_offset += J

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


# ---------------------------------------------------------------------------
# Side-by-side 3D stick-figure rendering
# ---------------------------------------------------------------------------


def _project_points(pts: np.ndarray, yaw_deg: float, size: int, scale: float = 0.90) -> tuple[np.ndarray, np.ndarray]:
    ang = math.radians(yaw_deg)
    ca, sa = math.cos(ang), math.sin(ang)
    x_rot = pts[:, 0] * ca + pts[:, 2] * sa
    y_val = pts[:, 1]
    u = np.round((x_rot * scale + 0.5) * size).astype(np.int32)
    v = np.round((0.55 - y_val * scale) * size).astype(np.int32)
    return u, v


def _render_panel(
    canvas: np.ndarray,
    pts: np.ndarray,
    parents: list[int],
    panel_idx: int,
    size: int,
    yaw_deg: float,
    bone_color: tuple[int, int, int],
    pin_idxs: list[int] | None = None,
    pin_targets: np.ndarray | None = None,
    fixed_floor_y: float | None = None,
) -> None:
    x0 = panel_idx * size
    u, v = _project_points(pts, yaw_deg=yaw_deg, size=size)
    u = u + x0

    # Ground line reference (fixed across frames when fixed_floor_y is provided so Y bounce is true)
    floor_val = fixed_floor_y if fixed_floor_y is not None else float(pts[:, 1].min())
    y_floor = int(round((0.55 - floor_val * 0.90) * size))
    if 0 <= y_floor < size:
        _draw_line(canvas, x0 + 16, y_floor, x0 + size - 16, y_floor, (55, 55, 65), thickness=1)

    for j, pj in enumerate(parents):
        if pj >= 0:
            _draw_line(canvas, int(u[pj]), int(v[pj]), int(u[j]), int(v[j]), bone_color, thickness=2)

    for j in range(len(parents)):
        _draw_marker(canvas, int(u[j]), int(v[j]), (240, 240, 245), radius=2)

    if pin_idxs:
        if pin_targets is not None:
            tu, tv = _project_points(pin_targets, yaw_deg=yaw_deg, size=size)
            tu = tu + x0
            for j in pin_idxs:
                # Target pin crosshair (magenta) + predicted handle dot (yellow)
                _draw_marker(canvas, int(tu[j]), int(tv[j]), (255, 51, 204), radius=6, cross=True)
                _draw_marker(canvas, int(u[j]), int(v[j]), (255, 255, 51), radius=3)
        else:
            for j in pin_idxs:
                _draw_marker(canvas, int(u[j]), int(v[j]), (255, 51, 204), radius=5, cross=True)


def render_autoposer_turntable(
    p_gt: Tensor,
    p_pred_pre_ik: Tensor,
    p_pred_post_ik: Tensor,
    parents: Tensor,
    pin_idxs: list[int],
    out_gif: Path,
    size: int = 256,
    n_angles: int = 24,
) -> Path:
    """Render 3-panel turntable: GT (green) | Pre-IK Neural Pred (cyan) | Post-DLS-IK (orange)."""
    pg = p_gt.detach().cpu().numpy()
    pp = p_pred_pre_ik.detach().cpu().numpy()
    pi = p_pred_post_ik.detach().cpu().numpy()
    par = parents.detach().cpu().tolist()

    frames: list[np.ndarray] = []
    for k in range(n_angles):
        yaw = (360.0 * k) / float(n_angles)
        canvas = np.full((size, size * 3, 3), 20, dtype=np.uint8)
        _render_panel(canvas, pg, par, 0, size, yaw, (51, 204, 102), pin_idxs=pin_idxs)
        _render_panel(canvas, pp, par, 1, size, yaw, (51, 204, 255), pin_idxs=pin_idxs, pin_targets=pg)
        _render_panel(canvas, pi, par, 2, size, yaw, (255, 153, 51), pin_idxs=pin_idxs, pin_targets=pg)
        # Panel separators
        canvas[:, size - 1 : size + 1] = (70, 70, 80)
        canvas[:, 2 * size - 1 : 2 * size + 1] = (70, 70, 80)
        frames.append(canvas)

    return save_gif(frames, out_gif, fps=12)


def render_sequence_side_by_side(
    p_gt: Tensor,
    p_pred: Tensor,
    parents: Tensor,
    out_gif: Path,
    keyframe_indices: set[int] | None = None,
    size: int = 256,
    fps: int = 15,
    yaw_deg: float = 28.0,
) -> Path:
    pg = p_gt.detach().cpu().numpy()
    pp = p_pred.detach().cpu().numpy()
    par = parents.detach().cpu().tolist()
    T = pg.shape[0]
    floor_gt = float(pg[..., 1].min())
    floor_pred = float(pp[..., 1].min())

    frames: list[np.ndarray] = []
    for t in range(T):
        canvas = np.full((size, size * 2, 3), 20, dtype=np.uint8)
        _render_panel(canvas, pg[t], par, 0, size, yaw_deg, (51, 204, 102), fixed_floor_y=floor_gt)
        _render_panel(canvas, pp[t], par, 1, size, yaw_deg, (51, 204, 255), fixed_floor_y=floor_pred)
        canvas[:, size - 1 : size + 1] = (70, 70, 80)
        # Progress bar at top; highlight keyframe/wrap boundaries in yellow
        bar_w = int(round(((t + 1) / float(T)) * (size * 2)))
        canvas[0:4, :bar_w] = (255, 204, 51) if (keyframe_indices and t in keyframe_indices) else (102, 153, 255)
        frames.append(canvas)

    return save_gif(frames, out_gif, fps=fps)


def detect_natural_cycle_length(clip: LoadedClip) -> int:
    """Detect exact exclusive cycle length L where frame[L] ~= frame[0] (e.g. L=24 for 25-frame Mixamo jog)."""
    T = clip.num_frames
    if T <= 10:
        return T
    d0 = (clip.p_root - clip.p_root[0:1]).norm(dim=-1).mean(dim=-1)
    best_t = int(d0[8:].argmin().item()) + 8
    if float(d0[best_t].item()) < 0.02:
        return best_t  # Exclusive period L: frames 0..L-1 wrap smoothly to frame L == frame 0
    return min(16, T)


def compute_loop_wrap_metrics(p_root: Tensor, root_pos: Tensor, scale_mm: float = 2400.0) -> dict[str, float]:
    """Compute wrap discontinuity between frame[L-1] -> frame[0] vs interior frame-to-frame deltas."""
    L = int(p_root.shape[0])
    # Add vertical root Y so ground-height dips show up in 3D positions & root_y_jump_mm
    p_y = p_root.clone()
    p_y[..., 1] = p_y[..., 1] + root_pos[:, 1:2]

    # Position step deltas: interior [t -> t+1] for t=0..L-2 vs wrap [L-1 -> 0]
    interior_pos_deltas = (p_y[1:, 1:] - p_y[:-1, 1:]).norm(dim=-1)  # (L-1, J-1)
    wrap_pos_delta = (p_y[0, 1:] - p_y[-1, 1:]).norm(dim=-1)         # (J-1,)

    # Frame-to-frame velocity vectors: v[t] = p[t+1] - p[t], with v[L-1] = p[0] - p[L-1]
    v_all = torch.cat([p_y[1:, 1:] - p_y[:-1, 1:], (p_y[0:1, 1:] - p_y[-1:, 1:])], dim=0)  # (L, J-1, 3)
    # Velocity jump (acceleration): interior |v[t] - v[t-1]| vs wrap |v[0] - v[L-1]| and |v[L-1] - v[L-2]|
    interior_vel_jumps = (v_all[1:-1] - v_all[:-2]).norm(dim=-1)     # (L-2, J-1)
    wrap_vel_jump = torch.maximum(
        (v_all[0] - v_all[-1]).norm(dim=-1),
        (v_all[-1] - v_all[-2]).norm(dim=-1),
    )

    # Root height Y wrap jump vs interior Y delta
    ry = root_pos[:, 1]
    interior_ry = (ry[1:] - ry[:-1]).abs()
    wrap_ry = (ry[0] - ry[-1]).abs()

    return {
        "cycle_frames": float(L),
        "wrap_pos_jump_max_mm": round(float(wrap_pos_delta.max().item()) * scale_mm, 2),
        "wrap_pos_jump_mean_mm": round(float(wrap_pos_delta.mean().item()) * scale_mm, 2),
        "interior_pos_delta_max_mm": round(float(interior_pos_deltas.max().item()) * scale_mm, 2),
        "interior_pos_delta_mean_mm": round(float(interior_pos_deltas.mean().item()) * scale_mm, 2),
        "wrap_vel_jump_max_mm_per_frame": round(float(wrap_vel_jump.max().item()) * scale_mm, 2),
        "wrap_vel_jump_mean_mm_per_frame": round(float(wrap_vel_jump.mean().item()) * scale_mm, 2),
        "interior_vel_jump_max_mm_per_frame": round(float(interior_vel_jumps.max().item()) * scale_mm, 2),
        "interior_vel_jump_mean_mm_per_frame": round(float(interior_vel_jumps.mean().item()) * scale_mm, 2),
        "wrap_root_y_jump_mm": round(float(wrap_ry.item()) * scale_mm, 2),
        "interior_root_y_max_mm": round(float(interior_ry.max().item()) * scale_mm, 2),
    }


# ---------------------------------------------------------------------------
# Main preview generation from checkpoint
# ---------------------------------------------------------------------------


def export_previews(
    checkpoint_path: Path,
    shards_dir: Path,
    out_dir: Path,
    clip_index: int = 0,
    seed: int = 42,
) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = ModelConfig(**ckpt["cfg"]) if "cfg" in ckpt else ModelConfig()
    model = RigFlowTransformer(cfg).to(device).eval()
    sd = ckpt["ema"]["state_dict"] if "ema" in ckpt else ckpt["model"]
    model.load_state_dict(sd)

    ds = PackedShardDataset(shards_dir, max_clips=32)
    # Pick a clean humanoid / Mixamo clip if available so poses are visually easy to judge
    mixamo_clips = [c for c in ds.clips if c.source == "mixamo" and c.num_frames >= 20]
    clip: LoadedClip = mixamo_clips[clip_index % len(mixamo_clips)] if mixamo_clips else ds.clips[clip_index % len(ds)]
    aug_cfg = AugmentConfig(enable_kinematic_aug=False, prob_unconditional=0.0)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Auto-Poser T=1 preview (GT vs Pre-IK Neural vs Post-DLS-IK, with pin markers)
    s_t1 = build_clip_sample(clip, target_T=1, cfg=aug_cfg, rng=random.Random(seed), deterministic=True)
    b_t1 = {k: v.to(device) for k, v in collate_rig_batch([s_t1]).items()}
    pin_mask_1d = b_t1["c"][0, 0, :, COND_MASK_POS_IDX] > 0.5
    pin_idxs = [j for j in pin_mask_1d.nonzero(as_tuple=False).reshape(-1).tolist() if j != ROOT_JOINT_IDX]

    with torch.no_grad(), torch.amp.autocast(
        device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
    ):
        x_ap = model.sample_euler(
            c=b_t1["c"], d_geo=b_t1["dist_geo"], d_euc=b_t1["dist_euc"], rel_type=b_t1["rel_type"],
            chain_ids=b_t1["chain_ids"], joint_mask=b_t1["joint_mask"], num_steps=6, clamp_keyframes=False,
            rig_morphology_id=b_t1["rig_morphology_id"], rig_build_id=b_t1["rig_build_id"],
            anim_tags=b_t1["anim_tags"], joint_role_ids=b_t1["joint_role_ids"],
        ).float()

    L_ap = canonical_6d_to_local_rot(x_ap[0, 0, :, ROT_SLICE], clip.parents.to(device), Q_dcc=None, return_6d=False)
    p_ap_pre = forward_kinematics_rotmat(L_ap, clip.offsets_canon.to(device), clip.parents.to(device))
    _, p_ap_post = damped_least_squares_ik(
        local_rotmats=L_ap,
        offsets_canon=clip.offsets_canon.to(device),
        parents=clip.parents.to(device),
        target_positions=b_t1["p_root_gt"][0, 0],
        pin_mask=pin_mask_1d,
        num_iters=4,
        damping=1e-3,
        lock_root_rot=True,
    )
    p_gt_t1 = b_t1["p_root_gt"][0, 0]
    pre_pin_mm = (p_ap_pre[pin_idxs] - p_gt_t1[pin_idxs]).norm(dim=-1).mean().item() * 2400.0
    post_pin_mm = (p_ap_post[pin_idxs] - p_gt_t1[pin_idxs]).norm(dim=-1).mean().item() * 2400.0

    ap_gif = render_autoposer_turntable(
        p_gt=p_gt_t1, p_pred_pre_ik=p_ap_pre, p_pred_post_ik=p_ap_post,
        parents=clip.parents, pin_idxs=pin_idxs, out_gif=out_dir / "autoposer_t1.gif",
    )
    export_skeleton_obj(p_gt_t1, clip.parents, out_dir / "autoposer_t1_gt.obj", x_offset=-0.6)
    export_skeleton_obj(p_ap_pre, clip.parents, out_dir / "autoposer_t1_pred_pre_ik.obj", x_offset=0.0)
    export_skeleton_obj(p_ap_post, clip.parents, out_dir / "autoposer_t1_pred_post_ik.obj", x_offset=0.6)

    # 2. In-Betweener T=16 preview (GT vs Predicted)
    s_ib = build_clip_sample(clip, target_T=16, cfg=aug_cfg, rng=random.Random(seed), deterministic=True)
    b_ib = {k: v.to(device) for k, v in collate_rig_batch([s_ib]).items()}
    with torch.no_grad(), torch.amp.autocast(
        device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
    ):
        x_ib = model.sample_heun(
            c=b_ib["c"], d_geo=b_ib["dist_geo"], d_euc=b_ib["dist_euc"], rel_type=b_ib["rel_type"],
            chain_ids=b_ib["chain_ids"], joint_mask=b_ib["joint_mask"], num_steps=30, clamp_keyframes=True,
            rig_morphology_id=b_ib["rig_morphology_id"], rig_build_id=b_ib["rig_build_id"],
            anim_tags=b_ib["anim_tags"], joint_role_ids=b_ib["joint_role_ids"],
            target_root_vel=b_ib["target_root_vel"], mask_root_vel=b_ib["mask_root_vel"],
        ).float()
    L_ib = canonical_6d_to_local_rot(x_ib[0, :, :, ROT_SLICE], clip.parents.to(device), Q_dcc=None, return_6d=True)
    p_ib = forward_kinematics(L_ib, clip.offsets_canon.to(device), clip.parents.to(device))
    p_gt_ib = b_ib["p_root_gt"][0]
    ib_mpjpe_mm = (p_ib[:, 1:] - p_gt_ib[:, 1:]).norm(dim=-1).mean().item() * 2400.0

    ib_gif = render_sequence_side_by_side(
        p_gt=p_gt_ib, p_pred=p_ib, parents=clip.parents,
        out_gif=out_dir / "inbetweener_t16.gif", keyframe_indices={0, 15}, fps=15,
    )
    export_skeleton_obj(p_ib, clip.parents, out_dir / "inbetweener_t16_pred.obj")

    # 3. Seamless loop preview using the clip's true exclusive cycle length L (e.g. L=24 for 25-frame Jog!)
    L_cycle = detect_natural_cycle_length(clip)
    topo = build_rig_topology(clip.rest_pos, clip.parents, joint_names=None)
    engine = InBetweenerEngine(
        model=model, topo=topo, device=device,
        rig_morphology_id=clip.rig_morphology_id, rig_build_id=clip.rig_build_id,
        joint_role_ids=clip.joint_role_ids,
    )
    # Use phase-aligned keyframes at [0, L//2] (start + mid-stride) from the true L-frame cycle
    kf_idx = [0, L_cycle // 2]
    kf_pos = clip.p_root[kf_idx].clone()
    kf_pos[:, 0] = 0.0
    kf_rot = clip.R_canon_6d[kf_idx].clone()

    # Pass average forward root velocity for natural stride propulsion during 2x generation
    mean_rv = clip.root_vel[:L_cycle].mean(dim=0)
    loop = engine.generate_seamless_loop(
        cycle_frames=L_cycle,
        cycle_keyframe_indices=kf_idx,
        cycle_keyframe_pos=kf_pos,
        cycle_keyframe_rot_6d=kf_rot,
        in_place=True,
        target_root_vel=mean_rv,
        anim_tags=clip.anim_tags,
        num_steps=30,
        apply_contact_ik=False,
        seed=seed,
    )
    p_loop = loop["p_root"]
    rp_loop = loop["root_pos"]

    # Include vertical root_pos Y in visualization so ground-height stability is honestly shown
    p_loop_vis = p_loop.clone()
    p_loop_vis[..., 1] = p_loop_vis[..., 1] + rp_loop[:, 1:2]

    p_gt_cycle = clip.p_root[:L_cycle].to(device).clone()
    rp_gt_cycle = (clip.root_pos[:L_cycle] - clip.root_pos[0:1]).to(device)
    p_gt_vis = p_gt_cycle.clone()
    p_gt_vis[..., 1] = p_gt_vis[..., 1] + rp_gt_cycle[:, 1:2]

    # Tile 2 exact exclusive cycles back-to-back (frame L-1 -> frame 0 plays right in the middle of the GIF!)
    p_loop_2x = torch.cat([p_loop_vis, p_loop_vis], dim=0)
    p_gt_2x = torch.cat([p_gt_vis, p_gt_vis], dim=0)
    loop_gif = render_sequence_side_by_side(
        p_gt=p_gt_2x, p_pred=p_loop_2x, parents=clip.parents,
        out_gif=out_dir / "seamless_loop.gif", keyframe_indices={0, L_cycle}, fps=15,
    )
    export_skeleton_obj(p_loop_vis, clip.parents, out_dir / "seamless_loop.obj")

    wrap_metrics = compute_loop_wrap_metrics(p_loop, rp_loop, scale_mm=2400.0)
    gt_wrap_metrics = compute_loop_wrap_metrics(p_gt_cycle, rp_gt_cycle, scale_mm=2400.0)
    summary = {
        "clip_id": clip.clip_id,
        "num_joints": clip.num_joints,
        "clip_total_frames": clip.num_frames,
        "natural_cycle_L": L_cycle,
        "autoposer_t1_pre_ik_pin_mm": round(pre_pin_mm, 2),
        "autoposer_t1_post_ik_pin_mm": round(post_pin_mm, 4),
        "inbetweener_t16_fk_mpjpe_mm": round(ib_mpjpe_mm, 2),
        "seamless_loop_wrap": wrap_metrics,
        "gt_cycle_wrap_ref": gt_wrap_metrics,
        "files": [str(ap_gif), str(ib_gif), str(loop_gif)],
    }
    print("Exported visual previews:")
    import json as _json

    print(_json.dumps(summary, indent=2))
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export GT vs. Predicted stick-figure GIF & OBJ previews.")
    p.add_argument("--ckpt", type=Path, required=True, help="Checkpoint .pt path.")
    p.add_argument("--shards", type=Path, default=Path("data/shards_sample"), help="Packed .pt shard directory.")
    p.add_argument("--out", type=Path, default=Path("outputs/previews"), help="Preview output directory.")
    p.add_argument("--clip-index", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    export_previews(args.ckpt, args.shards, args.out, clip_index=args.clip_index, seed=args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
