#!/usr/bin/env python3
"""Pack Linzhan/UniML3D and generic FBX/GLB rigs into compact 30 FPS .pt shards.

Static per-rig fields (`rest_pos`, `offsets_canon`, `offsets_dcc`, `Q_dcc`, `bone_lengths`,
`dist_geo`, `d_topo`/`topo_diameter`) are stored in `float32` to eliminate static bone-length
quantization drift, while dynamic per-frame motion tensors are stored in `float16` at 30 FPS.

Features:
  - Deform-tree sanitizer (default on): prunes zero-weight non-deforming leaf helpers when
    `skin_matrix` is present while preserving the primary connected skeleton tree.
  - Auto-tagger: reads UniML3D `skeletons.csv` / `clips.csv` (if present), `action_name`,
    joint `names`, and geometric heuristics to pack `rig_morphology_id`, `rig_build_id`,
    `anim_tags` (16-dim), `joint_role_ids` (12 classes), and `skeleton_id`.
  - Supports Linzhan/UniML3D (flat & nested hash-bucket folders), pure-Python `.glb`/`.gltf`,
    and `.fbx` via headless Blender bridge.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import math
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch import Tensor

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.fk import (
    accumulate_rotations,
    forward_kinematics,
    quat_to_rotmat,
    rot6d_to_rotmat,
    rotmat_to_quat,
    rotmat_to_rot6d,
)
from src.rig_io import (
    build_rig_topology,
    canonical_6d_to_local_rot,
    dcc_root_rot_to_canonical_6d,
    infer_facing_vector,
)
from src.tags import (
    infer_anim_tags,
    infer_joint_role_ids,
    infer_rig_build_id,
    infer_rig_morphology_id,
)

SCHEMA_VERSION = 2
DEFAULT_FPS = 30.0


# ---------------------------------------------------------------------------
# Intermediate raw clip & UniML3D CSV metadata lookup
# ---------------------------------------------------------------------------


@dataclass
class RawMotionClip:
    """Unnormalized motion clip in source metric coordinates prior to canonicalization."""

    clip_id: str
    source: str
    parents: np.ndarray  # (J,) int64
    rest_pos_world: np.ndarray  # (J, 3) float64
    rest_rot_world: np.ndarray  # (J, 3, 3) float64
    local_rot_dcc: np.ndarray | None = None  # (T, J, 3, 3)
    world_rot_dcc: np.ndarray | None = None  # (T, J, 3, 3)
    root_pos_world: np.ndarray | None = None  # (T, 3)
    fps: float = DEFAULT_FPS
    up_axis: tuple[float, float, float] = (0.0, 1.0, 0.0)
    forward_vec: tuple[float, float, float] | None = None
    facing_pair: tuple[int, int] | None = None
    joint_names: list[str] | None = None
    skin_matrix: np.ndarray | None = None  # optional (V, J) skinning weights
    action_name: str = ""
    skeleton_id: str = ""
    category: str = ""
    caption: str = ""


@dataclass
class UniML3DMetadataIndex:
    """Lookup tables parsed from Linzhan/UniML3D `skeletons.csv` and `clips.csv`."""

    clips_by_key: dict[tuple[str, str], dict[str, str]]
    clips_by_name: dict[str, dict[str, str]]
    skeletons_by_key: dict[tuple[str, str], dict[str, str]]

    @classmethod
    def load(cls, root_dir: Path) -> UniML3DMetadataIndex:
        clips_by_key: dict[tuple[str, str], dict[str, str]] = {}
        clips_by_name: dict[str, dict[str, str]] = {}
        skeletons_by_key: dict[tuple[str, str], dict[str, str]] = {}

        if root_dir.is_file():
            root_dir = root_dir.parent

        for csv_path in sorted(root_dir.rglob("clips.csv")):
            try:
                with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as f:
                    for row in csv.DictReader(f):
                        ds = row.get("dataset", "").strip().lower()
                        clip = row.get("clip", "").strip()
                        if clip:
                            clips_by_key[(ds, clip)] = row
                            clips_by_name[clip] = row
            except Exception:
                pass

        for csv_path in sorted(root_dir.rglob("skeletons.csv")):
            try:
                with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as f:
                    for row in csv.DictReader(f):
                        ds = row.get("dataset", "").strip().lower()
                        obj = row.get("object_type", "").strip()
                        if obj:
                            skeletons_by_key[(ds, obj)] = row
            except Exception:
                pass

        return cls(
            clips_by_key=clips_by_key,
            clips_by_name=clips_by_name,
            skeletons_by_key=skeletons_by_key,
        )

    def lookup(self, source: str, clip_id: str) -> tuple[dict[str, str], dict[str, str]]:
        ds = source.strip().lower()
        clip_row = self.clips_by_key.get((ds, clip_id)) or self.clips_by_name.get(clip_id) or {}
        obj = clip_row.get("object_type", "").strip()
        if not obj and "-" in clip_id:
            obj = clip_id.split("-", 1)[0]
        skel_row = self.skeletons_by_key.get((ds, obj), {}) if obj else {}
        return clip_row, skel_row


# ---------------------------------------------------------------------------
# Deform-tree sanitizer (prune zero-weight leaf helpers while preserving tree)
# ---------------------------------------------------------------------------


def sanitize_deform_tree(raw: RawMotionClip, weight_eps: float = 1e-6) -> RawMotionClip:
    """Iteratively prune zero-weight non-deforming leaf helper/IK joints when skin_matrix exists.

    Keeps the root joint, all weighted joints, and every ancestor needed to maintain the
    primary connected skeleton tree. No-op if `skin_matrix` is missing or empty (V == 0).
    """
    sm = raw.skin_matrix
    if sm is None or sm.ndim != 2 or sm.shape[0] == 0 or sm.shape[1] != len(raw.parents):
        return raw

    joint_weights = np.abs(sm).sum(axis=0)  # (J,)
    if float(joint_weights.max()) <= weight_eps:
        return raw

    parents = np.asarray(raw.parents, dtype=np.int64)
    J = len(parents)
    root_idx = int(np.where(parents == -1)[0][0])

    alive = np.ones((J,), dtype=bool)
    changed = True
    while changed:
        changed = False
        child_count = np.zeros((J,), dtype=np.int64)
        for j in range(J):
            if alive[j] and parents[j] >= 0:
                child_count[int(parents[j])] += 1
        for j in range(J):
            if not alive[j] or j == root_idx:
                continue
            if child_count[j] == 0 and joint_weights[j] <= weight_eps:
                if int(alive.sum()) <= 2:
                    break
                alive[j] = False
                changed = True

    if alive.all():
        return raw

    keep_indices = np.where(alive)[0]
    old_to_new = np.full((J,), -1, dtype=np.int64)
    for new_i, old_i in enumerate(keep_indices):
        old_to_new[int(old_i)] = new_i

    new_parents = np.array(
        [int(old_to_new[int(parents[old_i])]) if parents[old_i] >= 0 else -1 for old_i in keep_indices],
        dtype=np.int64,
    )

    new_facing: tuple[int, int] | None = None
    if raw.facing_pair is not None:
        a, b = raw.facing_pair
        if 0 <= a < J and 0 <= b < J and alive[a] and alive[b]:
            new_facing = (int(old_to_new[a]), int(old_to_new[b]))

    new_names = [raw.joint_names[int(i)] for i in keep_indices] if raw.joint_names is not None else None
    return RawMotionClip(
        clip_id=raw.clip_id,
        source=raw.source,
        parents=new_parents,
        rest_pos_world=raw.rest_pos_world[keep_indices],
        rest_rot_world=raw.rest_rot_world[keep_indices],
        local_rot_dcc=raw.local_rot_dcc[:, keep_indices] if raw.local_rot_dcc is not None else None,
        world_rot_dcc=raw.world_rot_dcc[:, keep_indices] if raw.world_rot_dcc is not None else None,
        root_pos_world=raw.root_pos_world,
        fps=raw.fps,
        up_axis=raw.up_axis,
        forward_vec=raw.forward_vec,
        facing_pair=new_facing,
        joint_names=new_names,
        skin_matrix=sm[:, keep_indices],
        action_name=raw.action_name,
        skeleton_id=raw.skeleton_id,
        category=raw.category,
        caption=raw.caption,
    )


# ---------------------------------------------------------------------------
# Resampling utilities (SLERP + linear interpolation to 30 FPS)
# ---------------------------------------------------------------------------


def _slerp_batch(q0: Tensor, q1: Tensor, alpha: Tensor, eps: float = 1e-6) -> Tensor:
    dot = (q0 * q1).sum(dim=-1, keepdim=True)
    q1_adj = torch.where(dot < 0.0, -q1, q1)
    dot = dot.abs().clamp(max=1.0)

    theta = torch.acos(dot.clamp(max=1.0 - 1e-7))
    sin_theta = torch.sin(theta)
    use_lerp = sin_theta < eps

    w0 = torch.sin((1.0 - alpha) * theta) / sin_theta.clamp(min=eps)
    w1 = torch.sin(alpha * theta) / sin_theta.clamp(min=eps)
    slerped = w0 * q0 + w1 * q1_adj
    lerped = (1.0 - alpha) * q0 + alpha * q1_adj
    out = torch.where(use_lerp, lerped, slerped)
    return out / torch.linalg.vector_norm(out, dim=-1, keepdim=True).clamp(min=1e-8)


def resample_rotmats_and_root(
    rotmats: Tensor,
    root_pos: Tensor,
    src_fps: float,
    target_fps: float = DEFAULT_FPS,
) -> tuple[Tensor, Tensor]:
    T = int(rotmats.shape[0])
    if T <= 1 or abs(src_fps - target_fps) < 1e-4:
        return rotmats, root_pos

    duration = (T - 1) / float(src_fps)
    n_out = max(2, int(round(duration * target_fps)) + 1)
    t_dst = torch.linspace(0.0, float(T - 1), n_out, dtype=torch.float64, device=rotmats.device)

    idx0 = torch.floor(t_dst).long().clamp(0, T - 1)
    idx1 = (idx0 + 1).clamp(0, T - 1)
    alpha = t_dst - idx0.to(torch.float64)

    rpos64 = root_pos.to(torch.float64)
    a_pos = alpha.unsqueeze(-1)
    root_out = (1.0 - a_pos) * rpos64[idx0] + a_pos * rpos64[idx1]

    quats = rotmat_to_quat(rotmats.to(torch.float64), order="wxyz")
    a_rot = alpha.view(-1, 1, 1)
    q_out = _slerp_batch(quats[idx0], quats[idx1], a_rot)
    rot_out = quat_to_rotmat(q_out, order="wxyz")
    return rot_out.to(rotmats.dtype), root_out.to(root_pos.dtype)


# ---------------------------------------------------------------------------
# Canonicalization & packing of a single RawMotionClip -> compact shard dict
# ---------------------------------------------------------------------------


def estimate_contacts(
    pos_norm: Tensor,
    is_leaf: Tensor,
    fps: float = DEFAULT_FPS,
    vel_thresh: float = 0.08,
    height_thresh: float = 0.05,
) -> Tensor:
    T, J, _ = pos_norm.shape
    if T > 1:
        vel = torch.zeros_like(pos_norm)
        vel[1:] = (pos_norm[1:] - pos_norm[:-1]) * fps
        vel[0] = vel[1]
    else:
        vel = torch.zeros_like(pos_norm)

    speed = torch.linalg.vector_norm(vel, dim=-1)
    min_y = pos_norm[..., 1].min()
    height_above_floor = pos_norm[..., 1] - min_y
    leaf_mask = is_leaf.unsqueeze(0) > 0.5

    contact = leaf_mask & (speed < vel_thresh) & (height_above_floor < height_thresh)
    return contact.to(torch.float32).unsqueeze(-1)


def _derive_skeleton_id(raw: RawMotionClip, rest_pos_norm: np.ndarray) -> str:
    if raw.skeleton_id:
        return f"{raw.source}:{raw.skeleton_id}"
    if raw.source.lower() == "mixamo":
        return f"mixamo:J{len(raw.parents)}"
    if "-" in raw.clip_id:
        return f"{raw.source}:{raw.clip_id.split('-', 1)[0]}"
    # Deterministic geometric fingerprint fallback
    sig = hashlib.sha1(
        np.asarray(raw.parents, dtype=np.int32).tobytes()
        + np.round(rest_pos_norm, 3).astype(np.float32).tobytes()
    ).hexdigest()[:12]
    return f"{raw.source}:skel_{sig}"


def pack_raw_clip(
    raw: RawMotionClip,
    target_fps: float = DEFAULT_FPS,
    verify_fk: bool = False,
    sanitize_deform: bool = True,
) -> dict[str, Any]:
    """Sanitize, canonicalize, auto-tag, resample to 30 FPS, run FK, and pack to shard dict.

    Static per-rig fields (`rest_pos`, `offsets_canon`, `offsets_dcc`, `Q_dcc`, `bone_lengths`,
    `dist_geo`, `d_topo`/`topo_diameter`) are saved in float32; dynamic trajectories in float16.
    """
    if sanitize_deform:
        raw = sanitize_deform_tree(raw)

    parents = torch.as_tensor(raw.parents, dtype=torch.long)
    rest_pos_w = torch.as_tensor(raw.rest_pos_world, dtype=torch.float64)
    rest_rot_w = torch.as_tensor(raw.rest_rot_world, dtype=torch.float64)
    J = int(parents.shape[0])

    if raw.forward_vec is not None:
        fwd_vec: Any = raw.forward_vec
    elif raw.facing_pair is not None:
        fwd_vec = infer_facing_vector(
            rest_pos_w, raw.facing_pair[0], raw.facing_pair[1], up_axis=raw.up_axis
        )
    else:
        fwd_vec = (0.0, 0.0, 1.0)

    topo = build_rig_topology(
        rest_pos_world=rest_pos_w,
        parents=parents,
        rest_rot_world=rest_rot_w,
        up_axis=raw.up_axis,
        forward_vec=fwd_vec,
        joint_names=raw.joint_names,
    )

    if raw.world_rot_dcc is not None:
        world_rot = torch.as_tensor(raw.world_rot_dcc, dtype=torch.float64)
    elif raw.local_rot_dcc is not None:
        local_rot = torch.as_tensor(raw.local_rot_dcc, dtype=torch.float64)
        world_rot = accumulate_rotations(local_rot, topo.fk_levels)
    else:
        raise ValueError(f"Clip {raw.clip_id!r} has neither local_rot_dcc nor world_rot_dcc.")

    T_raw = int(world_rot.shape[0])
    if raw.root_pos_world is not None:
        root_pos_w = torch.as_tensor(raw.root_pos_world, dtype=torch.float64)
    else:
        root_pos_w = rest_pos_w[topo.root_idx].unsqueeze(0).expand(T_raw, 3).clone()

    world_rot, root_pos_w = resample_rotmats_and_root(
        world_rot, root_pos_w, src_fps=raw.fps, target_fps=target_fps
    )
    T = int(world_rot.shape[0])

    R_align = topo.R_align.to(torch.float64)
    rot_norm_dcc = torch.matmul(R_align, world_rot)
    R_canon_6d = dcc_root_rot_to_canonical_6d(rot_norm_dcc, topo.Q_dcc)

    local_canon_6d = canonical_6d_to_local_rot(R_canon_6d, topo.parents, Q_dcc=None, return_6d=True)
    p_root = forward_kinematics(local_canon_6d, topo.offsets_canon, topo.fk_levels)

    if verify_fk:
        local_dcc_6d = canonical_6d_to_local_rot(
            R_canon_6d, topo.parents, Q_dcc=topo.Q_dcc, return_6d=True
        )
        p_root_dcc = forward_kinematics(local_dcc_6d, topo.offsets_dcc, topo.fk_levels)
        max_diff_norm = float((p_root - p_root_dcc).abs().max().item())
        # Check equivalent error at 2.4m human scale (< 0.5 mm)
        if max_diff_norm * 2400.0 > 0.5:
            raise RuntimeError(
                f"FK roundtrip verification failed on clip {raw.clip_id}: "
                f"max normalized error = {max_diff_norm:.3e} ({max_diff_norm * 2400.0:.4f} mm at 2.4m)"
            )

    scale = topo.d_topo if topo.d_topo > 1e-8 else 1.0
    t0 = root_pos_w[0:1]
    root_pos_norm = torch.matmul(root_pos_w - t0, R_align.transpose(-1, -2)) / scale
    pos_norm_world = p_root + root_pos_norm.unsqueeze(-2)

    v_root = torch.zeros_like(p_root)
    root_vel = torch.zeros_like(root_pos_norm)
    root_delta = torch.zeros_like(root_pos_norm)
    if T > 1:
        v_root[1:] = (p_root[1:] - p_root[:-1]) * target_fps
        v_root[0] = v_root[1]
        root_delta[1:] = root_pos_norm[1:] - root_pos_norm[:-1]
        root_vel[1:] = root_delta[1:] * target_fps
        root_vel[0] = root_vel[1]

    contact = estimate_contacts(pos_norm_world.to(torch.float32), topo.is_leaf, fps=target_fps)

    # Auto-tagging (CSV metadata + action_name + joint names + geometric heuristics)
    rest_pos_np = topo.rest_pos.detach().cpu().numpy()
    text_hints = " ".join(s for s in (raw.clip_id, raw.action_name, raw.caption, raw.skeleton_id) if s)
    rig_morphology_id = infer_rig_morphology_id(
        category=raw.category,
        source=raw.source,
        joint_names=raw.joint_names,
        parents=raw.parents,
        rest_pos=rest_pos_np,
    )
    rig_build_id = infer_rig_build_id(
        morphology_id=rig_morphology_id,
        text_hints=text_hints,
        rest_pos=rest_pos_np,
    )
    anim_tags = infer_anim_tags(
        text_hints=text_hints,
        source=raw.source,
        root_pos_norm=root_pos_norm.detach().cpu().numpy(),
        fps=target_fps,
    )
    joint_role_ids = infer_joint_role_ids(raw.joint_names, raw.parents)
    skeleton_id = _derive_skeleton_id(raw, rest_pos_np)

    for name, tensor in (
        ("p_root", p_root),
        ("R_canon_6d", R_canon_6d),
        ("v_root", v_root),
        ("root_pos", root_pos_norm),
        ("Q_dcc", topo.Q_dcc),
    ):
        if not torch.isfinite(tensor).all():
            raise ValueError(f"Non-finite values detected in {name} for clip {raw.clip_id!r}")

    return {
        "clip_id": raw.clip_id,
        "source": raw.source,
        "skeleton_id": skeleton_id,
        "num_frames": T,
        "num_joints": J,
        "parents": topo.parents.to(torch.int16).cpu(),
        # Static per-rig geometry stored in float32 (eliminates FP16 bone-length drift)
        "d_topo": float(topo.d_topo),
        "topo_diameter": float(topo.d_topo),
        "rest_pos": topo.rest_pos.to(torch.float32).cpu(),
        "bone_lengths": topo.bone_lengths.to(torch.float32).cpu(),
        "is_root": topo.is_root.to(torch.float32).cpu(),
        "is_leaf": topo.is_leaf.to(torch.float32).cpu(),
        "chain_ids": topo.chain_ids.to(torch.int16).cpu(),
        "chain_u": topo.chain_u.to(torch.float32).cpu(),
        "dist_geo": topo.dist_geo.to(torch.float32).cpu(),
        "offsets_canon": topo.offsets_canon.to(torch.float32).cpu(),
        "offsets_dcc": topo.offsets_dcc.to(torch.float32).cpu(),
        "Q_dcc": topo.Q_dcc.to(torch.float32).cpu(),
        # Generalization & semantic tags
        "rig_morphology_id": int(rig_morphology_id),
        "rig_build_id": int(rig_build_id),
        "anim_tags": torch.as_tensor(anim_tags, dtype=torch.float32),
        "joint_role_ids": torch.as_tensor(joint_role_ids, dtype=torch.int16),
        # Dynamic per-frame motion sequences stored compactly in float16 at 30 FPS
        "p_root": p_root.to(torch.float16).cpu(),
        "R_canon_6d": R_canon_6d.to(torch.float16).cpu(),
        "v_root": v_root.to(torch.float16).cpu(),
        "contact": contact.to(torch.float16).cpu(),
        "root_pos": root_pos_norm.to(torch.float16).cpu(),
        "root_delta": root_delta.to(torch.float16).cpu(),
        "root_vel": root_vel.to(torch.float16).cpu(),
        "joint_names": list(topo.joint_names) if topo.joint_names is not None else None,
    }


# ---------------------------------------------------------------------------
# UniML3D / generic NPZ loader
# ---------------------------------------------------------------------------


def _rot_array_to_rotmat_np(arr: np.ndarray, quat_order: str = "wxyz") -> np.ndarray:
    t = torch.as_tensor(arr, dtype=torch.float64)
    if t.ndim >= 2 and t.shape[-2:] == (3, 3):
        return t.numpy()
    if t.shape[-1] == 6:
        return rot6d_to_rotmat(t).numpy()
    if t.shape[-1] == 4:
        return quat_to_rotmat(t, order=quat_order).numpy()  # type: ignore[arg-type]
    raise ValueError(f"Unrecognized rotation array shape: {tuple(arr.shape)}")


def _load_cond_dict(cond_path: Path) -> dict[str, Any]:
    if not cond_path.exists():
        return {}
    obj = np.load(cond_path, allow_pickle=True)
    if isinstance(obj, np.ndarray) and obj.ndim == 0:
        item = obj.item()
        if isinstance(item, dict):
            return item
    if isinstance(obj, dict):
        return obj
    return {}


def _lookup_cond_entry(cond_dict: dict[str, Any], clip_stem: str) -> dict[str, Any]:
    if not cond_dict:
        return {}
    if clip_stem in cond_dict and isinstance(cond_dict[clip_stem], dict):
        return cond_dict[clip_stem]
    parts = clip_stem.split("-")
    for end in range(len(parts) - 1, 0, -1):
        prefix = "-".join(parts[:end])
        if prefix in cond_dict and isinstance(cond_dict[prefix], dict):
            return cond_dict[prefix]
    return {}


def _rest_from_local_trs(
    parents: np.ndarray,
    rest_local_pos: np.ndarray,
    rest_local_rot: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    J = len(parents)
    p_t = torch.as_tensor(parents, dtype=torch.long)
    if rest_local_rot is not None:
        l_rot = torch.as_tensor(_rot_array_to_rotmat_np(rest_local_rot), dtype=torch.float64)
    else:
        l_rot = torch.eye(3, dtype=torch.float64).unsqueeze(0).expand(J, 3, 3).clone()
    offsets = torch.as_tensor(rest_local_pos, dtype=torch.float64)
    root_idx = int((p_t == -1).nonzero(as_tuple=False)[0].item())
    root_pos = offsets[root_idx]
    pos_w, rot_w = forward_kinematics(
        rotmat_to_rot6d(l_rot), offsets, p_t, root_pos=root_pos, return_rotmats=True
    )
    return pos_w.numpy(), rot_w.numpy()


def load_uniml3d_npz(
    npz_path: Path,
    source: str = "uniml3d",
    cond_dict: dict[str, Any] | None = None,
    meta_index: UniML3DMetadataIndex | None = None,
    quat_order: str = "wxyz",
) -> RawMotionClip:
    """Load a single Linzhan/UniML3D (Stage 1 or Stage 4) or generic motion .npz clip."""
    data = dict(np.load(npz_path, allow_pickle=True))
    clip_id = npz_path.stem
    cond = _lookup_cond_entry(cond_dict or {}, clip_id)

    def _get(*keys: str) -> Any:
        for k in keys:
            if k in data:
                return data[k]
            if k in cond:
                return cond[k]
        return None

    parents_raw = _get("parents", "parent", "skeleton_parents")
    if parents_raw is None:
        raise KeyError(f"No 'parents' array found in {npz_path} or cond.npy")
    parents = np.asarray(parents_raw, dtype=np.int64).reshape(-1)
    J = len(parents)
    root_idx = int(np.where(parents == -1)[0][0])

    rest_pos_raw = _get("rest_pos", "rest_world_pos", "tpose_pos", "tpose")
    rest_rot_raw = _get("rest_rot", "rest_world_rot")
    rest_local_pos = _get("rest_local_pos", "offsets", "rest_offsets")
    rest_local_rot = _get("rest_local_rot")

    if rest_pos_raw is not None:
        rest_pos_world = np.asarray(rest_pos_raw, dtype=np.float64).reshape(J, 3)
        if rest_rot_raw is not None:
            rest_rot_world = _rot_array_to_rotmat_np(np.asarray(rest_rot_raw), quat_order=quat_order)
        elif rest_local_rot is not None:
            l_rot = torch.as_tensor(
                _rot_array_to_rotmat_np(np.asarray(rest_local_rot), quat_order=quat_order),
                dtype=torch.float64,
            )
            rest_rot_world = accumulate_rotations(l_rot, parents).numpy()
        else:
            rest_rot_world = np.broadcast_to(np.eye(3, dtype=np.float64), (J, 3, 3)).copy()
    elif rest_local_pos is not None:
        rest_pos_world, rest_rot_world = _rest_from_local_trs(
            parents,
            np.asarray(rest_local_pos, dtype=np.float64).reshape(J, 3),
            np.asarray(rest_local_rot) if rest_local_rot is not None else None,
        )
    else:
        raise KeyError(
            f"Could not find rest pose ('rest_pos', 'rest_local_pos', or 'offsets') in {npz_path}"
        )

    local_rot_raw = _get("anim_local_rot", "local_rot", "local_rotations", "local_rot_6d", "rotations")
    world_rot_raw = _get("anim_world_rot", "world_rot", "global_rot", "world_rotations", "rot6d")

    local_rot_dcc: np.ndarray | None = None
    world_rot_dcc: np.ndarray | None = None
    if world_rot_raw is not None:
        world_rot_dcc = _rot_array_to_rotmat_np(np.asarray(world_rot_raw), quat_order=quat_order)
    elif local_rot_raw is not None:
        local_rot_dcc = _rot_array_to_rotmat_np(np.asarray(local_rot_raw), quat_order=quat_order)
    else:
        raise KeyError(
            f"Could not find animation rotations ('anim_local_rot', 'world_rot', etc.) in {npz_path}"
        )

    root_pos_raw = _get("root_pos", "root_translation", "trans")
    anim_local_pos = _get("anim_local_pos")
    world_pos_raw = _get("world_pos", "positions", "global_pos")

    if root_pos_raw is not None:
        root_pos_world = np.asarray(root_pos_raw, dtype=np.float64).reshape(-1, 3)
    elif anim_local_pos is not None:
        alp = np.asarray(anim_local_pos, dtype=np.float64)
        root_pos_world = alp[:, root_idx, :] if alp.ndim == 3 else alp.reshape(-1, 3)
    elif world_pos_raw is not None:
        wp = np.asarray(world_pos_raw, dtype=np.float64)
        root_pos_world = wp[:, root_idx, :]
    else:
        root_pos_world = None

    fps_raw = _get("fps", "frame_rate")
    fps = float(np.asarray(fps_raw).item()) if fps_raw is not None else DEFAULT_FPS

    facing_raw = _get("facing_pair", "facing_joints")
    facing_pair = (int(facing_raw[0]), int(facing_raw[1])) if facing_raw is not None else None

    names_raw = _get("joint_names", "names")
    joint_names = [str(n) for n in names_raw] if names_raw is not None else None

    skin_raw = _get("skin_matrix")
    skin_matrix = np.asarray(skin_raw, dtype=np.float64) if skin_raw is not None else None

    action_raw = _get("action_name")
    action_name = str(np.asarray(action_raw).item()) if action_raw is not None else ""

    # Lookup UniML3D CSV metadata if available
    category = ""
    caption = ""
    skeleton_id = ""
    if meta_index is not None:
        clip_row, skel_row = meta_index.lookup(source, clip_id)
        category = clip_row.get("category") or skel_row.get("category") or ""
        caption = clip_row.get("caption") or ""
        skeleton_id = clip_row.get("object_type") or skel_row.get("object_type") or ""

    return RawMotionClip(
        clip_id=clip_id,
        source=source,
        parents=parents,
        rest_pos_world=rest_pos_world,
        rest_rot_world=rest_rot_world,
        local_rot_dcc=local_rot_dcc,
        world_rot_dcc=world_rot_dcc,
        root_pos_world=root_pos_world,
        fps=fps,
        up_axis=(0.0, 1.0, 0.0),
        facing_pair=facing_pair,
        joint_names=joint_names,
        skin_matrix=skin_matrix,
        action_name=action_name,
        skeleton_id=skeleton_id,
        category=category,
        caption=caption,
    )


# ---------------------------------------------------------------------------
# Pure-Python glTF 2.0 / GLB rigged animation loader
# ---------------------------------------------------------------------------

_GLTF_COMPONENT_DTYPE = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
_GLTF_TYPE_COUNT = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}


def _read_gltf_json_and_buffers(path: Path) -> tuple[dict[str, Any], list[bytes]]:
    suffix = path.suffix.lower()
    bin_chunk: bytes | None = None

    if suffix == ".glb":
        raw = path.read_bytes()
        if len(raw) < 12 or raw[:4] != b"glTF":
            raise ValueError(f"Invalid GLB header in {path}")
        _version, _total_len = struct.unpack_from("<II", raw, 4)
        offset = 12
        gltf_json: dict[str, Any] | None = None
        while offset + 8 <= len(raw):
            chunk_len, chunk_type = struct.unpack_from("<II", raw, offset)
            offset += 8
            chunk_data = raw[offset : offset + chunk_len]
            offset += chunk_len
            if chunk_type == 0x4E4F534A:
                gltf_json = json.loads(chunk_data.decode("utf-8"))
            elif chunk_type == 0x004E4942:
                bin_chunk = chunk_data
        if gltf_json is None:
            raise ValueError(f"Missing JSON chunk in GLB {path}")
    elif suffix == ".gltf":
        gltf_json = json.loads(path.read_text(encoding="utf-8"))
    else:
        raise ValueError(f"Unsupported glTF file extension: {path}")

    buffers: list[bytes] = []
    for i, buf in enumerate(gltf_json.get("buffers", [])):
        uri = buf.get("uri")
        if uri is None:
            if i == 0 and bin_chunk is not None:
                buffers.append(bin_chunk)
            else:
                raise ValueError(f"Buffer {i} in {path} has no URI and no BIN chunk.")
        elif uri.startswith("data:"):
            _, b64_data = uri.split(",", 1)
            buffers.append(base64.b64decode(b64_data))
        else:
            buffers.append((path.parent / uri).read_bytes())

    return gltf_json, buffers


def _read_gltf_accessor(gltf: dict[str, Any], buffers: list[bytes], accessor_idx: int) -> np.ndarray:
    acc = gltf["accessors"][accessor_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    buf = buffers[bv["buffer"]]

    comp_dtype = np.dtype(_GLTF_COMPONENT_DTYPE[acc["componentType"]])
    num_comps = _GLTF_TYPE_COUNT[acc["type"]]
    count = int(acc["count"])

    byte_offset = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    byte_stride = bv.get("byteStride")
    elem_size = comp_dtype.itemsize * num_comps

    if byte_stride is None or byte_stride == elem_size:
        arr = np.frombuffer(buf, dtype=comp_dtype, count=count * num_comps, offset=byte_offset)
        arr = arr.reshape((count, num_comps)) if num_comps > 1 else arr.reshape((count,))
    else:
        rows = [
            np.frombuffer(buf, dtype=comp_dtype, count=num_comps, offset=byte_offset + i * byte_stride)
            for i in range(count)
        ]
        arr = np.stack(rows, axis=0)
        if num_comps == 1:
            arr = arr.reshape((count,))

    if acc.get("normalized", False) and np.issubdtype(arr.dtype, np.integer):
        info = np.iinfo(arr.dtype)
        arr = arr.astype(np.float64) / float(info.max)
        if info.min < 0:
            arr = np.clip(arr, -1.0, 1.0)
    return arr.astype(np.float64, copy=False)


def _node_local_trs(node: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    if "matrix" in node:
        M = np.asarray(node["matrix"], dtype=np.float64).reshape(4, 4).T
        t = M[:3, 3].copy()
        u, _, vh = np.linalg.svd(M[:3, :3])
        R = u @ vh
        if np.linalg.det(R) < 0:
            u[:, -1] *= -1
            R = u @ vh
        return t, R

    t = np.asarray(node.get("translation", [0.0, 0.0, 0.0]), dtype=np.float64)
    q_xyzw = np.asarray(node.get("rotation", [0.0, 0.0, 0.0, 1.0]), dtype=np.float64)
    R = quat_to_rotmat(torch.as_tensor(q_xyzw, dtype=torch.float64), order="xyzw").numpy()
    return t, R


def _sample_gltf_track(
    times: np.ndarray,
    values: np.ndarray,
    query_times: np.ndarray,
    interpolation: str,
    is_rotation: bool,
) -> np.ndarray:
    if interpolation == "CUBICSPLINE":
        values = values.reshape(len(times), 3, -1)[:, 1, :]

    n_keys = len(times)
    if n_keys == 1:
        out = np.repeat(values[0:1], len(query_times), axis=0)
    else:
        qt = np.clip(query_times, times[0], times[-1])
        idx1 = np.searchsorted(times, qt, side="right")
        idx1 = np.clip(idx1, 1, n_keys - 1)
        idx0 = idx1 - 1

        t0 = times[idx0]
        t1 = times[idx1]
        denom = np.maximum(t1 - t0, 1e-8)
        alpha = np.where(interpolation == "STEP", 0.0, (qt - t0) / denom)

        if is_rotation:
            q_wxyz = np.concatenate([values[:, 3:4], values[:, 0:3]], axis=-1)
            q_t = torch.as_tensor(q_wxyz, dtype=torch.float64)
            q0 = q_t[torch.as_tensor(idx0, dtype=torch.long)]
            q1 = q_t[torch.as_tensor(idx1, dtype=torch.long)]
            a_t = torch.as_tensor(alpha, dtype=torch.float64).unsqueeze(-1)
            out_wxyz = _slerp_batch(q0, q1, a_t).numpy()
            return quat_to_rotmat(torch.as_tensor(out_wxyz, dtype=torch.float64), order="wxyz").numpy()
        else:
            out = (1.0 - alpha[:, None]) * values[idx0] + alpha[:, None] * values[idx1]

    if is_rotation:
        return quat_to_rotmat(torch.as_tensor(out, dtype=torch.float64), order="xyzw").numpy()
    return out


def load_glb_clips(
    glb_path: Path,
    source: str = "glb",
    target_fps: float = DEFAULT_FPS,
    include_static: bool = False,
) -> list[RawMotionClip]:
    gltf, buffers = _read_gltf_json_and_buffers(glb_path)
    nodes = gltf.get("nodes", [])
    skins = gltf.get("skins", [])
    if not skins:
        raise ValueError(f"No skin/skeleton found in {glb_path}")

    skin = skins[0]
    skin_joints: list[int] = list(skin["joints"])
    joint_set = set(skin_joints)

    node_parent: dict[int, int] = {}
    for parent_idx, node in enumerate(nodes):
        for child_idx in node.get("children", []):
            node_parent[int(child_idx)] = parent_idx

    node_to_j = {n: j for j, n in enumerate(skin_joints)}
    parents_list = [-1] * len(skin_joints)
    for j, n in enumerate(skin_joints):
        p = node_parent.get(n)
        while p is not None and p not in joint_set:
            p = node_parent.get(p)
        parents_list[j] = node_to_j[p] if p is not None else -1

    roots = [j for j, p in enumerate(parents_list) if p == -1]
    if len(roots) != 1:
        raise ValueError(f"Expected 1 skeleton root in {glb_path}, found {len(roots)}: {roots}")

    parents = np.asarray(parents_list, dtype=np.int64)
    J = len(skin_joints)
    root_idx = roots[0]

    rest_local_t = np.zeros((J, 3), dtype=np.float64)
    rest_local_R = np.zeros((J, 3, 3), dtype=np.float64)
    joint_names: list[str] = []
    for j, n in enumerate(skin_joints):
        t, R = _node_local_trs(nodes[n])
        rest_local_t[j] = t
        rest_local_R[j] = R
        joint_names.append(str(nodes[n].get("name", f"joint_{j}")))

    rest_pos_world, rest_rot_world = _rest_from_local_trs(parents, rest_local_t, rest_local_R)
    animations = gltf.get("animations", [])
    clips: list[RawMotionClip] = []

    if not animations:
        if include_static:
            clips.append(
                RawMotionClip(
                    clip_id=f"{glb_path.stem}_rest",
                    source=source,
                    parents=parents,
                    rest_pos_world=rest_pos_world,
                    rest_rot_world=rest_rot_world,
                    local_rot_dcc=rest_local_R[None, ...],
                    root_pos_world=rest_pos_world[root_idx : root_idx + 1],
                    fps=target_fps,
                    up_axis=(0.0, 1.0, 0.0),
                    joint_names=joint_names,
                    skeleton_id=glb_path.stem,
                )
            )
        return clips

    for anim_idx, anim in enumerate(animations):
        anim_name = anim.get("name") or f"anim_{anim_idx}"
        samplers = anim.get("samplers", [])
        channels = anim.get("channels", [])

        max_time = 0.0
        min_time = math.inf
        parsed_channels: list[tuple[int, str, np.ndarray, np.ndarray, str]] = []

        for ch in channels:
            target = ch.get("target", {})
            node_idx = target.get("node")
            path = target.get("path")
            if node_idx not in node_to_j or path not in ("rotation", "translation"):
                continue
            sampler = samplers[ch["sampler"]]
            times = _read_gltf_accessor(gltf, buffers, sampler["input"]).reshape(-1)
            values = _read_gltf_accessor(gltf, buffers, sampler["output"])
            interp = str(sampler.get("interpolation", "LINEAR"))
            if len(times) == 0:
                continue
            min_time = min(min_time, float(times[0]))
            max_time = max(max_time, float(times[-1]))
            parsed_channels.append((node_to_j[node_idx], path, times, values, interp))

        if not parsed_channels or not math.isfinite(min_time):
            continue

        duration = max(0.0, max_time - min_time)
        n_frames = max(1, int(round(duration * target_fps)) + 1)
        query_times = min_time + np.arange(n_frames, dtype=np.float64) / target_fps

        local_rot = np.broadcast_to(rest_local_R[None, ...], (n_frames, J, 3, 3)).copy()
        root_pos = np.broadcast_to(rest_local_t[root_idx : root_idx + 1], (n_frames, 3)).copy()

        for j_idx, path, times, values, interp in parsed_channels:
            if path == "rotation":
                local_rot[:, j_idx] = _sample_gltf_track(
                    times, values, query_times, interp, is_rotation=True
                )
            elif path == "translation" and j_idx == root_idx:
                root_pos = _sample_gltf_track(
                    times, values, query_times, interp, is_rotation=False
                )

        clips.append(
            RawMotionClip(
                clip_id=f"{glb_path.stem}_{anim_name}",
                source=source,
                parents=parents,
                rest_pos_world=rest_pos_world,
                rest_rot_world=rest_rot_world,
                local_rot_dcc=local_rot,
                root_pos_world=root_pos,
                fps=target_fps,
                up_axis=(0.0, 1.0, 0.0),
                joint_names=joint_names,
                action_name=anim_name,
                skeleton_id=glb_path.stem,
            )
        )

    return clips


# ---------------------------------------------------------------------------
# Headless Blender bridge for generic FBX (and optional GLB) rigs
# ---------------------------------------------------------------------------

_BLENDER_EXPORT_SCRIPT = r'''
import sys
from pathlib import Path
import bpy
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:]
in_path, out_npz, target_fps = Path(argv[0]), Path(argv[1]), float(argv[2])

bpy.ops.wm.read_factory_settings(use_empty=True)
ext = in_path.suffix.lower()
if ext == ".fbx":
    bpy.ops.import_scene.fbx(filepath=str(in_path), automatic_bone_orientation=False)
elif ext in (".glb", ".gltf"):
    bpy.ops.import_scene.gltf(filepath=str(in_path))
else:
    raise RuntimeError(f"Unsupported extension for Blender bridge: {ext}")

armatures = [obj for obj in bpy.context.scene.objects if obj.type == "ARMATURE"]
if not armatures:
    raise RuntimeError(f"No Armature found in {in_path}")
arm = armatures[0]
bones = list(arm.data.bones)
name_to_idx = {b.name: i for i, b in enumerate(bones)}
parents = np.array([name_to_idx[b.parent.name] if b.parent else -1 for b in bones], dtype=np.int64)
J = len(bones)
M_arm = arm.matrix_world

rest_pos = np.zeros((J, 3), dtype=np.float64)
rest_rot = np.zeros((J, 3, 3), dtype=np.float64)
for i, b in enumerate(bones):
    M = M_arm @ b.matrix_local
    rest_pos[i] = np.array(M.to_translation(), dtype=np.float64)
    rest_rot[i] = np.array(M.to_3x3().normalized(), dtype=np.float64)

scene = bpy.context.scene
src_fps = scene.render.fps / scene.render.fps_base
frame_start = int(scene.frame_start)
frame_end = int(scene.frame_end)
if arm.animation_data and arm.animation_data.action:
    r0, r1 = arm.animation_data.action.frame_range
    frame_start, frame_end = int(round(r0)), int(round(r1))

T = max(1, frame_end - frame_start + 1)
world_rot = np.zeros((T, J, 3, 3), dtype=np.float64)
root_pos = np.zeros((T, 3), dtype=np.float64)
root_idx = int(np.where(parents == -1)[0][0])

for t_i, f in enumerate(range(frame_start, frame_start + T)):
    scene.frame_set(f)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    arm_eval = arm.evaluated_get(depsgraph)
    M_aw = arm_eval.matrix_world
    for i, b in enumerate(bones):
        pb = arm_eval.pose.bones[b.name]
        M = M_aw @ pb.matrix
        world_rot[t_i, i] = np.array(M.to_3x3().normalized(), dtype=np.float64)
        if i == root_idx:
            root_pos[t_i] = np.array(M.to_translation(), dtype=np.float64)

np.savez_compressed(
    out_npz,
    parents=parents,
    rest_pos=rest_pos,
    rest_rot=rest_rot,
    world_rot=world_rot,
    root_pos=root_pos,
    fps=np.array(src_fps, dtype=np.float64),
    joint_names=np.array([b.name for b in bones]),
)
'''


def load_fbx_via_blender(
    fbx_path: Path,
    blender_bin: str = "blender",
    source: str = "fbx",
    target_fps: float = DEFAULT_FPS,
) -> RawMotionClip:
    exe = shutil.which(blender_bin) or (blender_bin if Path(blender_bin).exists() else None)
    if exe is None:
        raise FileNotFoundError(
            f"Blender executable '{blender_bin}' not found on PATH; install Blender or pass --blender-bin to pack .fbx files."
        )

    with tempfile.TemporaryDirectory(prefix="neuralanim_blender_") as tmpdir:
        tmp = Path(tmpdir)
        script_path = tmp / "export_rig.py"
        out_npz = tmp / "exported.npz"
        script_path.write_text(_BLENDER_EXPORT_SCRIPT, encoding="utf-8")

        cmd = [
            exe,
            "--background",
            "--factory-startup",
            "--python",
            str(script_path),
            "--",
            str(fbx_path),
            str(out_npz),
            str(target_fps),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0 or not out_npz.exists():
            raise RuntimeError(
                f"Blender export failed for {fbx_path} (exit {res.returncode}):\n{res.stderr}"
            )

        clip = load_uniml3d_npz(out_npz, source=source)
        clip.clip_id = fbx_path.stem
        clip.skeleton_id = fbx_path.stem
        clip.up_axis = (0.0, 0.0, 1.0)
        clip.forward_vec = (0.0, -1.0, 0.0)
        return clip


# ---------------------------------------------------------------------------
# Discovery, sharding, and optional tar packaging
# ---------------------------------------------------------------------------


def discover_inputs(
    input_path: Path,
    fmt: str = "auto",
) -> list[tuple[Path, str, Path | None]]:
    if input_path.is_file():
        return [(input_path, input_path.parent.name or "single", None)]

    allowed_exts = {
        "auto": {".npz", ".glb", ".gltf", ".fbx"},
        "uniml3d": {".npz"},
        "glb": {".glb", ".gltf"},
        "fbx": {".fbx"},
    }[fmt]

    excluded: set[str] = set()
    for fjson in input_path.rglob("filtered_clips.json"):
        try:
            payload = json.loads(fjson.read_text(encoding="utf-8"))
            if isinstance(payload, list):
                excluded.update(str(x) for x in payload)
            elif isinstance(payload, dict):
                for v in payload.values():
                    if isinstance(v, list):
                        excluded.update(str(x) for x in v)
        except Exception:
            pass

    items: list[tuple[Path, str, Path | None]] = []
    for p in sorted(input_path.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in allowed_exts:
            continue
        if p.stem in excluded:
            continue

        cond_path: Path | None = None
        source = p.parent.name
        parts_lower = [part.lower() for part in p.parts]
        if "motions" in parts_lower:
            m_idx = len(parts_lower) - 1 - parts_lower[::-1].index("motions")
            if m_idx > 0:
                source = p.parts[m_idx - 1]
                dataset_root = Path(*p.parts[:m_idx])
                cand = dataset_root / "cond.npy"
                if cand.exists():
                    cond_path = cand
        elif (p.parent / "cond.npy").exists():
            cond_path = p.parent / "cond.npy"

        items.append((p, source, cond_path))

    return items


def pack_directory(
    input_dir: Path,
    output_dir: Path,
    fmt: str = "auto",
    target_fps: float = DEFAULT_FPS,
    shard_size: int = 512,
    min_frames: int = 1,
    max_joints: int = 256,
    sort_by_joints: bool = True,
    verify_fk: bool = False,
    sanitize_deform: bool = True,
    include_static: bool = False,
    blender_bin: str = "blender",
    use_blender_for_glb: bool = False,
    quat_order: str = "wxyz",
    create_tar: bool = False,
) -> dict[str, Any]:
    """Pack all discovered clips under input_dir into 30 FPS .pt shards."""
    output_dir.mkdir(parents=True, exist_ok=True)
    inputs = discover_inputs(input_dir, fmt=fmt)
    meta_index = UniML3DMetadataIndex.load(input_dir)

    cond_cache: dict[Path, dict[str, Any]] = {}
    packed_clips: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []

    for path, source, cond_path in inputs:
        ext = path.suffix.lower()
        try:
            raw_clips: list[RawMotionClip]
            if ext == ".npz":
                cond_dict = None
                if cond_path is not None:
                    if cond_path not in cond_cache:
                        cond_cache[cond_path] = _load_cond_dict(cond_path)
                    cond_dict = cond_cache[cond_path]
                raw_clips = [
                    load_uniml3d_npz(
                        path,
                        source=source,
                        cond_dict=cond_dict,
                        meta_index=meta_index,
                        quat_order=quat_order,
                    )
                ]
            elif ext in (".glb", ".gltf") and not use_blender_for_glb:
                raw_clips = load_glb_clips(
                    path, source=source, target_fps=target_fps, include_static=include_static
                )
            elif ext == ".fbx" or (ext in (".glb", ".gltf") and use_blender_for_glb):
                raw_clips = [
                    load_fbx_via_blender(
                        path, blender_bin=blender_bin, source=source, target_fps=target_fps
                    )
                ]
            else:
                continue

            for rc in raw_clips:
                if len(rc.parents) > max_joints:
                    skipped.append(
                        {"file": str(path), "clip_id": rc.clip_id, "reason": f"J={len(rc.parents)}>{max_joints}"}
                    )
                    continue
                packed = pack_raw_clip(
                    rc,
                    target_fps=target_fps,
                    verify_fk=verify_fk,
                    sanitize_deform=sanitize_deform,
                )
                if packed["num_frames"] < min_frames:
                    skipped.append(
                        {"file": str(path), "clip_id": rc.clip_id, "reason": f"T={packed['num_frames']}<{min_frames}"}
                    )
                    continue
                packed_clips.append(packed)
        except Exception as exc:
            skipped.append({"file": str(path), "clip_id": path.stem, "reason": str(exc)})

    if sort_by_joints:
        packed_clips.sort(key=lambda c: (c["num_joints"], c["num_frames"], c["clip_id"]))

    shard_entries: list[dict[str, Any]] = []
    joint_hist: dict[str, int] = {}
    morph_hist: dict[str, int] = {}
    for c in packed_clips:
        k = str(c["num_joints"])
        joint_hist[k] = joint_hist.get(k, 0) + 1
        m = str(c["rig_morphology_id"])
        morph_hist[m] = morph_hist.get(m, 0) + 1

    for shard_idx, start in enumerate(range(0, len(packed_clips), shard_size)):
        batch = packed_clips[start : start + shard_size]
        shard_name = f"shard_{shard_idx:05d}.pt"
        shard_path = output_dir / shard_name
        payload = {
            "schema_version": SCHEMA_VERSION,
            "fps": float(target_fps),
            "dtype": "float16",
            "static_dtype": "float32",
            "clips": batch,
        }
        torch.save(payload, shard_path)
        shard_entries.append(
            {
                "file": shard_name,
                "num_clips": len(batch),
                "min_joints": min(c["num_joints"] for c in batch),
                "max_joints": max(c["num_joints"] for c in batch),
                "total_frames": sum(c["num_frames"] for c in batch),
                "size_bytes": shard_path.stat().st_size,
            }
        )

    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "fps": float(target_fps),
        "dtype": "float16",
        "static_dtype": "float32",
        "num_clips": len(packed_clips),
        "num_shards": len(shard_entries),
        "num_skipped": len(skipped),
        "joint_count_histogram": joint_hist,
        "morphology_histogram": morph_hist,
        "shards": shard_entries,
        "skipped": skipped[:200],
    }

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if create_tar:
        tar_path = output_dir.with_suffix(".tar")
        with tarfile.open(tar_path, "w") as tf:
            tf.add(manifest_path, arcname="manifest.json")
            for se in shard_entries:
                p = output_dir / se["file"]
                tf.add(p, arcname=se["file"])
        manifest["tar_path"] = str(tar_path)

    return manifest


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert Linzhan/UniML3D and FBX/GLB rigs into compact 30 FPS .pt shards."
    )
    parser.add_argument("--input", type=Path, required=True, help="Input dataset directory or file.")
    parser.add_argument("--output", type=Path, required=True, help="Output directory for .pt shards.")
    parser.add_argument("--format", choices=("auto", "uniml3d", "glb", "fbx"), default="auto")
    parser.add_argument("--fps", type=float, default=DEFAULT_FPS)
    parser.add_argument("--shard-size", type=int, default=512)
    parser.add_argument("--min-frames", type=int, default=1)
    parser.add_argument("--max-joints", type=int, default=256)
    parser.add_argument("--no-sort-by-joints", action="store_true")
    parser.add_argument("--no-sanitize-deform", action="store_true", help="Disable zero-weight helper leaf pruning.")
    parser.add_argument("--verify-fk", action="store_true")
    parser.add_argument("--include-static", action="store_true")
    parser.add_argument("--quat-order", choices=("wxyz", "xyzw"), default="wxyz")
    parser.add_argument("--blender-bin", type=str, default="blender")
    parser.add_argument("--use-blender-for-glb", action="store_true")
    parser.add_argument("--tar", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    manifest = pack_directory(
        input_dir=args.input,
        output_dir=args.output,
        fmt=args.format,
        target_fps=args.fps,
        shard_size=args.shard_size,
        min_frames=args.min_frames,
        max_joints=args.max_joints,
        sort_by_joints=not args.no_sort_by_joints,
        verify_fk=args.verify_fk,
        sanitize_deform=not args.no_sanitize_deform,
        include_static=args.include_static,
        blender_bin=args.blender_bin,
        use_blender_for_glb=args.use_blender_for_glb,
        quat_order=args.quat_order,
        create_tar=args.tar,
    )
    print(
        f"Packed {manifest['num_clips']} clips into {manifest['num_shards']} shard(s) "
        f"(skipped={manifest['num_skipped']}, fps={manifest['fps']}, "
        f"static={manifest['static_dtype']}, dynamic={manifest['dtype']})."
    )
    if "tar_path" in manifest:
        print(f"Wrote Drive-ready archive: {manifest['tar_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
