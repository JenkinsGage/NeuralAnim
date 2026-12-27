"""Dataset loading, skeleton-level splits, morphology-balanced joint bucketing, and topology augmentations.

Produces state tensor x (B, T, J, 13), conditioning tensor c (B, T, J, 19), lightweight
rig/anim/joint-role tags, target_root_vel, and optional topology-mutated twin pairs S / S'.

Explicit Joint 0 convention:
  - x[..., 0, 0:3] = world root delta Delta_p_world (strictly 0 when T == 1)
  - x[..., 0, 3:9] = world canonical 6D orientation
  - x[..., j>=1, 0:3] = root-relative 3D positions (FK anchors root at origin)
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
import torch
from torch import Tensor

from .fk import forward_kinematics, rot6d_to_rotmat, rotmat_to_rot6d
from .rig_io import (
    REL_OTHER,
    build_canonical_bone_frames,
    canonical_6d_to_local_rot,
    compute_geodesic_distances,
    compute_joint_relations,
    partition_kinematic_chains,
)
from .tags import NUM_ANIM_TAGS, NUM_JOINT_ROLES

STATE_DIM = 13
COND_DIM = 19
ROOT_JOINT_IDX = 0


@dataclass
class AugmentConfig:
    """Controls dual-speed batching, topology-breaking augmentations, and pin/tag masking."""

    # Dual-speed batching (AGENTS.md: 30% T=1, 70% T=16..64)
    prob_single_frame: float = 0.30
    temporal_min_frames: int = 16
    temporal_max_frames: int = 64

    # Kinematic & topology-breaking augmentations (all preserve exact world motion)
    prob_yaw: float = 0.80
    prob_bone_scale: float = 0.40
    bone_scale_range: tuple[float, float] = (0.85, 1.15)
    prob_collinear_subdiv: float = 0.30
    subdiv_num_bones: tuple[int, int] = (1, 4)
    subdiv_segments: tuple[int, int] = (2, 3)
    prob_fake_rest_pose: float = 0.30
    prob_leaf_prune: float = 0.25
    prob_joint_permute: float = 0.50

    # Conditioning mask probabilities
    prob_unconditional: float = 0.10
    min_sparse_targets: int = 3
    max_sparse_targets: int = 6
    prob_rot_given_pos: float = 0.50
    prob_mid_keyframe: float = 0.35

    # Lightweight tag & target_root_vel dropout (per AGENTS.md)
    prob_drop_morph_tag: float = 0.40
    prob_drop_build_tag: float = 0.40
    prob_drop_anim_tags: float = 0.50
    prob_drop_root_vel: float = 0.50
    prob_drop_roles_rig: float = 0.70
    prob_drop_roles_joint: float = 0.15

    fps: float = 30.0
    max_joints: int = 96
    enable_kinematic_aug: bool = True


@dataclass
class LoadedClip:
    """In-memory unpacked clip from a .pt shard (static fields float32, motion float32)."""

    clip_id: str
    source: str
    skeleton_id: str
    num_frames: int
    num_joints: int
    parents: Tensor  # (J,) int64
    d_topo: float
    rest_pos: Tensor  # (J, 3) float32
    bone_lengths: Tensor  # (J,) float32
    is_root: Tensor  # (J,) float32
    is_leaf: Tensor  # (J,) float32
    chain_ids: Tensor  # (J,) int64
    chain_u: Tensor  # (J,) float32
    dist_geo: Tensor  # (J, J) float32
    dist_euc: Tensor  # (J, J) float32
    rel_type: Tensor  # (J, J) int64
    offsets_canon: Tensor  # (J, 3) float32
    R_canon_rest: Tensor  # (J, 3, 3) float32
    p_root: Tensor  # (T, J, 3) float32
    R_canon_6d: Tensor  # (T, J, 6) float32
    v_root: Tensor  # (T, J, 3) float32
    contact: Tensor  # (T, J, 1) float32
    root_pos: Tensor  # (T, 3) float32
    root_delta: Tensor  # (T, 3) float32
    root_vel: Tensor  # (T, 3) float32
    rig_morphology_id: int
    rig_build_id: int
    anim_tags: Tensor  # (16,) float32
    joint_role_ids: Tensor  # (J,) int64


def _ensure_root_at_zero(clip_dict: dict[str, Any]) -> LoadedClip:
    """Unpack a shard clip dict, guaranteeing Joint 0 is root and supporting v1/v2 shards."""
    parents = clip_dict["parents"].to(torch.long)
    J = int(parents.shape[0])
    roots = (parents == -1).nonzero(as_tuple=False).reshape(-1)
    if len(roots) != 1:
        raise ValueError(f"Expected 1 root in clip {clip_dict.get('clip_id')}, found {roots.tolist()}")
    root_idx = int(roots[0].item())

    perm = torch.arange(J, dtype=torch.long)
    if root_idx != 0:
        perm[0], perm[root_idx] = root_idx, 0
        inv_perm = torch.empty_like(perm)
        inv_perm[perm] = torch.arange(J, dtype=torch.long)
        new_parents = parents[perm]
        new_parents = torch.where(new_parents >= 0, inv_perm[new_parents.clamp(min=0)], new_parents)
        parents = new_parents

    def _p1(t: Tensor) -> Tensor:
        return t[perm] if root_idx != 0 else t

    def _p2(t: Tensor) -> Tensor:
        return t[perm][:, perm] if root_idx != 0 else t

    def _pt(t: Tensor) -> Tensor:
        return t[:, perm] if root_idx != 0 else t

    rest_pos = _p1(clip_dict["rest_pos"].float())
    bone_lengths = _p1(clip_dict["bone_lengths"].float())
    is_root = _p1(clip_dict["is_root"].float())
    is_leaf = _p1(clip_dict["is_leaf"].float())
    chain_ids = _p1(clip_dict["chain_ids"].to(torch.long))
    chain_u = _p1(clip_dict["chain_u"].float())
    dist_geo = _p2(clip_dict["dist_geo"].float())
    offsets_canon = _p1(clip_dict["offsets_canon"].float())
    p_root = _pt(clip_dict["p_root"].float())
    R_canon_6d = _pt(clip_dict["R_canon_6d"].float())
    v_root = _pt(clip_dict["v_root"].float())
    contact = _pt(clip_dict["contact"].float())
    root_pos = clip_dict["root_pos"].float()
    root_vel = clip_dict["root_vel"].float()

    T = int(p_root.shape[0])
    if "root_delta" in clip_dict:
        root_delta = clip_dict["root_delta"].float()
    else:
        root_delta = torch.zeros_like(root_pos)
        if T > 1:
            root_delta[1:] = root_pos[1:] - root_pos[:-1]

    dist_euc = torch.cdist(rest_pos, rest_pos, p=2)
    rel_type = compute_joint_relations(parents)
    R_canon_rest, _, _, _ = build_canonical_bone_frames(rest_pos, parents)

    rig_morphology_id = int(clip_dict.get("rig_morphology_id", 0))
    rig_build_id = int(clip_dict.get("rig_build_id", 0))
    anim_tags = (
        clip_dict["anim_tags"].float()
        if "anim_tags" in clip_dict
        else torch.zeros((NUM_ANIM_TAGS,), dtype=torch.float32)
    )
    if "joint_role_ids" in clip_dict:
        joint_role_ids = _p1(clip_dict["joint_role_ids"].to(torch.long))
    else:
        joint_role_ids = torch.zeros((J,), dtype=torch.long)
        joint_role_ids[0] = 1

    clip_id = str(clip_dict["clip_id"])
    source = str(clip_dict.get("source", "unknown"))
    skeleton_id = str(clip_dict.get("skeleton_id", f"{source}:{clip_id.split('-', 1)[0]}"))

    return LoadedClip(
        clip_id=clip_id,
        source=source,
        skeleton_id=skeleton_id,
        num_frames=T,
        num_joints=J,
        parents=parents,
        d_topo=float(clip_dict.get("topo_diameter", clip_dict["d_topo"])),
        rest_pos=rest_pos,
        bone_lengths=bone_lengths,
        is_root=is_root,
        is_leaf=is_leaf,
        chain_ids=chain_ids,
        chain_u=chain_u,
        dist_geo=dist_geo,
        dist_euc=dist_euc,
        rel_type=rel_type,
        offsets_canon=offsets_canon,
        R_canon_rest=R_canon_rest,
        p_root=p_root,
        R_canon_6d=R_canon_6d,
        v_root=v_root,
        contact=contact,
        root_pos=root_pos,
        root_delta=root_delta,
        root_vel=root_vel,
        rig_morphology_id=rig_morphology_id,
        rig_build_id=rig_build_id,
        anim_tags=anim_tags,
        joint_role_ids=joint_role_ids,
    )


class PackedShardDataset:
    """Loads compact .pt shards produced by scripts/pack_uniml3d.py."""

    def __init__(
        self,
        shard_dir: Path | str | None = None,
        max_clips: int | None = None,
        max_joints: int = 96,
        min_frames: int = 1,
        clips: list[LoadedClip] | None = None,
    ) -> None:
        if clips is not None:
            self.clips = list(clips)
            return

        if shard_dir is None:
            raise ValueError("Provide either shard_dir or clips.")

        shard_path = Path(shard_dir)
        if shard_path.is_file():
            shard_files = [shard_path]
        else:
            shard_files = sorted(shard_path.rglob("shard_*.pt"))
        if not shard_files:
            raise FileNotFoundError(f"No shard_*.pt files found under {shard_path}")

        self.clips = []
        for sf in shard_files:
            payload = torch.load(sf, weights_only=False)
            for c in payload["clips"]:
                if c["num_joints"] > max_joints or c["num_frames"] < min_frames:
                    continue
                self.clips.append(_ensure_root_at_zero(c))
                if max_clips is not None and len(self.clips) >= max_clips:
                    break
            if max_clips is not None and len(self.clips) >= max_clips:
                break

        if not self.clips:
            raise ValueError(f"No valid clips loaded from {shard_path}")

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, idx: int) -> LoadedClip:
        return self.clips[idx]


def split_by_skeleton(
    clips: Sequence[LoadedClip],
    val_fraction: float = 0.10,
    seed: int = 42,
) -> tuple[list[LoadedClip], list[LoadedClip]]:
    """Strict skeleton-level train/val split: never splits the same skeleton_id across train & val."""
    by_skel: dict[str, list[LoadedClip]] = defaultdict(list)
    for cl in clips:
        by_skel[cl.skeleton_id].append(cl)

    skel_ids = sorted(by_skel.keys())
    if len(skel_ids) < 2:
        raise ValueError(
            f"Cannot form a skeleton-level split with fewer than 2 distinct skeletons (found {skel_ids})."
        )

    rng = random.Random(seed)
    rng.shuffle(skel_ids)

    n_val_skels = max(1, int(round(len(skel_ids) * val_fraction)))
    n_val_skels = min(n_val_skels, len(skel_ids) - 1)

    val_skels = set(skel_ids[:n_val_skels])
    train_clips: list[LoadedClip] = []
    val_clips: list[LoadedClip] = []
    for sid, group in by_skel.items():
        if sid in val_skels:
            val_clips.extend(group)
        else:
            train_clips.extend(group)

    return train_clips, val_clips


# ---------------------------------------------------------------------------
# Joint-count length bucketing & Morphology-balanced batch sampler
# ---------------------------------------------------------------------------


def _joint_bucket(num_joints: int) -> int:
    if num_joints <= 32:
        return 0
    if num_joints <= 64:
        return 1
    return 2


class JointBucketBatchSampler:
    """Joint-count length-bucketed batch sampler with dual-speed T=1 / T=16..64 support."""

    def __init__(
        self,
        clips: Sequence[LoadedClip],
        batch_size: int,
        aug_cfg: AugmentConfig | None = None,
        seed: int = 42,
        shuffle: bool = True,
        t1_batch_mult: int = 4,
    ) -> None:
        self.clips = list(clips)
        self.batch_size = max(1, min(batch_size, len(self.clips)))
        self.t1_batch_size = max(self.batch_size, min(self.batch_size * max(1, t1_batch_mult), len(self.clips)))
        self.cfg = aug_cfg or AugmentConfig()
        self.seed = seed
        self.shuffle = shuffle
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = epoch

    def __iter__(self) -> Iterator[tuple[list[int], int]]:
        rng = random.Random(self.seed + self._epoch)
        n = len(self.clips)
        order = list(range(n))
        if self.shuffle:
            order.sort(key=lambda i: (_joint_bucket(self.clips[i].num_joints), self.clips[i].num_joints + rng.uniform(-2.0, 2.0), rng.random()))
        else:
            order.sort(key=lambda i: (self.clips[i].num_joints, i))

        batches = [order[i : i + self.batch_size] for i in range(0, n, self.batch_size)]
        if self.shuffle:
            rng.shuffle(batches)

        for idxs in batches:
            if rng.random() < self.cfg.prob_single_frame:
                T = 1
                # T=1 has no temporal dim (16x cheaper), so scale up batch size for low-variance IK gradients
                if len(idxs) < self.t1_batch_size:
                    extra_pool = [j for j in order if j not in idxs]
                    need = min(self.t1_batch_size - len(idxs), len(extra_pool))
                    if need > 0:
                        idxs = list(idxs) + rng.sample(extra_pool, need)
            else:
                T = rng.randint(self.cfg.temporal_min_frames, self.cfg.temporal_max_frames)
            yield idxs, T

    def __len__(self) -> int:
        return math.ceil(len(self.clips) / self.batch_size)


class MorphologyBalancedBucketSampler:
    """Morphology-balanced, joint-count length-bucketed dual-speed batch sampler.

    Caps `biped` (morphology_id == 1) at `biped_cap` (~40-45%) when non-biped rigs exist,
    oversampling non-humanoid morphology buckets while keeping batches grouped in joint-count
    length buckets (J<=32, J<=64, J<=96).
    """

    def __init__(
        self,
        clips: Sequence[LoadedClip],
        batch_size: int,
        aug_cfg: AugmentConfig | None = None,
        biped_cap: float = 0.42,
        steps_per_epoch: int | None = None,
        seed: int = 42,
        t1_batch_mult: int = 4,
    ) -> None:
        self.clips = list(clips)
        self.batch_size = max(1, min(batch_size, len(self.clips)))
        self.t1_batch_size = max(self.batch_size, min(self.batch_size * max(1, t1_batch_mult), len(self.clips)))
        self.cfg = aug_cfg or AugmentConfig()
        self.biped_cap = biped_cap
        self.steps_per_epoch = steps_per_epoch or max(1, math.ceil(len(self.clips) / self.batch_size))
        self.seed = seed
        self._epoch = 0

        self.by_morph: dict[int, list[int]] = defaultdict(list)
        for i, c in enumerate(self.clips):
            self.by_morph[c.rig_morphology_id].append(i)

        self.biped_indices = self.by_morph.get(1, [])
        self.non_biped_morphs = [m for m in sorted(self.by_morph.keys()) if m != 1]

    def set_epoch(self, epoch: int) -> None:
        self._epoch = epoch

    def __len__(self) -> int:
        return self.steps_per_epoch

    def __iter__(self) -> Iterator[tuple[list[int], int]]:
        rng = random.Random(self.seed + self._epoch)
        total_slots = self.steps_per_epoch * self.batch_size

        # Build morphology-balanced pool for this epoch
        pool: list[int] = []
        if self.biped_indices and self.non_biped_morphs:
            n_biped = int(round(total_slots * self.biped_cap))
            n_non = total_slots - n_biped
            pool.extend(rng.choices(self.biped_indices, k=n_biped))
            for _ in range(n_non):
                m = rng.choice(self.non_biped_morphs)
                pool.append(rng.choice(self.by_morph[m]))
        else:
            pool = rng.choices(range(len(self.clips)), k=total_slots)

        # Group pool into joint-count length buckets (<=32, <=64, <=96)
        pool.sort(key=lambda i: (_joint_bucket(self.clips[i].num_joints), self.clips[i].num_joints + rng.uniform(-2.0, 2.0), rng.random()))
        batches = [pool[i : i + self.batch_size] for i in range(0, len(pool), self.batch_size)]
        rng.shuffle(batches)

        for idxs in batches[: self.steps_per_epoch]:
            if rng.random() < self.cfg.prob_single_frame:
                T = 1
                if len(idxs) < self.t1_batch_size:
                    need = self.t1_batch_size - len(idxs)
                    idxs = list(idxs) + rng.choices(pool, k=need)
            else:
                T = rng.randint(self.cfg.temporal_min_frames, self.cfg.temporal_max_frames)
            yield idxs, T


# ---------------------------------------------------------------------------
# Topology-Breaking & Kinematic Augmentations (Exact World Motion Preserved)
# ---------------------------------------------------------------------------


@dataclass
class ClipState:
    """Mutable working state of a sliced T-frame clip during online augmentation."""

    parents: Tensor          # (J,) int64
    rest_pos: Tensor         # (J, 3) float32
    bone_lengths: Tensor     # (J,) float32
    is_root: Tensor          # (J,) float32
    is_leaf: Tensor          # (J,) float32
    chain_ids: Tensor        # (J,) int64
    chain_u: Tensor          # (J,) float32
    dist_geo: Tensor         # (J, J) float32
    dist_euc: Tensor         # (J, J) float32
    rel_type: Tensor         # (J, J) int64
    offsets_canon: Tensor    # (J, 3) float32
    R_canon_rest: Tensor     # (J, 3, 3) float32
    p_root: Tensor           # (T, J, 3) float32
    R_canon_6d: Tensor       # (T, J, 6) float32
    v_root: Tensor           # (T, J, 3) float32
    contact: Tensor          # (T, J, 1) float32
    root_delta: Tensor       # (T, 3) float32
    root_vel: Tensor         # (T, 3) float32
    joint_role_ids: Tensor   # (J,) int64
    d_topo: float


def _recompute_topology_fields(
    parents: Tensor,
    rest_pos: Tensor,
    renormalize_d_topo: bool = False,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, float]:
    """Recompute all static topology tensors from (parents, rest_pos).

    Returns:
        (rest_pos_out, R_canon_rest, offsets_canon, bone_lengths, dist_geo, dist_euc,
         rel_type, chain_ids, chain_u, is_root, is_leaf, scale_factor)
    """
    dist_geo, d_topo_cur = compute_geodesic_distances(rest_pos, parents)
    scale = 1.0
    if renormalize_d_topo and d_topo_cur > 1e-8:
        scale = 1.0 / d_topo_cur
        rest_pos = rest_pos * scale
        dist_geo = dist_geo * scale

    R_canon_rest, _, offsets_canon, _ = build_canonical_bone_frames(rest_pos, parents)
    bone_lengths = torch.linalg.vector_norm(offsets_canon, dim=-1)
    dist_euc = torch.cdist(rest_pos, rest_pos, p=2)
    rel_type = compute_joint_relations(parents)
    part = partition_kinematic_chains(parents, rest_pos=rest_pos)
    return (
        rest_pos,
        R_canon_rest,
        offsets_canon,
        bone_lengths,
        dist_geo,
        dist_euc,
        rel_type,
        part.chain_ids,
        part.chain_u,
        part.is_root,
        part.is_leaf,
        scale,
    )


def apply_yaw_augmentation(
    p_root: Tensor,
    R_canon_6d: Tensor,
    v_root: Tensor,
    root_delta: Tensor,
    root_vel: Tensor,
    yaw_rad: float,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Rotate an entire clip around world +Y by yaw_rad, preserving exact FK."""
    c = math.cos(yaw_rad)
    s = math.sin(yaw_rad)
    Ry = torch.tensor(
        [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]],
        dtype=p_root.dtype,
        device=p_root.device,
    )
    p_out = torch.matmul(p_root, Ry.T)
    v_out = torch.matmul(v_root, Ry.T)
    rd_out = torch.matmul(root_delta, Ry.T)
    rv_out = torch.matmul(root_vel, Ry.T)
    R_mat = rot6d_to_rotmat(R_canon_6d)
    R_out = rotmat_to_rot6d(torch.matmul(Ry, R_mat))
    return p_out, R_out, v_out, rd_out, rv_out


def apply_bone_length_augmentation(
    rest_pos: Tensor,
    offsets_canon: Tensor,
    parents: Tensor,
    R_canon_6d: Tensor,
    root_delta: Tensor,
    root_vel: Tensor,
    scale_range: tuple[float, float],
    rng: random.Random,
    fps: float = 30.0,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Randomly scale bone lengths, re-normalize by new D_topo, and recompute exact FK."""
    J = int(parents.shape[0])
    lo, hi = scale_range
    p_list = parents.tolist()
    bone_scales_np = np.array(
        [1.0 if p_list[j] < 0 else rng.uniform(lo, hi) for j in range(J)],
        dtype=np.float32,
    )
    rest_np = rest_pos.detach().cpu().numpy()
    new_rest_np = np.zeros_like(rest_np)
    children: list[list[int]] = [[] for _ in range(J)]
    for j, p in enumerate(p_list):
        if p >= 0:
            children[p].append(j)
    queue = [0]
    head = 0
    while head < len(queue):
        u = queue[head]
        head += 1
        for v in children[u]:
            new_rest_np[v] = new_rest_np[u] + (rest_np[v] - rest_np[u]) * bone_scales_np[v]
            queue.append(v)
    new_rest = torch.from_numpy(new_rest_np).to(dtype=rest_pos.dtype, device=rest_pos.device)
    bone_scales = torch.from_numpy(bone_scales_np).to(dtype=rest_pos.dtype, device=rest_pos.device)

    dist_geo_raw, d_topo_rel = compute_geodesic_distances(new_rest, parents)
    inv_d = 1.0 / max(d_topo_rel, 1e-8)

    rest_pos_n = new_rest * inv_d
    dist_geo_n = dist_geo_raw * inv_d
    dist_euc_n = torch.cdist(rest_pos_n, rest_pos_n, p=2)
    offsets_n = offsets_canon * (bone_scales * inv_d).unsqueeze(-1)
    bone_lengths_n = torch.linalg.vector_norm(offsets_n, dim=-1)
    part = partition_kinematic_chains(parents, rest_pos=rest_pos_n)

    L_canon_6d = canonical_6d_to_local_rot(R_canon_6d, parents, Q_dcc=None, return_6d=True)
    p_root_n = forward_kinematics(L_canon_6d, offsets_n, parents)

    T = int(p_root_n.shape[0])
    v_root_n = torch.zeros_like(p_root_n)
    if T > 1:
        v_root_n[1:] = (p_root_n[1:] - p_root_n[:-1]) * fps
        v_root_n[0] = v_root_n[1]

    rd_n = root_delta * inv_d
    rv_n = root_vel * inv_d

    return (
        rest_pos_n,
        offsets_n,
        bone_lengths_n,
        dist_geo_n,
        dist_euc_n,
        part.chain_u,
        p_root_n,
        v_root_n,
        rd_n,
        rv_n,
    )


def apply_collinear_subdivision(
    state: ClipState,
    rng: random.Random,
    num_bones_range: tuple[int, int] = (1, 4),
    segments_range: tuple[int, int] = (2, 3),
    max_joints: int = 96,
    fps: float = 30.0,
) -> tuple[ClipState, Tensor]:
    """(a) Collinear bone subdivision preserving EXACT world motion on all original joints.

    Splits 1..4 non-zero-length bones into 2..3 collinear segments, rebuilds canonical bone
    frames, geodesic distances, relations, and chain IDs, and guarantees identical world
    joint positions for all original joints via exact physical rotation delta W_j(t).

    Returns:
        (new_state, orig_to_new_indices) where orig_to_new_indices has shape (J_orig,).
    """
    J = int(state.parents.shape[0])
    T = int(state.p_root.shape[0])
    orig_to_new = torch.arange(J, dtype=torch.long)

    # Candidate non-root bones with non-trivial length
    candidates = [
        j for j in range(1, J) if float(state.bone_lengths[j].item()) > 1e-4
    ]
    room = max_joints - J
    if not candidates or room <= 0:
        return state, orig_to_new

    k_bones = rng.randint(num_bones_range[0], min(num_bones_range[1], len(candidates)))
    chosen = rng.sample(candidates, k_bones)

    # Compute exact physical world rotation deltas W_j(t) = R_canon_old(t) @ R_canon_rest_old^T
    R_old = rot6d_to_rotmat(state.R_canon_6d)  # (T, J, 3, 3)
    W_old = torch.matmul(R_old, state.R_canon_rest.transpose(-1, -2).unsqueeze(0))  # (T, J, 3, 3)

    new_parents = state.parents.tolist()
    new_rest_list = [state.rest_pos[j].clone() for j in range(J)]
    new_W_list = [W_old[:, j] for j in range(J)]
    new_contact_list = [state.contact[:, j] for j in range(J)]
    new_roles_list = state.joint_role_ids.tolist()

    for c_idx in chosen:
        segs = rng.randint(segments_range[0], segments_range[1])
        n_insert = segs - 1
        if len(new_parents) + n_insert > max_joints:
            n_insert = max_joints - len(new_parents)
            segs = n_insert + 1
        if n_insert <= 0:
            break

        p_idx = int(new_parents[c_idx])
        p_pos = new_rest_list[p_idx]
        c_pos = new_rest_list[c_idx]
        prev = p_idx
        for m in range(1, segs):
            frac = float(m) / float(segs)
            idx_new = len(new_parents)
            new_parents.append(prev)
            new_rest_list.append((1.0 - frac) * p_pos + frac * c_pos)
            # Rigidly rides with parent bone's physical rotation W_p(t) -> exact world motion!
            new_W_list.append(W_old[:, p_idx])
            new_contact_list.append(torch.zeros((T, 1), dtype=state.contact.dtype))
            new_roles_list.append(new_roles_list[p_idx])
            prev = idx_new
        new_parents[c_idx] = prev

    parents_t = torch.tensor(new_parents, dtype=torch.long)
    rest_t = torch.stack(new_rest_list, dim=0)
    (
        rest_n,
        R_canon_rest_n,
        offsets_n,
        bl_n,
        d_geo_n,
        d_euc_n,
        rel_n,
        cids_n,
        cu_n,
        is_root_n,
        is_leaf_n,
        _,
    ) = _recompute_topology_fields(parents_t, rest_t, renormalize_d_topo=False)

    W_new = torch.stack(new_W_list, dim=1)  # (T, J_new, 3, 3)
    R_canon_new = torch.matmul(W_new, R_canon_rest_n.unsqueeze(0))
    R_canon_6d_new = rotmat_to_rot6d(R_canon_new)

    L_canon_6d = canonical_6d_to_local_rot(R_canon_6d_new, parents_t, Q_dcc=None, return_6d=True)
    p_root_new = forward_kinematics(L_canon_6d, offsets_n, parents_t)

    v_root_new = torch.zeros_like(p_root_new)
    if T > 1:
        v_root_new[1:] = (p_root_new[1:] - p_root_new[:-1]) * fps
        v_root_new[0] = v_root_new[1]

    return (
        ClipState(
            parents=parents_t,
            rest_pos=rest_n,
            bone_lengths=bl_n,
            is_root=is_root_n,
            is_leaf=is_leaf_n,
            chain_ids=cids_n,
            chain_u=cu_n,
            dist_geo=d_geo_n,
            dist_euc=d_euc_n,
            rel_type=rel_n,
            offsets_canon=offsets_n,
            R_canon_rest=R_canon_rest_n,
            p_root=p_root_new,
            R_canon_6d=R_canon_6d_new,
            v_root=v_root_new,
            contact=torch.stack(new_contact_list, dim=1),
            root_delta=state.root_delta.clone(),
            root_vel=state.root_vel.clone(),
            joint_role_ids=torch.tensor(new_roles_list, dtype=torch.long),
            d_topo=state.d_topo,
        ),
        orig_to_new,
    )


def apply_fake_rest_pose(
    state: ClipState,
    source_p_root_pool: Tensor,
    source_R_canon_6d_pool: Tensor,
    rng: random.Random,
    rest_frame_idx: int | None = None,
) -> ClipState:
    """(b) Fake rest-pose perturbation: swap rest pose to a bent/A-pose frame from the clip
    while preserving EXACT world target motion p_root(t) to machine precision.

    Let R_rest_pose = R_canon_old(t_rest). Then:
      W_new(t) = R_canon_old(t) @ R_rest_pose^T
      R_canon_new(t) = W_new(t) @ R_canon_rest_new
    which guarantees R_canon_new(t) @ offsets_canon_new == p_root_old(t) - p_root_old(parent, t).
    """
    T_pool = int(source_p_root_pool.shape[0])
    if T_pool == 0:
        return state

    f_idx = rest_frame_idx if rest_frame_idx is not None else rng.randint(0, T_pool - 1)
    f_idx = max(0, min(f_idx, T_pool - 1))

    # Reconstruct new_rest_pos via exact FP32 FK from float32 offsets_canon so D_topo == 1.000000
    # with zero float16 p_root quantization jitter
    L_fake_rest = canonical_6d_to_local_rot(
        source_R_canon_6d_pool[f_idx].float(), state.parents, Q_dcc=None, return_6d=True
    )
    new_rest_pos = forward_kinematics(L_fake_rest, state.offsets_canon.float(), state.parents)
    R_at_rest_frame = rot6d_to_rotmat(source_R_canon_6d_pool[f_idx].float())  # (J, 3, 3)

    # Fake rest-pose swap preserves parents, bone_lengths, dist_geo, rel_type, chain_ids,
    # chain_u, is_root, and is_leaf identically; only canonical frames & dist_euc change!
    R_canon_rest_n, _, offsets_n, _ = build_canonical_bone_frames(new_rest_pos, state.parents)
    rest_n = new_rest_pos
    bl_n = state.bone_lengths
    d_geo_n = state.dist_geo
    d_euc_n = torch.cdist(rest_n, rest_n, p=2)
    rel_n = state.rel_type
    cids_n = state.chain_ids
    cu_n = state.chain_u
    is_root_n = state.is_root
    is_leaf_n = state.is_leaf

    # Transform animated orientations into the new rest-pose canonical basis
    R_old = rot6d_to_rotmat(state.R_canon_6d)  # (T, J, 3, 3)
    W_new = torch.matmul(R_old, R_at_rest_frame.transpose(-1, -2).unsqueeze(0))
    R_canon_new = torch.matmul(W_new, R_canon_rest_n.unsqueeze(0))
    R_canon_6d_new = rotmat_to_rot6d(R_canon_new)

    # Re-run exact FK to guarantee p_root consistency (matches state.p_root to <1e-5)
    L_canon_6d = canonical_6d_to_local_rot(R_canon_6d_new, state.parents, Q_dcc=None, return_6d=True)
    p_root_new = forward_kinematics(L_canon_6d, offsets_n, state.parents)

    return ClipState(
        parents=state.parents,
        rest_pos=rest_n,
        bone_lengths=bl_n,
        is_root=is_root_n,
        is_leaf=is_leaf_n,
        chain_ids=cids_n,
        chain_u=cu_n,
        dist_geo=d_geo_n,
        dist_euc=d_euc_n,
        rel_type=rel_n,
        offsets_canon=offsets_n,
        R_canon_rest=R_canon_rest_n,
        p_root=p_root_new,
        R_canon_6d=R_canon_6d_new,
        v_root=state.v_root.clone(),
        contact=state.contact.clone(),
        root_delta=state.root_delta.clone(),
        root_vel=state.root_vel.clone(),
        joint_role_ids=state.joint_role_ids.clone(),
        d_topo=state.d_topo,
    )


def apply_random_leaf_pruning(
    state: ClipState,
    rng: random.Random,
    min_remaining_joints: int = 8,
    fps: float = 30.0,
) -> tuple[ClipState, Tensor]:
    """(c) Randomly prune terminal leaf chains (e.g., fingers, ears, tail tips).

    Preserves exact physical motion on all surviving joints (re-normalized by updated D_topo).
    Returns (new_state, kept_old_indices).
    """
    J = int(state.parents.shape[0])
    if J <= min_remaining_joints + 1:
        return state, torch.arange(J, dtype=torch.long)

    part = partition_kinematic_chains(state.parents, rest_pos=state.rest_pos)
    # Candidate leaf chains: terminal node is a leaf and chain does not contain root
    leaf_chains: list[tuple[int, ...]] = [
        ch for ch in part.chains if 0 not in ch and float(state.is_leaf[ch[-1]].item()) > 0.5
    ]
    if len(leaf_chains) <= 2:
        return state, torch.arange(J, dtype=torch.long)

    # Preferentially prune shorter terminal chains (fingers/ears/tips) or individual terminal leaves
    n_drop_chains = rng.randint(1, min(4, len(leaf_chains) - 2))
    # Weight shorter chains slightly higher
    weights = [1.0 / (len(ch) + 0.5) for ch in leaf_chains]
    to_drop: set[int] = set()
    pool = list(leaf_chains)
    pool_w = list(weights)
    for _ in range(n_drop_chains):
        if not pool:
            break
        picked_idx = rng.choices(range(len(pool)), weights=pool_w, k=1)[0]
        ch = pool.pop(picked_idx)
        pool_w.pop(picked_idx)
        # Either prune whole short terminal chain (e.g. finger) or just its distal half
        drop_nodes = list(ch) if len(ch) <= 3 else list(ch[len(ch) // 2 :])
        if J - len(to_drop | set(drop_nodes)) >= min_remaining_joints:
            to_drop.update(drop_nodes)

    if not to_drop:
        return state, torch.arange(J, dtype=torch.long)

    keep = [j for j in range(J) if j not in to_drop]
    keep_t = torch.tensor(keep, dtype=torch.long)
    old_to_new = {old: new for new, old in enumerate(keep)}
    new_parents = torch.tensor(
        [old_to_new[int(state.parents[old].item())] if int(state.parents[old].item()) >= 0 else -1 for old in keep],
        dtype=torch.long,
    )

    # Preserve exact physical world rotation deltas W_j(t) when a parent loses a child branch
    R_old = rot6d_to_rotmat(state.R_canon_6d[:, keep_t])
    W_keep = torch.matmul(R_old, state.R_canon_rest[keep_t].transpose(-1, -2).unsqueeze(0))

    (
        rest_n,
        R_canon_rest_n,
        offsets_n,
        bl_n,
        d_geo_n,
        d_euc_n,
        rel_n,
        cids_n,
        cu_n,
        is_root_n,
        is_leaf_n,
        scale,
    ) = _recompute_topology_fields(new_parents, state.rest_pos[keep_t], renormalize_d_topo=True)

    R_canon_new = torch.matmul(W_keep, R_canon_rest_n.unsqueeze(0))
    R_canon_6d_new = rotmat_to_rot6d(R_canon_new)

    L_canon_6d = canonical_6d_to_local_rot(R_canon_6d_new, new_parents, Q_dcc=None, return_6d=True)
    p_root_new = forward_kinematics(L_canon_6d, offsets_n, new_parents)

    T = int(p_root_new.shape[0])
    v_root_new = torch.zeros_like(p_root_new)
    if T > 1:
        v_root_new[1:] = (p_root_new[1:] - p_root_new[:-1]) * fps
        v_root_new[0] = v_root_new[1]

    return (
        ClipState(
            parents=new_parents,
            rest_pos=rest_n,
            bone_lengths=bl_n,
            is_root=is_root_n,
            is_leaf=is_leaf_n,
            chain_ids=cids_n,
            chain_u=cu_n,
            dist_geo=d_geo_n,
            dist_euc=d_euc_n,
            rel_type=rel_n,
            offsets_canon=offsets_n,
            R_canon_rest=R_canon_rest_n,
            p_root=p_root_new,
            R_canon_6d=R_canon_6d_new,
            v_root=v_root_new,
            contact=state.contact[:, keep_t],
            root_delta=state.root_delta * scale,
            root_vel=state.root_vel * scale,
            joint_role_ids=state.joint_role_ids[keep_t],
            d_topo=state.d_topo / max(scale, 1e-8),
        ),
        keep_t,
    )


def apply_joint_permutation(
    state: ClipState,
    rng: random.Random,
) -> tuple[ClipState, Tensor]:
    """(d) Randomly permute non-root joint indices while strictly keeping Joint 0 as root.

    Returns (new_state, perm) where new_joint[i] == old_joint[perm[i]].
    """
    J = int(state.parents.shape[0])
    if J <= 2:
        return state, torch.arange(J, dtype=torch.long)

    non_root = list(range(1, J))
    rng.shuffle(non_root)
    perm = torch.tensor([0] + non_root, dtype=torch.long)
    inv_perm = torch.empty_like(perm)
    inv_perm[perm] = torch.arange(J, dtype=torch.long)

    new_parents = state.parents[perm]
    new_parents = torch.where(new_parents >= 0, inv_perm[new_parents.clamp(min=0)], new_parents)

    new_rest = state.rest_pos[perm]
    part = partition_kinematic_chains(new_parents, rest_pos=new_rest)

    return (
        ClipState(
            parents=new_parents,
            rest_pos=new_rest,
            bone_lengths=state.bone_lengths[perm],
            is_root=part.is_root,
            is_leaf=part.is_leaf,
            chain_ids=part.chain_ids,
            chain_u=part.chain_u,
            dist_geo=state.dist_geo[perm][:, perm],
            dist_euc=state.dist_euc[perm][:, perm],
            rel_type=state.rel_type[perm][:, perm],
            offsets_canon=state.offsets_canon[perm],
            R_canon_rest=state.R_canon_rest[perm],
            p_root=state.p_root[:, perm],
            R_canon_6d=state.R_canon_6d[:, perm],
            v_root=state.v_root[:, perm],
            contact=state.contact[:, perm],
            root_delta=state.root_delta.clone(),
            root_vel=state.root_vel.clone(),
            joint_role_ids=state.joint_role_ids[perm],
            d_topo=state.d_topo,
        ),
        perm,
    )


# ---------------------------------------------------------------------------
# Major-Chain-Weighted Auto-Poser Pin Sampling (avoids fingertip clustering)
# ---------------------------------------------------------------------------


def select_major_effector_pins(
    rest_pos: Tensor,
    dist_geo: Tensor,
    dist_euc: Tensor,
    chain_ids: Tensor,
    chain_u: Tensor,
    bone_lengths: Tensor,
    is_leaf: Tensor,
    num_pins: int,
    rng: random.Random,
    deterministic: bool = False,
) -> list[int]:
    """Select meaningful body effector pins weighted by chain length & geodesic distance.

    Down-weights clustered tiny terminal bones (e.g. Mixamo fingertips) using local leaf
    cluster density and chain arc length, and enforces spatial diversity across chains so
    3..6 pins cover hands, feet, head, root/pelvis, tail/wing tips instead of 4 fingers.
    """
    J = int(rest_pos.shape[0])
    if J <= 1:
        return [0]

    # Vectorized chain arc-length & effector scoring (zero per-joint .item() loops)
    c_max = int(chain_ids.max().clamp(min=0).item()) + 1
    chain_len = torch.zeros((c_max,), dtype=torch.float32)
    valid_c = chain_ids >= 0
    valid_non_root = valid_c.clone()
    valid_non_root[0] = False
    if valid_non_root.any():
        chain_len.scatter_add_(0, chain_ids[valid_non_root], bone_lengths[valid_non_root].float())

    c_len_per_j = torch.where(valid_c, chain_len[chain_ids.clamp(min=0)], torch.zeros(J, dtype=torch.float32))
    d_root = dist_geo[0].float()
    u_val = chain_u.float()
    close_neighbors = (dist_euc < 0.06).sum(dim=-1).float().clamp(min=1.0)
    cluster_penalty = close_neighbors.pow(-1.5)
    distal_bonus = 0.35 + 0.65 * u_val.pow(1.5)
    chain_weight = (c_len_per_j + 0.02).pow(1.5)
    scores = chain_weight * (0.25 + d_root) * distal_bonus * cluster_penalty
    scores[0] = 0.0

    # Greedy spatially-diverse selection across distinct body regions / chains
    selected: list[int] = []
    used_chains: set[int] = set()
    cids_list = chain_ids.tolist()
    k = min(num_pins, J - 1)
    cand_weights = scores.clone()

    for _ in range(k):
        if float(cand_weights.max().item()) <= 1e-12:
            remaining = [j for j in range(1, J) if j not in selected]
            if not remaining:
                break
            pick = remaining[0] if deterministic else rng.choice(remaining)
        elif deterministic:
            pick = int(cand_weights.argmax().item())
        else:
            probs = cand_weights / cand_weights.sum()
            pick = rng.choices(range(J), weights=probs.tolist(), k=1)[0]

        selected.append(pick)
        scid = int(cids_list[pick])
        cand_weights[pick] = 0.0
        cand_weights[dist_euc[pick] < 0.10] *= 0.02
        if scid not in used_chains:
            used_chains.add(scid)
            cand_weights[chain_ids == scid] *= 0.15

    return selected


def sample_conditioning_masks(
    T: int,
    state: ClipState,
    cfg: AugmentConfig,
    rng: random.Random,
    deterministic: bool = False,
) -> tuple[Tensor, Tensor, Tensor]:
    """Build (mask_pos, mask_rot, mask_keyframe) each of shape (T, J, 1) float32."""
    J = int(state.parents.shape[0])
    mask_pos = torch.zeros((T, J, 1), dtype=torch.float32)
    mask_rot = torch.zeros((T, J, 1), dtype=torch.float32)
    mask_kf = torch.zeros((T, J, 1), dtype=torch.float32)

    if not deterministic and rng.random() < cfg.prob_unconditional:
        return mask_pos, mask_rot, mask_kf

    if T == 1:
        k = (
            min(5, max(1, J - 1))
            if deterministic
            else rng.randint(
                min(cfg.min_sparse_targets, max(1, J - 1)),
                min(cfg.max_sparse_targets, max(1, J - 1)),
            )
        )
        chosen = select_major_effector_pins(
            rest_pos=state.rest_pos,
            dist_geo=state.dist_geo,
            dist_euc=state.dist_euc,
            chain_ids=state.chain_ids,
            chain_u=state.chain_u,
            bone_lengths=state.bone_lengths,
            is_leaf=state.is_leaf,
            num_pins=k,
            rng=rng,
            deterministic=deterministic,
        )
        for j in chosen:
            mask_pos[0, j, 0] = 1.0
            if deterministic or rng.random() < cfg.prob_rot_given_pos:
                mask_rot[0, j, 0] = 1.0
        # Pin root canonical orientation so global heading is well-posed
        if deterministic or rng.random() < 0.7:
            mask_rot[0, ROOT_JOINT_IDX, 0] = 1.0
    else:
        kf_frames = [0, T - 1]
        if not deterministic and T >= 8 and rng.random() < cfg.prob_mid_keyframe:
            if T >= 24 and rng.random() < 0.5:
                # Sample 1-3 interior keyframes (matching multi-keyframe / 2x-cycle loop inference)
                n_mid = rng.randint(1, min(3, max(1, (T - 4) // 6)))
                step_span = (T - 1) / float(n_mid + 1)
                for m_i in range(1, n_mid + 1):
                    jitter = rng.randint(-2, 2) if step_span >= 6.0 else 0
                    f_mid = max(2, min(T - 3, int(round(m_i * step_span)) + jitter))
                    if f_mid not in kf_frames:
                        kf_frames.append(f_mid)
            else:
                kf_frames.append(rng.randint(2, T - 3))
        for f in kf_frames:
            mask_kf[f, :, 0] = 1.0
            # Joint 0 position slot is Delta_p_world (velocity), not a static pose coordinate;
            # leave mask_pos[f, 0] = 0 so root motion flows smoothly through keyframes.
            mask_pos[f, 1:, 0] = 1.0
            mask_rot[f, :, 0] = 1.0

    return mask_pos, mask_rot, mask_kf


# ---------------------------------------------------------------------------
# Sample Builder & Paired Twin Builder
# ---------------------------------------------------------------------------


def _slice_clip_to_state(
    clip: LoadedClip,
    target_T: int,
    cfg: AugmentConfig,
    rng: random.Random,
    deterministic: bool = False,
    frame_index: int | None = None,
) -> tuple[ClipState, Tensor]:
    """Slice a T-frame window from LoadedClip into a working ClipState + frame indices."""
    T_src = clip.num_frames
    if target_T == 1:
        if frame_index is not None:
            t0 = max(0, min(int(frame_index), T_src - 1))
        else:
            t0 = 0 if deterministic else rng.randint(0, T_src - 1)
        idx = torch.tensor([t0], dtype=torch.long)
    elif T_src >= target_T:
        t0 = 0 if deterministic else rng.randint(0, T_src - target_T)
        idx = torch.arange(t0, t0 + target_T, dtype=torch.long)
    else:
        idx = torch.cat(
            [
                torch.arange(T_src, dtype=torch.long),
                torch.full((target_T - T_src,), T_src - 1, dtype=torch.long),
            ]
        )

    p_root = clip.p_root[idx].clone()
    R_canon_6d = clip.R_canon_6d[idx].clone()
    v_root = clip.v_root[idx].clone()
    contact = clip.contact[idx].clone()
    root_pos = clip.root_pos[idx].clone()
    root_vel = clip.root_vel[idx].clone()

    root_delta = torch.zeros_like(root_pos)
    if target_T > 1:
        root_delta[1:] = root_pos[1:] - root_pos[:-1]
        root_vel[1:] = root_delta[1:] * cfg.fps
        root_vel[0] = root_vel[1]
    else:
        v_root.zero_()
        root_vel.zero_()

    return (
        ClipState(
            parents=clip.parents.clone(),
            rest_pos=clip.rest_pos.clone(),
            bone_lengths=clip.bone_lengths.clone(),
            is_root=clip.is_root.clone(),
            is_leaf=clip.is_leaf.clone(),
            chain_ids=clip.chain_ids.clone(),
            chain_u=clip.chain_u.clone(),
            dist_geo=clip.dist_geo.clone(),
            dist_euc=clip.dist_euc.clone(),
            rel_type=clip.rel_type.clone(),
            offsets_canon=clip.offsets_canon.clone(),
            R_canon_rest=clip.R_canon_rest.clone(),
            p_root=p_root,
            R_canon_6d=R_canon_6d,
            v_root=v_root,
            contact=contact,
            root_delta=root_delta,
            root_vel=root_vel,
            joint_role_ids=clip.joint_role_ids.clone(),
            d_topo=clip.d_topo,
        ),
        idx,
    )


def _pack_state_to_sample(
    state: ClipState,
    clip: LoadedClip,
    cfg: AugmentConfig,
    rng: random.Random,
    deterministic: bool = False,
    apply_tag_dropout: bool = False,
    fixed_masks: tuple[Tensor, Tensor, Tensor] | None = None,
) -> dict[str, Tensor]:
    """Assemble x (T, J, 13), c (T, J, 19), tags, target_root_vel, and topology tensors."""
    T, J, _ = state.p_root.shape

    pos_slot = state.p_root.clone()
    pos_slot[:, ROOT_JOINT_IDX, :] = state.root_delta  # Joint 0 = Delta_p_world (0 when T==1)
    vel_slot = state.v_root.clone()
    vel_slot[:, ROOT_JOINT_IDX, :] = state.root_vel

    x = torch.cat([pos_slot, state.R_canon_6d, vel_slot, state.contact], dim=-1)  # (T, J, 13)

    if fixed_masks is not None:
        mask_pos, mask_rot, mask_kf = fixed_masks
    else:
        mask_pos, mask_rot, mask_kf = sample_conditioning_masks(
            T=T, state=state, cfg=cfg, rng=rng, deterministic=deterministic
        )

    target_pos = pos_slot * mask_pos
    target_rot_6d = state.R_canon_6d * mask_rot

    static_feat = torch.cat(
        [
            state.rest_pos,
            state.bone_lengths.unsqueeze(-1),
            state.is_root.unsqueeze(-1),
            state.is_leaf.unsqueeze(-1),
            state.chain_u.unsqueeze(-1),
        ],
        dim=-1,
    )  # (J, 7)
    static_exp = static_feat.unsqueeze(0).expand(T, J, 7)
    c = torch.cat([static_exp, mask_pos, mask_rot, mask_kf, target_pos, target_rot_6d], dim=-1)  # (T, J, 19)

    # Lightweight tags + independent training dropout (per AGENTS.md)
    morph_id = clip.rig_morphology_id
    build_id = clip.rig_build_id
    anim_tags = clip.anim_tags.clone()
    role_ids = state.joint_role_ids.clone()

    # Optional target_root_vel (B, T, 3) + mask_root_vel (B, T, 1), strictly zeroed when T == 1
    if T > 1:
        target_root_vel = state.root_vel.clone()
        mask_root_vel = torch.ones((T, 1), dtype=torch.float32)
    else:
        target_root_vel = torch.zeros((T, 3), dtype=torch.float32)
        mask_root_vel = torch.zeros((T, 1), dtype=torch.float32)

    if apply_tag_dropout and not deterministic:
        if rng.random() < cfg.prob_drop_morph_tag:
            morph_id = 0
        if rng.random() < cfg.prob_drop_build_tag:
            build_id = 0
        if rng.random() < cfg.prob_drop_anim_tags:
            anim_tags.zero_()
        if T > 1 and rng.random() < cfg.prob_drop_root_vel:
            target_root_vel.zero_()
            mask_root_vel.zero_()
        if rng.random() < cfg.prob_drop_roles_rig:
            role_ids.zero_()
        else:
            for j in range(J):
                if rng.random() < cfg.prob_drop_roles_joint:
                    role_ids[j] = 0

    return {
        "x": x,
        "c": c,
        "p_root_gt": state.p_root,
        "parents": state.parents,
        "offsets_canon": state.offsets_canon,
        "dist_geo": state.dist_geo,
        "dist_euc": state.dist_euc,
        "rel_type": state.rel_type,
        "chain_ids": state.chain_ids,
        "d_topo": torch.tensor(state.d_topo, dtype=torch.float32),
        "rig_morphology_id": torch.tensor(morph_id, dtype=torch.long),
        "rig_build_id": torch.tensor(build_id, dtype=torch.long),
        "anim_tags": anim_tags,
        "joint_role_ids": role_ids,
        "target_root_vel": target_root_vel,
        "mask_root_vel": mask_root_vel,
    }


def build_clip_sample(
    clip: LoadedClip,
    target_T: int,
    cfg: AugmentConfig,
    rng: random.Random,
    deterministic: bool = False,
    apply_tag_dropout: bool = False,
    frame_index: int | None = None,
) -> dict[str, Tensor]:
    """Slice a T-frame window, apply online kinematic & topology-breaking augmentations, and pack."""
    state, _ = _slice_clip_to_state(
        clip, target_T, cfg, rng, deterministic=deterministic, frame_index=frame_index
    )

    if cfg.enable_kinematic_aug and not deterministic:
        # 1. Yaw rotation
        if rng.random() < cfg.prob_yaw:
            yaw = rng.uniform(-math.pi, math.pi)
            (
                state.p_root,
                state.R_canon_6d,
                state.v_root,
                state.root_delta,
                state.root_vel,
            ) = apply_yaw_augmentation(
                state.p_root, state.R_canon_6d, state.v_root, state.root_delta, state.root_vel, yaw
            )

        # 2. Bone-length scaling
        if rng.random() < cfg.prob_bone_scale:
            (
                state.rest_pos,
                state.offsets_canon,
                state.bone_lengths,
                state.dist_geo,
                state.dist_euc,
                state.chain_u,
                state.p_root,
                state.v_root,
                state.root_delta,
                state.root_vel,
            ) = apply_bone_length_augmentation(
                rest_pos=state.rest_pos,
                offsets_canon=state.offsets_canon,
                parents=state.parents,
                R_canon_6d=state.R_canon_6d,
                root_delta=state.root_delta,
                root_vel=state.root_vel,
                scale_range=cfg.bone_scale_range,
                rng=rng,
                fps=cfg.fps,
            )
            state.R_canon_rest, _, _, _ = build_canonical_bone_frames(state.rest_pos, state.parents)
            if target_T == 1:
                state.v_root.zero_()
                state.root_delta.zero_()
                state.root_vel.zero_()

        # 3. Random leaf pruning
        if rng.random() < cfg.prob_leaf_prune:
            state, _ = apply_random_leaf_pruning(state, rng, fps=cfg.fps)

        # 4. Collinear bone subdivision
        if rng.random() < cfg.prob_collinear_subdiv:
            state, _ = apply_collinear_subdivision(
                state,
                rng,
                num_bones_range=cfg.subdiv_num_bones,
                segments_range=cfg.subdiv_segments,
                max_joints=cfg.max_joints,
                fps=cfg.fps,
            )

        # 5. Fake rest-pose perturbation (using a pose from the same augmented clip)
        if rng.random() < cfg.prob_fake_rest_pose and state.p_root.shape[0] > 1:
            state = apply_fake_rest_pose(state, state.p_root, state.R_canon_6d, rng)

        # 6. Random joint index permutation (Joint 0 fixed as root)
        if rng.random() < cfg.prob_joint_permute:
            state, _ = apply_joint_permutation(state, rng)

        if target_T == 1:
            state.v_root.zero_()
            state.root_delta.zero_()
            state.root_vel.zero_()

    return _pack_state_to_sample(
        state=state,
        clip=clip,
        cfg=cfg,
        rng=rng,
        deterministic=deterministic,
        apply_tag_dropout=apply_tag_dropout,
    )


def build_paired_twin_sample(
    clip: LoadedClip,
    target_T: int,
    cfg: AugmentConfig,
    rng: random.Random,
    apply_tag_dropout: bool = True,
) -> tuple[dict[str, Tensor], dict[str, Tensor], Tensor]:
    """Build paired (S, S') samples sharing the EXACT same world motion & pin targets.

    S' is a topology-mutated twin of S produced by:
      1. Collinear bone subdivision (preserving exact world motion on all shared joints), AND
      2. Fake rest-pose perturbation (swapping rest pose to another frame from the clip).
    Returns:
      (sample_S, sample_S_twin, shared_orig_to_twin) where joint j in S corresponds to
      joint `shared_orig_to_twin[j]` in S' (and both have identical world trajectories!).
    """
    state_s, _ = _slice_clip_to_state(clip, target_T, cfg, rng, deterministic=False)

    # Apply shared yaw so both twins see the same world orientation
    if cfg.enable_kinematic_aug and rng.random() < cfg.prob_yaw:
        yaw = rng.uniform(-math.pi, math.pi)
        (
            state_s.p_root,
            state_s.R_canon_6d,
            state_s.v_root,
            state_s.root_delta,
            state_s.root_vel,
        ) = apply_yaw_augmentation(
            state_s.p_root, state_s.R_canon_6d, state_s.v_root, state_s.root_delta, state_s.root_vel, yaw
        )

    # Create mutated twin S' via collinear subdivision + fake rest-pose swap (strictly capped at max_joints)
    state_twin, orig_to_twin = apply_collinear_subdivision(
        state_s,
        rng,
        num_bones_range=(1, 3),
        segments_range=(2, 3),
        max_joints=cfg.max_joints,
        fps=cfg.fps,
    )
    if int(state_twin.parents.shape[0]) > cfg.max_joints:
        # Defensive cap: never exceed max_joints so twin batches never spike VRAM above bucket limit
        state_twin = state_s
        orig_to_twin = torch.arange(int(state_s.parents.shape[0]), dtype=torch.long)
    if state_twin.p_root.shape[0] > 1:
        state_twin = apply_fake_rest_pose(state_twin, state_twin.p_root, state_twin.R_canon_6d, rng)

    # Sample masks on S and map onto corresponding shared joints of S'
    masks_s = sample_conditioning_masks(T=target_T, state=state_s, cfg=cfg, rng=rng, deterministic=False)
    J_twin = int(state_twin.parents.shape[0])
    mp_t = torch.zeros((target_T, J_twin, 1), dtype=torch.float32)
    mr_t = torch.zeros((target_T, J_twin, 1), dtype=torch.float32)
    mk_t = torch.zeros((target_T, J_twin, 1), dtype=torch.float32)
    mp_t[:, orig_to_twin] = masks_s[0]
    mr_t[:, orig_to_twin] = masks_s[1]
    mk_t[:, orig_to_twin] = masks_s[2]

    # Use identical tag dropout seed so S and S' receive matched semantic conditioning
    tag_seed = rng.randint(0, 2**30)
    sample_s = _pack_state_to_sample(
        state_s, clip, cfg, random.Random(tag_seed), deterministic=False,
        apply_tag_dropout=apply_tag_dropout, fixed_masks=masks_s,
    )
    sample_twin = _pack_state_to_sample(
        state_twin, clip, cfg, random.Random(tag_seed), deterministic=False,
        apply_tag_dropout=apply_tag_dropout, fixed_masks=(mp_t, mr_t, mk_t),
    )
    return sample_s, sample_twin, orig_to_twin


def _joint_bucket_size(num_joints: int) -> int:
    """Pad joint dimension up to the nearest joint-count bucket boundary (32, 64, 96, ...).

    Every boundary is a multiple of 16, eliminating PyTorch SDPA backward `(J % 16)`
    recompiles under `torch.compile(..., dynamic=True)` and maximizing Tensor Core alignment.
    """
    if num_joints <= 32:
        return 32
    if num_joints <= 64:
        return 64
    if num_joints <= 96:
        return 96
    return ((num_joints + 15) // 16) * 16


def collate_rig_batch(
    samples: Sequence[dict[str, Tensor]],
    pad_to_bucket: bool = False,
) -> dict[str, Tensor]:
    """Collate heterogeneous-joint samples into a single padded batch dictionary."""
    B = len(samples)
    T = int(samples[0]["x"].shape[0])
    J_raw = max(int(s["x"].shape[1]) for s in samples)
    J_max = _joint_bucket_size(J_raw) if pad_to_bucket else J_raw

    x = torch.zeros((B, T, J_max, STATE_DIM), dtype=torch.float32)
    c = torch.zeros((B, T, J_max, COND_DIM), dtype=torch.float32)
    p_root_gt = torch.zeros((B, T, J_max, 3), dtype=torch.float32)
    joint_mask = torch.zeros((B, J_max), dtype=torch.bool)
    parents = torch.full((B, J_max), -2, dtype=torch.long)
    offsets_canon = torch.zeros((B, J_max, 3), dtype=torch.float32)
    dist_geo = torch.zeros((B, J_max, J_max), dtype=torch.float32)
    dist_euc = torch.zeros((B, J_max, J_max), dtype=torch.float32)
    rel_type = torch.full((B, J_max, J_max), REL_OTHER, dtype=torch.long)
    chain_ids = torch.full((B, J_max), -1, dtype=torch.long)
    d_topo = torch.zeros((B,), dtype=torch.float32)

    rig_morphology_id = torch.zeros((B,), dtype=torch.long)
    rig_build_id = torch.zeros((B,), dtype=torch.long)
    anim_tags = torch.zeros((B, NUM_ANIM_TAGS), dtype=torch.float32)
    joint_role_ids = torch.zeros((B, J_max), dtype=torch.long)
    target_root_vel = torch.zeros((B, T, 3), dtype=torch.float32)
    mask_root_vel = torch.zeros((B, T, 1), dtype=torch.float32)

    for b, s in enumerate(samples):
        J = int(s["x"].shape[1])
        x[b, :, :J] = s["x"]
        c[b, :, :J] = s["c"]
        p_root_gt[b, :, :J] = s["p_root_gt"]
        joint_mask[b, :J] = True
        parents[b, :J] = s["parents"]
        offsets_canon[b, :J] = s["offsets_canon"]
        dist_geo[b, :J, :J] = s["dist_geo"]
        dist_euc[b, :J, :J] = s["dist_euc"]
        rel_type[b, :J, :J] = s["rel_type"]
        chain_ids[b, :J] = s["chain_ids"]
        d_topo[b] = s["d_topo"]

        rig_morphology_id[b] = s["rig_morphology_id"]
        rig_build_id[b] = s["rig_build_id"]
        anim_tags[b] = s["anim_tags"]
        joint_role_ids[b, :J] = s["joint_role_ids"].clamp(0, NUM_JOINT_ROLES - 1)
        target_root_vel[b] = s["target_root_vel"]
        mask_root_vel[b] = s["mask_root_vel"]

    return {
        "x": x,
        "c": c,
        "p_root_gt": p_root_gt,
        "joint_mask": joint_mask,
        "parents": parents,
        "offsets_canon": offsets_canon,
        "dist_geo": dist_geo,
        "dist_euc": dist_euc,
        "rel_type": rel_type,
        "chain_ids": chain_ids,
        "d_topo": d_topo,
        "rig_morphology_id": rig_morphology_id,
        "rig_build_id": rig_build_id,
        "anim_tags": anim_tags,
        "joint_role_ids": joint_role_ids,
        "target_root_vel": target_root_vel,
        "mask_root_vel": mask_root_vel,
    }
