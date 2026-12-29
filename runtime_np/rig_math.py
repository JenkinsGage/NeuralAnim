"""Pure-NumPy rig normalization, FK, SO(3) math, DLS IK, and tag vocabularies.

Zero PyTorch dependency — mathematically identical to src/fk.py, src/rig_io.py,
src/tags.py, and src/infer.py's damped_least_squares_ik.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Strict Tag Vocabularies (mirror of src/tags.py)
# ---------------------------------------------------------------------------

MORPHOLOGY_NAMES: tuple[str, ...] = (
    "none",        # 0
    "biped",       # 1
    "quadruped",   # 2
    "avian",       # 3
    "multi_limb",  # 4
    "serpentine",  # 5
    "other",       # 6
)
NUM_MORPHOLOGIES = len(MORPHOLOGY_NAMES)
MORPHOLOGY_TO_ID = {name: i for i, name in enumerate(MORPHOLOGY_NAMES)}

BUILD_NAMES: tuple[str, ...] = (
    "none",    # 0
    "light",   # 1
    "medium",  # 2
    "heavy",   # 3
)
NUM_BUILDS = len(BUILD_NAMES)
BUILD_TO_ID = {name: i for i, name in enumerate(BUILD_NAMES)}

ACTION_TAG_NAMES: tuple[str, ...] = (
    "idle", "walk", "run", "sprint", "jump", "sneak",
    "attack", "hit", "fly", "swim", "turn", "crouch",
)
STYLE_TAG_NAMES: tuple[str, ...] = ("realistic", "stylized", "heavy", "injured")
ANIM_TAG_NAMES: tuple[str, ...] = ACTION_TAG_NAMES + STYLE_TAG_NAMES
NUM_ANIM_TAGS = len(ANIM_TAG_NAMES)
ANIM_TAG_TO_ID = {name: i for i, name in enumerate(ANIM_TAG_NAMES)}

JOINT_ROLE_NAMES: tuple[str, ...] = (
    "unknown", "root", "spine", "head", "arm", "hand",
    "leg", "foot", "tail", "wing", "ear", "prop",
)
NUM_JOINT_ROLES = len(JOINT_ROLE_NAMES)
JOINT_ROLE_TO_ID = {name: i for i, name in enumerate(JOINT_ROLE_NAMES)}

_JOINT_ROLE_PATTERNS: tuple[tuple[int, re.Pattern[str]], ...] = (
    (11, re.compile(r"(prop|weapon|sword|gun|rifle|shield|briefcase|staff|item|attach|bag|tool|bow|axe)", re.I)),
    (9, re.compile(r"(wing|feather|pinion)", re.I)),
    (8, re.compile(r"(tail|caudal)", re.I)),
    (10, re.compile(r"(ear|horn|antenna|antler)", re.I)),
    (5, re.compile(r"(hand|wrist|finger|thumb|index|middle|ring|pinky|little|palm|knuckle|metacarp|carpal|claw)", re.I)),
    (7, re.compile(r"(foot|feet|ankle|toe|heel|paw|hoof|ball|metatars|tarsal)", re.I)),
    (4, re.compile(r"(arm|shoulder|clavicle|collar|elbow|bicep|tricep|forearm|humerus|radius|ulna|scapula|deltoid)", re.I)),
    (6, re.compile(r"(leg|thigh|knee|shin|calf|femur|tibia|fibula|hock|upleg|lowleg|hip)", re.I)),
    (3, re.compile(r"(head|neck|jaw|skull|snout|muzzle|beak|face|eye|brow|mouth|chin|tongue|nose|cheek|lip)", re.I)),
    (2, re.compile(r"(spine|chest|torso|waist|rib|back|lumbar|thorax|abdomen|belly|sternum|body)", re.I)),
    (1, re.compile(r"(root|pelvis|hips|cog|center|com|origin|base)", re.I)),
)

_BUILD_HEAVY_RE = re.compile(
    r"(heavy|giant|ogre|brute|golem|bear|elephant|rhino|hippo|dino|t-?rex|boss|tank|dwarf|fat|hulking|gorilla|bison)", re.I
)
_BUILD_LIGHT_RE = re.compile(
    r"(light|slim|thin|agile|fairy|cat|fox|bird|bat|insect|ant|spider|mouse|rabbit|deer|sprite|ninja|small)", re.I
)

# Relation IDs matching src/rig_io.py
REL_SELF = 0
REL_PARENT = 1
REL_CHILD = 2
REL_ANCESTOR = 3
REL_DESCENDANT = 4
REL_SIBLING = 5
REL_OTHER = 6
ROOT_JOINT_IDX = 0


def infer_joint_role_ids(
    joint_names: Sequence[str] | None,
    parents: Sequence[int] | np.ndarray,
) -> np.ndarray:
    """Map joint names via regex to 12 canonical role IDs (0=unknown fallback)."""
    p_arr = np.asarray(parents, dtype=np.int64)
    J = len(p_arr)
    roles = np.zeros((J,), dtype=np.int64)
    if joint_names is None or len(joint_names) != J:
        roots = np.where(p_arr == -1)[0]
        if len(roots) > 0:
            roles[int(roots[0])] = 1
        return roles
    for j, name in enumerate(joint_names):
        if p_arr[j] == -1:
            roles[j] = 1
            continue
        clean = str(name)
        matched = 0
        for role_id, pat in _JOINT_ROLE_PATTERNS:
            if pat.search(clean):
                matched = role_id
                break
        roles[j] = matched
    return roles


def infer_rig_morphology_id(
    joint_names: Sequence[str] | None = None,
    parents: Sequence[int] | np.ndarray | None = None,
    rest_pos: np.ndarray | None = None,
) -> int:
    """Infer rig_morphology_id in {0..6} from joint names or normalized Y-up tree geometry."""
    if joint_names:
        joined = " ".join(str(n) for n in joint_names).lower()
        if "wing" in joined or "pinion" in joined:
            return 3
        if "mixamorig" in joined:
            return 1
    if parents is not None and rest_pos is not None:
        p_arr = np.asarray(parents, dtype=np.int64)
        J = len(p_arr)
        children: list[list[int]] = [[] for _ in range(J)]
        for j, p in enumerate(p_arr):
            if p >= 0:
                children[int(p)].append(j)
        branch_nodes = sum(1 for ch in children if len(ch) >= 2)
        if branch_nodes == 0 and J >= 4:
            return 5
        leaf_count = sum(1 for ch in children if len(ch) == 0)
        if leaf_count >= 12 and branch_nodes >= 4 and (
            not joint_names or "finger" not in " ".join(joint_names).lower()
        ):
            return 4
        pos = np.asarray(rest_pos, dtype=np.float64)
        span = pos.max(axis=0) - pos.min(axis=0)
        if span[1] > 1.25 * max(span[2], 1e-6):
            return 1
        if span[2] > 1.2 * max(span[1], 1e-6) and leaf_count >= 4:
            return 2
        return 6
    return 0


def infer_rig_build_id(
    morphology_id: int,
    text_hints: str = "",
    rest_pos: np.ndarray | None = None,
) -> int:
    """Infer rig_build_id in {0=none, 1=light, 2=medium, 3=heavy}."""
    if text_hints:
        if _BUILD_HEAVY_RE.search(text_hints):
            return 3
        if _BUILD_LIGHT_RE.search(text_hints):
            return 1
    if rest_pos is not None and len(rest_pos) >= 4:
        pos = np.asarray(rest_pos, dtype=np.float64)
        span = pos.max(axis=0) - pos.min(axis=0)
        height = max(float(span[1]), 1e-6)
        width_ratio = float(span[0]) / height
        if morphology_id == 1:
            if width_ratio > 1.35:
                return 3
            if width_ratio < 0.70:
                return 1
            return 2
    return 2 if morphology_id != 0 else 0


# ---------------------------------------------------------------------------
# SO(3) / 6D / Quaternion Conversions (matching src/fk.py & src/infer.py)
# ---------------------------------------------------------------------------


def rot6d_to_rotmat(rot6d: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Gram-Schmidt conversion from 6D (..., 6) -> SO(3) matrices (..., 3, 3)."""
    r6 = np.asarray(rot6d, dtype=np.float32)
    a1 = r6[..., 0:3]
    a2 = r6[..., 3:6]
    b1 = a1 / np.maximum(np.linalg.norm(a1, axis=-1, keepdims=True), eps)
    proj = np.sum(b1 * a2, axis=-1, keepdims=True) * b1
    u2 = a2 - proj
    b2 = u2 / np.maximum(np.linalg.norm(u2, axis=-1, keepdims=True), eps)
    b3 = np.cross(b1, b2)
    return np.stack([b1, b2, b3], axis=-1)


def rotmat_to_rot6d(R: np.ndarray) -> np.ndarray:
    """Extract first two columns of SO(3) matrices (..., 3, 3) -> (..., 6)."""
    Rm = np.asarray(R, dtype=np.float32)
    return np.concatenate([Rm[..., :, 0], Rm[..., :, 1]], axis=-1)


def quat_to_rotmat(q: np.ndarray, order: str = "wxyz", eps: float = 1e-8) -> np.ndarray:
    """Convert unit quaternions (..., 4) to SO(3) matrices (..., 3, 3)."""
    qa = np.asarray(q, dtype=np.float32)
    qa = qa / np.maximum(np.linalg.norm(qa, axis=-1, keepdims=True), eps)
    if order == "wxyz":
        w, x, y, z = qa[..., 0], qa[..., 1], qa[..., 2], qa[..., 3]
    elif order == "xyzw":
        x, y, z, w = qa[..., 0], qa[..., 1], qa[..., 2], qa[..., 3]
    else:
        raise ValueError(f"Unsupported quaternion order: {order}")

    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    row0 = np.stack([1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)], axis=-1)
    row1 = np.stack([2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)], axis=-1)
    row2 = np.stack([2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)], axis=-1)
    return np.stack([row0, row1, row2], axis=-2)


def rotmat_to_quat(R: np.ndarray, order: str = "wxyz", eps: float = 1e-8) -> np.ndarray:
    """Shepperd's method converting SO(3) matrices (..., 3, 3) -> unit quaternions (..., 4) with w >= 0."""
    Rm = np.asarray(R, dtype=np.float64)
    m00, m01, m02 = Rm[..., 0, 0], Rm[..., 0, 1], Rm[..., 0, 2]
    m10, m11, m12 = Rm[..., 1, 0], Rm[..., 1, 1], Rm[..., 1, 2]
    m20, m21, m22 = Rm[..., 2, 0], Rm[..., 2, 1], Rm[..., 2, 2]

    tr = m00 + m11 + m22
    c0 = np.stack([1.0 + tr, m21 - m12, m02 - m20, m10 - m01], axis=-1)
    c1 = np.stack([m21 - m12, 1.0 + m00 - m11 - m22, m01 + m10, m02 + m20], axis=-1)
    c2 = np.stack([m02 - m20, m01 + m10, 1.0 - m00 + m11 - m22, m12 + m21], axis=-1)
    c3 = np.stack([m10 - m01, m02 + m20, m12 + m21, 1.0 - m00 - m11 + m22], axis=-1)

    cands = np.stack([c0, c1, c2, c3], axis=-2)  # (..., 4, 4)
    norms = np.linalg.norm(cands, axis=-1)  # (..., 4)
    best = np.argmax(norms, axis=-1)
    q = np.take_along_axis(cands, best[..., None, None], axis=-2)[..., 0, :]
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), eps)
    # Canonicalize w >= 0
    neg = q[..., 0:1] < 0.0
    q = np.where(neg, -q, q)
    q = q.astype(np.float32)
    if order == "wxyz":
        return q
    if order == "xyzw":
        return np.concatenate([q[..., 1:4], q[..., 0:1]], axis=-1)
    raise ValueError(f"Unsupported quaternion order: {order}")


def so3_exp(omega: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Rodrigues exponential map (..., 3) -> SO(3) (..., 3, 3)."""
    w = np.asarray(omega, dtype=np.float32)
    theta = np.linalg.norm(w, axis=-1, keepdims=True)
    half_sq = theta * theta
    sin_term = np.where(theta > 1e-4, np.sin(theta) / np.maximum(theta, eps), 1.0 - half_sq / 6.0)
    cos_term = np.where(theta > 1e-4, (1.0 - np.cos(theta)) / np.maximum(half_sq, eps), 0.5 - half_sq / 24.0)

    wx, wy, wz = w[..., 0], w[..., 1], w[..., 2]
    zero = np.zeros_like(wx)
    K = np.stack(
        [
            np.stack([zero, -wz, wy], axis=-1),
            np.stack([wz, zero, -wx], axis=-1),
            np.stack([-wy, wx, zero], axis=-1),
        ],
        axis=-2,
    )
    eye = np.broadcast_to(np.eye(3, dtype=np.float32), K.shape)
    return eye + sin_term[..., None] * K + cos_term[..., None] * (K @ K)


def so3_log(R: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Logarithm map SO(3) (..., 3, 3) -> minimal axis-angle (..., 3)."""
    q = rotmat_to_quat(R, order="wxyz", eps=eps)
    w = q[..., 0:1]
    xyz = q[..., 1:4]
    sin_half = np.linalg.norm(xyz, axis=-1, keepdims=True)
    theta = 2.0 * np.arctan2(sin_half, w)
    scale = np.where(sin_half > 1e-5, theta / np.maximum(sin_half, eps), 2.0 / np.maximum(w, eps))
    return (xyz * scale).astype(np.float32)


# ---------------------------------------------------------------------------
# Topology & Forward Kinematics (pure NumPy)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FKLevelsNP:
    """Depth-grouped kinematic traversal schedule for fast vectorized NumPy FK."""

    num_joints: int
    root_idx: int
    parents: np.ndarray  # (J,) int64
    levels: tuple[tuple[np.ndarray, np.ndarray], ...]  # ((child_idx, parent_idx), ...)


@dataclass(frozen=True)
class ChainPartitionNP:
    chains: tuple[tuple[int, ...], ...]
    chain_ids: np.ndarray  # (J,) int64
    chain_u: np.ndarray  # (J,) float32
    is_root: np.ndarray  # (J,) float32
    is_leaf: np.ndarray  # (J,) float32

    @property
    def num_chains(self) -> int:
        return len(self.chains)


@dataclass(frozen=True)
class RigTopologyNP:
    """Pure-NumPy canonicalized static rig representation (mirror of src/rig_io.RigTopology)."""

    parents: np.ndarray  # (J,) int64
    root_idx: int
    rest_pos: np.ndarray  # (J, 3) float32 normalized
    d_topo: float
    R_align: np.ndarray  # (3, 3) float32
    t_align: np.ndarray  # (3,) float32
    R_canon_rest: np.ndarray  # (J, 3, 3) float32
    R_dcc_rest: np.ndarray  # (J, 3, 3) float32
    Q_dcc: np.ndarray  # (J, 3, 3) float32
    offsets_canon: np.ndarray  # (J, 3) float32
    offsets_dcc: np.ndarray  # (J, 3) float32
    bone_lengths: np.ndarray  # (J,) float32
    dist_geo: np.ndarray  # (J, J) float32
    dist_euc: np.ndarray  # (J, J) float32
    rel_type: np.ndarray  # (J, J) int64
    is_root: np.ndarray  # (J,) float32
    is_leaf: np.ndarray  # (J,) float32
    chains: tuple[tuple[int, ...], ...]
    chain_ids: np.ndarray  # (J,) int64
    chain_u: np.ndarray  # (J,) float32
    fk_levels: FKLevelsNP
    joint_names: tuple[str, ...] | None = None

    @property
    def num_joints(self) -> int:
        return int(self.parents.shape[0])

    @property
    def num_chains(self) -> int:
        return len(self.chains)


def compute_fk_levels(parents: Sequence[int] | np.ndarray) -> FKLevelsNP:
    p_arr = np.asarray(parents, dtype=np.int64)
    if p_arr.ndim != 1:
        raise ValueError(f"Expected 1D parents array, got {p_arr.shape}")
    J = int(p_arr.shape[0])
    roots = np.where(p_arr == -1)[0]
    if len(roots) != 1:
        raise ValueError(f"Expected exactly 1 root (-1), found {roots.tolist()}")
    root_idx = int(roots[0])

    children: list[list[int]] = [[] for _ in range(J)]
    for j, p in enumerate(p_arr.tolist()):
        if p >= 0:
            if p >= J or p == j:
                raise ValueError(f"Invalid parent {p} for joint {j}")
            children[p].append(j)

    levels: list[tuple[np.ndarray, np.ndarray]] = []
    visited = {root_idx}
    frontier = [root_idx]
    while frontier:
        next_ch: list[int] = []
        next_pa: list[int] = []
        for u in frontier:
            for c in children[u]:
                if c in visited:
                    raise ValueError(f"Cycle detected at joint {c}")
                visited.add(c)
                next_ch.append(c)
                next_pa.append(u)
        if next_ch:
            levels.append((np.array(next_ch, dtype=np.int64), np.array(next_pa, dtype=np.int64)))
        frontier = next_ch

    if len(visited) != J:
        raise ValueError(f"Disconnected skeleton tree: visited {len(visited)} of {J} joints")
    return FKLevelsNP(num_joints=J, root_idx=root_idx, parents=p_arr, levels=tuple(levels))


def accumulate_rotations(
    local_rotmats: np.ndarray,
    parents_or_levels: Sequence[int] | np.ndarray | FKLevelsNP,
) -> np.ndarray:
    """Accumulate parent-local SO(3) matrices (..., J, 3, 3) to root-space orientations."""
    L = np.asarray(local_rotmats, dtype=np.float32)
    fk = parents_or_levels if isinstance(parents_or_levels, FKLevelsNP) else compute_fk_levels(parents_or_levels)
    R = np.empty_like(L)
    R[..., fk.root_idx, :, :] = L[..., fk.root_idx, :, :]
    for ch_idx, pa_idx in fk.levels:
        R[..., ch_idx, :, :] = R[..., pa_idx, :, :] @ L[..., ch_idx, :, :]
    return R


def forward_kinematics_rotmat(
    local_rotmats: np.ndarray,
    offsets: np.ndarray,
    parents_or_levels: Sequence[int] | np.ndarray | FKLevelsNP,
    root_pos: np.ndarray | None = None,
    return_rotmats: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Batched pure-NumPy FK from parent-local (..., J, 3, 3) + offsets (..., J, 3) -> positions."""
    L = np.asarray(local_rotmats, dtype=np.float32)
    off = np.asarray(offsets, dtype=np.float32)
    fk = parents_or_levels if isinstance(parents_or_levels, FKLevelsNP) else compute_fk_levels(parents_or_levels)

    lead = L.shape[:-3]
    J = fk.num_joints
    R = np.empty(lead + (J, 3, 3), dtype=np.float32)
    P = np.empty(lead + (J, 3), dtype=np.float32)

    R[..., fk.root_idx, :, :] = L[..., fk.root_idx, :, :]
    if root_pos is None:
        P[..., fk.root_idx, :] = 0.0
    else:
        P[..., fk.root_idx, :] = np.asarray(root_pos, dtype=np.float32)

    for ch_idx, pa_idx in fk.levels:
        R_pa = R[..., pa_idx, :, :]
        R[..., ch_idx, :, :] = R_pa @ L[..., ch_idx, :, :]
        off_ch = off[..., ch_idx, :]
        P[..., ch_idx, :] = P[..., pa_idx, :] + np.einsum("...ij,...j->...i", R_pa, off_ch)

    if return_rotmats:
        return P, R
    return P


def compute_geodesic_distances(
    rest_pos: np.ndarray,
    parents: Sequence[int] | np.ndarray,
) -> tuple[np.ndarray, float]:
    pos_np = np.asarray(rest_pos, dtype=np.float64)
    fk = compute_fk_levels(parents)
    J = fk.num_joints
    p_list = fk.parents.tolist()

    children: list[list[int]] = [[] for _ in range(J)]
    for j, p in enumerate(p_list):
        if p >= 0:
            children[p].append(j)

    p_clamped = np.maximum(fk.parents, 0)
    edge_lens = np.linalg.norm(pos_np - pos_np[p_clamped], axis=-1)
    edge_lens[fk.root_idx] = 0.0

    dist_np = np.zeros((J, J), dtype=np.float64)
    order = [fk.root_idx]
    head = 0
    while head < len(order):
        u = order[head]
        head += 1
        order.extend(children[u])

    visited = np.empty(J, dtype=np.int64)
    visited[0] = fk.root_idx
    n_vis = 1
    for idx in range(1, J):
        u = order[idx]
        p = p_list[u]
        w = edge_lens[u]
        vis = visited[:n_vis]
        d_row = dist_np[p, vis] + w
        dist_np[u, vis] = d_row
        dist_np[vis, u] = d_row
        visited[n_vis] = u
        n_vis += 1

    d_topo = float(dist_np.max()) if J > 1 else 0.0
    return dist_np.astype(np.float32), d_topo


def compute_alignment_transform(
    up_axis: Sequence[float] = (0.0, 1.0, 0.0),
    forward_vec: Sequence[float] = (0.0, 0.0, 1.0),
    eps: float = 1e-8,
) -> np.ndarray:
    """Build R_align in SO(3) mapping source up_axis -> +Y and forward_vec -> +Z."""
    up = np.asarray(up_axis, dtype=np.float64)
    fwd = np.asarray(forward_vec, dtype=np.float64)
    up_norm = float(np.linalg.norm(up))
    if up_norm <= eps:
        raise ValueError("up_axis must be non-zero")
    y_src = up / up_norm

    fwd_proj = fwd - float(np.dot(fwd, y_src)) * y_src
    fwd_norm = float(np.linalg.norm(fwd_proj))
    if fwd_norm <= eps:
        cand = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        if abs(float(np.dot(cand, y_src))) > 0.9:
            cand = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        fwd_proj = cand - float(np.dot(cand, y_src)) * y_src
        fwd_norm = float(np.linalg.norm(fwd_proj))
    z_src = fwd_proj / fwd_norm
    x_src = np.cross(y_src, z_src)
    x_src /= max(float(np.linalg.norm(x_src)), eps)
    return np.stack([x_src, y_src, z_src], axis=0).astype(np.float32)


def normalize_rig_rest(
    rest_pos_world: np.ndarray,
    parents: Sequence[int] | np.ndarray,
    rest_rot_world: np.ndarray | None = None,
    up_axis: Sequence[float] = (0.0, 1.0, 0.0),
    forward_vec: Sequence[float] = (0.0, 0.0, 1.0),
    eps: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray]:
    pos_w = np.asarray(rest_pos_world, dtype=np.float32)
    fk = compute_fk_levels(parents)
    J = fk.num_joints
    _, d_topo = compute_geodesic_distances(pos_w, fk.parents)
    scale = d_topo if d_topo > eps else 1.0

    R_align = compute_alignment_transform(up_axis=up_axis, forward_vec=forward_vec)
    t_align = pos_w[fk.root_idx].copy()

    rest_pos_norm = ((pos_w - t_align[None, :]) @ R_align.T) / float(scale)
    if rest_rot_world is None:
        eye = np.broadcast_to(np.eye(3, dtype=np.float32), (J, 3, 3))
        rest_rot_norm = R_align[None, :, :] @ eye
    else:
        rw = np.asarray(rest_rot_world, dtype=np.float32)
        if rw.shape != (J, 3, 3):
            raise ValueError(f"Expected rest_rot_world ({J}, 3, 3), got {rw.shape}")
        rest_rot_norm = R_align[None, :, :] @ rw
    return rest_pos_norm.astype(np.float32), rest_rot_norm.astype(np.float32), d_topo, R_align, t_align


def denormalize_positions(
    pos_norm: np.ndarray,
    d_topo: float,
    R_align: np.ndarray,
    t_align: np.ndarray | None = None,
    eps: float = 1e-8,
) -> np.ndarray:
    scale = d_topo if d_topo > eps else 1.0
    out = (np.asarray(pos_norm, dtype=np.float32) * float(scale)) @ np.asarray(R_align, dtype=np.float32)
    if t_align is not None:
        out = out + np.asarray(t_align, dtype=np.float32)
    return out.astype(np.float32)


def build_canonical_bone_frames(
    rest_pos: np.ndarray,
    parents: Sequence[int] | np.ndarray,
    rest_rot_dcc: np.ndarray | None = None,
    eps: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pos_np = np.asarray(rest_pos, dtype=np.float64)
    fk = compute_fk_levels(parents)
    J = fk.num_joints
    p_list = fk.parents.tolist()

    children: list[list[int]] = [[] for _ in range(J)]
    for j, p in enumerate(p_list):
        if p >= 0:
            children[p].append(j)

    bfs_order = [fk.root_idx]
    head = 0
    while head < len(bfs_order):
        u = bfs_order[head]
        head += 1
        bfs_order.extend(children[u])

    y_axes = np.zeros((J, 3), dtype=np.float64)
    y_valid = [False] * J
    world_y = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    for j in bfs_order:
        ch = children[j]
        p = p_list[j]
        vec: np.ndarray | None = None
        norm_val = 0.0
        if len(ch) == 1:
            cand = pos_np[ch[0]] - pos_np[j]
            n = float(np.linalg.norm(cand))
            if n > eps:
                vec, norm_val = cand, n
        elif len(ch) > 1:
            cand = pos_np[ch].mean(axis=0) - pos_np[j]
            n = float(np.linalg.norm(cand))
            if n > eps:
                vec, norm_val = cand, n
        if vec is None and p >= 0:
            cand = pos_np[j] - pos_np[p]
            n = float(np.linalg.norm(cand))
            if n > eps:
                vec, norm_val = cand, n
        if vec is None:
            y_axes[j] = y_axes[p] if (p >= 0 and y_valid[p]) else world_y
        else:
            y_axes[j] = vec / norm_val
        y_valid[j] = True

    use_z = (np.abs(y_axes[:, 2]) < 0.99)[:, None]
    ref = np.where(use_z, np.array([[0.0, 0.0, 1.0]]), np.array([[0.0, 1.0, 0.0]]))
    x_axes = np.cross(y_axes, ref)
    x_axes /= np.maximum(np.linalg.norm(x_axes, axis=-1, keepdims=True), eps)
    z_axes = np.cross(x_axes, y_axes)
    z_axes /= np.maximum(np.linalg.norm(z_axes, axis=-1, keepdims=True), eps)
    R_canon_rest = np.stack([x_axes, y_axes, z_axes], axis=-1).astype(np.float32)

    if rest_rot_dcc is None:
        R_dcc_rest = np.broadcast_to(np.eye(3, dtype=np.float32), (J, 3, 3)).copy()
    else:
        R_dcc_rest = np.asarray(rest_rot_dcc, dtype=np.float32)

    Q_dcc = np.swapaxes(R_canon_rest, -1, -2) @ R_dcc_rest

    p_clamped = np.maximum(fk.parents, 0)
    pos_f = pos_np.astype(np.float32)
    delta_rest = pos_f - pos_f[p_clamped]
    delta_rest[fk.root_idx] = 0.0

    R_canon_parent = R_canon_rest[p_clamped]
    R_dcc_parent = R_dcc_rest[p_clamped]
    offsets_canon = np.einsum("jki,jk->ji", R_canon_parent, delta_rest)  # R^T @ delta
    offsets_dcc = np.einsum("jki,jk->ji", R_dcc_parent, delta_rest)
    offsets_canon[fk.root_idx] = 0.0
    offsets_dcc[fk.root_idx] = 0.0
    return R_canon_rest, Q_dcc.astype(np.float32), offsets_canon.astype(np.float32), offsets_dcc.astype(np.float32)


def dcc_root_rot_to_canonical_6d(R_dcc_root: np.ndarray, Q_dcc: np.ndarray) -> np.ndarray:
    R_canon = np.asarray(R_dcc_root, dtype=np.float32) @ np.swapaxes(np.asarray(Q_dcc, dtype=np.float32), -1, -2)
    return rotmat_to_rot6d(R_canon)


def canonical_6d_to_dcc_root_rot(R_canon_6d: np.ndarray, Q_dcc: np.ndarray) -> np.ndarray:
    R_canon = rot6d_to_rotmat(R_canon_6d)
    return R_canon @ np.asarray(Q_dcc, dtype=np.float32)


def canonical_6d_to_local_rot(
    R_canon_6d: np.ndarray,
    parents: Sequence[int] | np.ndarray,
    Q_dcc: np.ndarray | None = None,
    return_6d: bool = False,
) -> np.ndarray:
    R_root = rot6d_to_rotmat(R_canon_6d)
    if Q_dcc is not None:
        R_root = R_root @ np.asarray(Q_dcc, dtype=np.float32)

    p_arr = np.asarray(parents, dtype=np.int64)
    J = R_root.shape[-3]
    is_root = p_arr == -1
    p_clamped = np.maximum(p_arr, 0)
    R_parent = np.take(R_root, p_clamped, axis=-3)
    L_all = np.swapaxes(R_parent, -1, -2) @ R_root
    root_mask = is_root.reshape((1,) * (R_root.ndim - 3) + (J, 1, 1))
    L_local = np.where(root_mask, R_root, L_all).astype(np.float32)
    return rotmat_to_rot6d(L_local) if return_6d else L_local


def local_rot_to_canonical_6d(
    local_rot: np.ndarray,
    parents_or_levels: Sequence[int] | np.ndarray | FKLevelsNP,
    Q_dcc: np.ndarray | None = None,
) -> np.ndarray:
    arr = np.asarray(local_rot, dtype=np.float32)
    L_mat = rot6d_to_rotmat(arr) if (arr.shape[-1] == 6 and (arr.ndim < 2 or arr.shape[-2] != 3)) else arr
    R_root = accumulate_rotations(L_mat, parents_or_levels)
    if Q_dcc is not None:
        R_canon = R_root @ np.swapaxes(np.asarray(Q_dcc, dtype=np.float32), -1, -2)
    else:
        R_canon = R_root
    return rotmat_to_rot6d(R_canon)


def dcc_local_to_rest_delta(
    L_dcc: np.ndarray,
    rest_rot_dcc: np.ndarray,
    parents: Sequence[int] | np.ndarray,
) -> np.ndarray:
    """Convert absolute DCC parent-local rotations L_dcc -> zero-at-rest Blender pose deltas M_dcc."""
    p_arr = np.asarray(parents, dtype=np.int64)
    R_rest = np.asarray(rest_rot_dcc, dtype=np.float32)
    p_clamped = np.maximum(p_arr, 0)
    L_rest = np.swapaxes(R_rest[p_clamped], -1, -2) @ R_rest
    root_mask = (p_arr == -1).reshape(-1, 1, 1)
    L_rest = np.where(root_mask, R_rest, L_rest)
    return (np.swapaxes(L_rest, -1, -2) @ np.asarray(L_dcc, dtype=np.float32)).astype(np.float32)


def rest_delta_to_dcc_local(
    M_dcc: np.ndarray,
    rest_rot_dcc: np.ndarray,
    parents: Sequence[int] | np.ndarray,
) -> np.ndarray:
    p_arr = np.asarray(parents, dtype=np.int64)
    R_rest = np.asarray(rest_rot_dcc, dtype=np.float32)
    p_clamped = np.maximum(p_arr, 0)
    L_rest = np.swapaxes(R_rest[p_clamped], -1, -2) @ R_rest
    root_mask = (p_arr == -1).reshape(-1, 1, 1)
    L_rest = np.where(root_mask, R_rest, L_rest)
    return (L_rest @ np.asarray(M_dcc, dtype=np.float32)).astype(np.float32)


def partition_kinematic_chains(
    parents: Sequence[int] | np.ndarray,
    rest_pos: np.ndarray | None = None,
    eps: float = 1e-8,
) -> ChainPartitionNP:
    fk = compute_fk_levels(parents)
    J = fk.num_joints
    p_list = fk.parents.tolist()

    children: list[list[int]] = [[] for _ in range(J)]
    for j, p in enumerate(p_list):
        if p >= 0:
            children[p].append(j)
    for ch in children:
        ch.sort()

    chains_py: list[tuple[int, ...]] = []

    def _trace(start: int) -> None:
        ch_nodes = [start]
        curr = start
        while len(children[curr]) == 1:
            curr = children[curr][0]
            ch_nodes.append(curr)
        chains_py.append(tuple(ch_nodes))
        if len(children[curr]) >= 2:
            for c in children[curr]:
                _trace(c)

    if len(children[fk.root_idx]) == 1:
        _trace(fk.root_idx)
    else:
        chains_py.append((fk.root_idx,))
        for c in children[fk.root_idx]:
            _trace(c)

    chain_ids = np.full((J,), -1, dtype=np.int64)
    chain_u = np.zeros((J,), dtype=np.float32)
    pos_np = np.asarray(rest_pos, dtype=np.float64) if rest_pos is not None else None

    for cid, ch in enumerate(chains_py):
        k = len(ch)
        ch_arr = np.array(ch, dtype=np.int64)
        chain_ids[ch_arr] = cid
        if k == 1:
            chain_u[ch[0]] = 0.0
            continue
        if pos_np is not None:
            segs = np.linalg.norm(pos_np[ch_arr[1:]] - pos_np[ch_arr[:-1]], axis=-1)
            arc = np.empty(k, dtype=np.float64)
            arc[0] = 0.0
            np.cumsum(segs, out=arc[1:])
            total = float(arc[-1])
            if total > eps:
                chain_u[ch_arr] = (arc / total).astype(np.float32)
            else:
                chain_u[ch_arr] = np.linspace(0.0, 1.0, k, dtype=np.float32)
        else:
            chain_u[ch_arr] = np.linspace(0.0, 1.0, k, dtype=np.float32)

    is_root = np.zeros((J,), dtype=np.float32)
    is_root[fk.root_idx] = 1.0
    is_leaf = np.array([1.0 if len(children[j]) == 0 else 0.0 for j in range(J)], dtype=np.float32)
    return ChainPartitionNP(
        chains=tuple(chains_py),
        chain_ids=chain_ids,
        chain_u=chain_u,
        is_root=is_root,
        is_leaf=is_leaf,
    )


def compute_joint_relations(parents: Sequence[int] | np.ndarray) -> np.ndarray:
    fk = compute_fk_levels(parents)
    J = fk.num_joints
    p_list = fk.parents.tolist()
    rel = np.full((J, J), REL_OTHER, dtype=np.int64)
    children: list[list[int]] = [[] for _ in range(J)]
    for i in range(J):
        rel[i, i] = REL_SELF
        pi = p_list[i]
        if pi >= 0:
            children[pi].append(i)
        curr = pi
        step = 1
        while curr >= 0:
            if step == 1:
                rel[i, curr] = REL_PARENT
                rel[curr, i] = REL_CHILD
            else:
                rel[i, curr] = REL_ANCESTOR
                rel[curr, i] = REL_DESCENDANT
            curr = p_list[curr]
            step += 1
    for ch in children:
        if len(ch) > 1:
            for a_i in range(len(ch)):
                ia = ch[a_i]
                for b_i in range(a_i + 1, len(ch)):
                    ib = ch[b_i]
                    rel[ia, ib] = REL_SIBLING
                    rel[ib, ia] = REL_SIBLING
    return rel


def build_rig_topology(
    rest_pos_world: np.ndarray,
    parents: Sequence[int] | np.ndarray,
    rest_rot_world: np.ndarray | None = None,
    up_axis: Sequence[float] = (0.0, 1.0, 0.0),
    forward_vec: Sequence[float] = (0.0, 0.0, 1.0),
    joint_names: Sequence[str] | None = None,
) -> RigTopologyNP:
    fk = compute_fk_levels(parents)
    rest_pos_norm, rest_rot_norm, d_topo, R_align, t_align = normalize_rig_rest(
        rest_pos_world=rest_pos_world,
        parents=fk.parents,
        rest_rot_world=rest_rot_world,
        up_axis=up_axis,
        forward_vec=forward_vec,
    )
    R_canon_rest, Q_dcc, offsets_canon, offsets_dcc = build_canonical_bone_frames(
        rest_pos=rest_pos_norm,
        parents=fk.parents,
        rest_rot_dcc=rest_rot_norm,
    )
    dist_geo, _ = compute_geodesic_distances(rest_pos_norm, fk.parents)
    diff = rest_pos_norm[:, None, :] - rest_pos_norm[None, :, :]
    dist_euc = np.linalg.norm(diff, axis=-1).astype(np.float32)
    rel_type = compute_joint_relations(fk.parents)
    bone_lengths = np.linalg.norm(offsets_canon, axis=-1).astype(np.float32)
    part = partition_kinematic_chains(fk.parents, rest_pos=rest_pos_norm)

    return RigTopologyNP(
        parents=fk.parents,
        root_idx=fk.root_idx,
        rest_pos=rest_pos_norm,
        d_topo=d_topo,
        R_align=R_align,
        t_align=t_align,
        R_canon_rest=R_canon_rest,
        R_dcc_rest=rest_rot_norm,
        Q_dcc=Q_dcc,
        offsets_canon=offsets_canon,
        offsets_dcc=offsets_dcc,
        bone_lengths=bone_lengths,
        dist_geo=dist_geo,
        dist_euc=dist_euc,
        rel_type=rel_type,
        is_root=part.is_root,
        is_leaf=part.is_leaf,
        chains=part.chains,
        chain_ids=part.chain_ids,
        chain_u=part.chain_u,
        fk_levels=fk,
        joint_names=tuple(joint_names) if joint_names is not None else None,
    )


# ---------------------------------------------------------------------------
# Analytical SO(3) Damped Least-Squares (DLS) IK (pure NumPy, ~0.2 ms/frame)
# ---------------------------------------------------------------------------


def _build_ancestor_mask(parents: Sequence[int], lock_root_rot: bool) -> np.ndarray:
    J = len(parents)
    mat = np.zeros((J, J), dtype=np.float32)
    for j in range(J):
        cur = int(parents[j])
        while cur >= 0:
            if not (lock_root_rot and cur == ROOT_JOINT_IDX):
                mat[j, cur] = 1.0
            cur = int(parents[cur])
    return mat


def damped_least_squares_ik(
    local_rotmats: np.ndarray,
    offsets_canon: np.ndarray,
    parents: Sequence[int] | np.ndarray,
    target_positions: np.ndarray,
    pin_mask: np.ndarray,
    num_iters: int = 4,
    damping: float = 1e-3,
    max_step_rad: float = 0.5,
    lock_root_rot: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized pure-NumPy analytical DLS IK on SO(3) local rotations (exact bone lengths)."""
    L_in = np.asarray(local_rotmats, dtype=np.float32)
    squeeze_t = L_in.ndim == 3
    if squeeze_t:
        L = L_in[None].copy()
        targets = np.asarray(target_positions, dtype=np.float32)[None]
        pmask = np.asarray(pin_mask, dtype=bool)[None]
    else:
        L = L_in.copy()
        targets = np.asarray(target_positions, dtype=np.float32)
        pmask = np.asarray(pin_mask, dtype=bool)

    T, J, _, _ = L.shape
    off = np.asarray(offsets_canon, dtype=np.float32)
    p_arr = np.asarray(parents, dtype=np.int64)
    p_list = p_arr.tolist()
    p_clamped = np.maximum(p_arr, 0)
    is_root = (p_arr == -1).reshape(J, 1, 1)
    eye = np.eye(3, dtype=np.float32)[None]

    anc_mask = _build_ancestor_mask(p_list, lock_root_rot=lock_root_rot)
    lam_sq = float(damping) ** 2
    fk_levels = compute_fk_levels(p_arr)

    for t in range(T):
        pinned = [int(e) for e in np.where(pmask[t])[0].tolist() if int(e) != ROOT_JOINT_IDX]
        if not pinned:
            continue

        P = len(pinned)
        pin_idx = np.array(pinned, dtype=np.int64)
        anc_p = anc_mask[pin_idx]  # (P, J)
        L_t = L[t]
        tgt_p = targets[t, pin_idx]  # (P, 3)

        for _ in range(num_iters):
            pos, world_rot = forward_kinematics_rotmat(L_t, off, fk_levels, return_rotmats=True)
            res = (tgt_p - pos[pin_idx]).reshape(-1)
            if float(np.linalg.norm(res)) < 1e-6:
                break

            r = (pos[pin_idx, None, :] - pos[None, :, :]) * anc_p[:, :, None]  # (P, J, 3)
            rx, ry, rz = r[..., 0], r[..., 1], r[..., 2]
            zero = np.zeros_like(rx)
            skew = np.stack(
                [
                    np.stack([zero, rz, -ry], axis=-1),
                    np.stack([-rz, zero, rx], axis=-1),
                    np.stack([ry, -rx, zero], axis=-1),
                ],
                axis=-2,
            )  # (P, J, 3, 3)
            J_ik = np.transpose(skew, (0, 2, 1, 3)).reshape(3 * P, 3 * J)

            JJt = J_ik @ J_ik.T
            JJt[np.diag_indices(3 * P)] += lam_sq
            y = np.linalg.solve(JJt, res)
            d_omega = (J_ik.T @ y).reshape(J, 3)

            norms = np.linalg.norm(d_omega, axis=-1, keepdims=True)
            scale = np.minimum(1.0, max_step_rad / np.maximum(norms, 1e-8))
            d_omega = d_omega * scale

            dR_world = so3_exp(d_omega)
            R_parent = np.where(is_root, eye, world_rot[p_clamped])
            dR_local = np.swapaxes(R_parent, -1, -2) @ dR_world @ R_parent
            L_t = dR_local @ L_t

        L[t] = L_t

    final_pos = forward_kinematics_rotmat(L, off, fk_levels)
    assert isinstance(final_pos, np.ndarray)
    if squeeze_t:
        return L[0], final_pos[0]
    return L, final_pos
