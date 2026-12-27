"""Topology-invariant rig normalization, canonical bone frames, and chain partitioning.

Implements Milestone 1 geometry & kinematics primitives per AGENTS.md:
- Geodesic topology diameter D_topo normalization (initial root at origin, Y-up, +Z forward).
- Deterministic canonical bone rest frames (+Y along bone) and static Q_dcc = R_canon_rest^T @ R_dcc_rest.
- Closed-form conversion between canonical root-space 6D orientations and parent-local rotations
  (both canonical local and DCC local).
- Deterministic degree-2 kinematic chain partitioning with geodesic chain_u in [0, 1].
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import Tensor

from .fk import (
    FKLevels,
    accumulate_rotations,
    compute_fk_levels,
    rot6d_to_rotmat,
    rotmat_to_rot6d,
)


@dataclass(frozen=True)
class ChainPartition:
    """Deterministic degree-2 kinematic chain partition of a skeletal tree."""

    chains: tuple[tuple[int, ...], ...]
    chain_ids: Tensor  # (J,) int64
    chain_u: Tensor  # (J,) float32 in [0, 1], geodesic arc-length along chain
    is_root: Tensor  # (J,) float32 (0 or 1)
    is_leaf: Tensor  # (J,) float32 (0 or 1)

    @property
    def num_chains(self) -> int:
        return len(self.chains)


@dataclass(frozen=True)
class RigTopology:
    """Complete canonicalized static rig representation."""

    parents: Tensor  # (J,) int64
    root_idx: int
    rest_pos: Tensor  # (J, 3) normalized (root at origin, Y-up, +Z forward, D_topo == 1)
    d_topo: float  # original metric geodesic topology diameter
    R_align: Tensor  # (3, 3) alignment rotation world -> normalized
    t_align: Tensor  # (3,) alignment translation (original rest root pos)
    R_canon_rest: Tensor  # (J, 3, 3) canonical rest frames (+Y along bone)
    R_dcc_rest: Tensor  # (J, 3, 3) DCC rest frames in normalized root space
    Q_dcc: Tensor  # (J, 3, 3) = R_canon_rest^T @ R_dcc_rest
    offsets_canon: Tensor  # (J, 3) rest offsets in parent canonical frame
    offsets_dcc: Tensor  # (J, 3) rest offsets in parent DCC frame
    bone_lengths: Tensor  # (J,) normalized bone lengths (0 at root)
    dist_geo: Tensor  # (J, J) normalized shortest-path tree distances (max == 1 for J > 1)
    is_root: Tensor  # (J,) float32
    is_leaf: Tensor  # (J,) float32
    chains: tuple[tuple[int, ...], ...]
    chain_ids: Tensor  # (J,) int64
    chain_u: Tensor  # (J,) float32
    fk_levels: FKLevels
    joint_names: tuple[str, ...] | None = None

    @property
    def num_joints(self) -> int:
        return int(self.parents.shape[0])

    @property
    def num_chains(self) -> int:
        return len(self.chains)

    def to(self, device: torch.device | str) -> RigTopology:
        return RigTopology(
            parents=self.parents.to(device),
            root_idx=self.root_idx,
            rest_pos=self.rest_pos.to(device),
            d_topo=self.d_topo,
            R_align=self.R_align.to(device),
            t_align=self.t_align.to(device),
            R_canon_rest=self.R_canon_rest.to(device),
            R_dcc_rest=self.R_dcc_rest.to(device),
            Q_dcc=self.Q_dcc.to(device),
            offsets_canon=self.offsets_canon.to(device),
            offsets_dcc=self.offsets_dcc.to(device),
            bone_lengths=self.bone_lengths.to(device),
            dist_geo=self.dist_geo.to(device),
            is_root=self.is_root.to(device),
            is_leaf=self.is_leaf.to(device),
            chains=self.chains,
            chain_ids=self.chain_ids.to(device),
            chain_u=self.chain_u.to(device),
            fk_levels=self.fk_levels.to(device),
            joint_names=self.joint_names,
        )


def _as_tensor(x: Tensor | Sequence, dtype: torch.dtype | None = None, device=None) -> Tensor:
    if isinstance(x, Tensor):
        return x.to(dtype=dtype or x.dtype, device=device or x.device)
    return torch.as_tensor(x, dtype=dtype, device=device)


def validate_tree(parents: Sequence[int] | Tensor) -> tuple[Tensor, int]:
    """Validate that parents encodes a connected rooted tree with one root (-1).

    Returns:
        (parents_tensor_int64, root_idx)
    """
    p_tensor = _as_tensor(parents, dtype=torch.long)
    if p_tensor.ndim != 1:
        raise ValueError(f"Expected 1D parents tensor, got shape {tuple(p_tensor.shape)}")
    levels = compute_fk_levels(p_tensor)
    return p_tensor, levels.root_idx


def compute_geodesic_distances(
    rest_pos: Tensor,
    parents: Sequence[int] | Tensor,
) -> tuple[Tensor, float]:
    """Compute exact all-pairs tree shortest-path geodesic distances and topology diameter D_topo.

    Edge weight for edge (p, j) is the Euclidean rest bone length ||rest_pos[j] - rest_pos[p]||_2.
    Geodesic diameter D_topo = max_{u, v} d_geo(u, v). Invariant to collinear twist-bone subdivision.

    Args:
        rest_pos: Rest joint positions of shape (J, 3).
        parents: Parent index array of shape (J,) with -1 for root.

    Returns:
        (dist_geo, d_topo) where dist_geo has shape (J, J) in rest_pos.dtype/device
        and d_topo is a Python float.
    """
    if rest_pos.ndim != 2 or rest_pos.shape[-1] != 3:
        raise ValueError(f"Expected rest_pos (J, 3), got {tuple(rest_pos.shape)}")
    p_tensor, _ = validate_tree(parents)
    J = rest_pos.shape[0]
    if p_tensor.shape[0] != J:
        raise ValueError(f"Joint count mismatch: rest_pos has {J}, parents has {p_tensor.shape[0]}")

    pos64 = rest_pos.detach().to(dtype=torch.float64, device="cpu")
    p_list = p_tensor.detach().cpu().tolist()

    adj: list[list[tuple[int, float]]] = [[] for _ in range(J)]
    for j, p in enumerate(p_list):
        if p >= 0:
            length = float(torch.linalg.vector_norm(pos64[j] - pos64[p]).item())
            adj[p].append((j, length))
            adj[j].append((p, length))

    dist = torch.zeros((J, J), dtype=torch.float64)
    for src in range(J):
        # Tree BFS/DFS from src visits each node once in O(J)
        stack: list[tuple[int, int, float]] = [(src, -1, 0.0)]
        while stack:
            u, prev, acc = stack.pop()
            dist[src, u] = acc
            for v, w in adj[u]:
                if v != prev:
                    stack.append((v, u, acc + w))

    d_topo = float(dist.max().item()) if J > 1 else 0.0
    return dist.to(dtype=rest_pos.dtype, device=rest_pos.device), d_topo


def infer_facing_vector(
    rest_pos: Tensor,
    left_idx: int,
    right_idx: int,
    up_axis: Sequence[float] | Tensor = (0.0, 1.0, 0.0),
    eps: float = 1e-8,
) -> Tensor:
    """Infer character forward vector from a (left, right) joint pair and up axis.

    In a right-handed Y-up +Z-forward frame, character left is +X and right is -X,
    so forward = normalize((left - right) x up).
    """
    up = _as_tensor(up_axis, dtype=rest_pos.dtype, device=rest_pos.device)
    up = up / torch.linalg.vector_norm(up).clamp(min=eps)
    lr = rest_pos[left_idx] - rest_pos[right_idx]
    fwd = torch.linalg.cross(lr, up, dim=-1)
    norm = torch.linalg.vector_norm(fwd)
    if float(norm.item()) <= eps:
        raise ValueError("Degenerate facing pair: (left - right) is parallel to up_axis.")
    return fwd / norm


def compute_alignment_transform(
    up_axis: Sequence[float] | Tensor = (0.0, 1.0, 0.0),
    forward_vec: Sequence[float] | Tensor = (0.0, 0.0, 1.0),
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
    eps: float = 1e-8,
) -> Tensor:
    """Build R_align in SO(3) mapping source `up_axis` -> +Y and horizontal `forward_vec` -> +Z.

    For any column vector v in source coordinates, v_norm = R_align @ v.
    """
    up = _as_tensor(up_axis, dtype=torch.float64, device="cpu")
    fwd = _as_tensor(forward_vec, dtype=torch.float64, device="cpu")

    up_norm = torch.linalg.vector_norm(up)
    if float(up_norm.item()) <= eps:
        raise ValueError("up_axis must be non-zero.")
    y_src = up / up_norm

    # Project forward onto plane orthogonal to up_axis
    fwd_proj = fwd - torch.dot(fwd, y_src) * y_src
    fwd_norm = torch.linalg.vector_norm(fwd_proj)
    if float(fwd_norm.item()) <= eps:
        # Fallback orthogonal vector when forward_vec is collinear with up_axis
        cand = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)
        if abs(float(torch.dot(cand, y_src).item())) > 0.9:
            cand = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
        fwd_proj = cand - torch.dot(cand, y_src) * y_src
        fwd_norm = torch.linalg.vector_norm(fwd_proj)
    z_src = fwd_proj / fwd_norm
    x_src = torch.linalg.cross(y_src, z_src, dim=-1)
    x_src = x_src / torch.linalg.vector_norm(x_src).clamp(min=eps)

    # Rows of R_align are x_src, y_src, z_src so R_align @ [x_src, y_src, z_src] = I
    R_align = torch.stack([x_src, y_src, z_src], dim=0)
    return R_align.to(dtype=dtype, device=device)


def normalize_rig_rest(
    rest_pos_world: Tensor,
    parents: Sequence[int] | Tensor,
    rest_rot_world: Tensor | None = None,
    up_axis: Sequence[float] | Tensor = (0.0, 1.0, 0.0),
    forward_vec: Sequence[float] | Tensor = (0.0, 0.0, 1.0),
    eps: float = 1e-8,
) -> tuple[Tensor, Tensor, float, Tensor, Tensor]:
    """Normalize a rig's rest pose: root at origin, Y-up, facing +Z, scaled by D_topo.

    Args:
        rest_pos_world: Rest joint positions (J, 3) in source metric units.
        parents: Parent index array (J,).
        rest_rot_world: Optional DCC rest orientations (J, 3, 3) in source world frame.
            Defaults to identity for each joint when None.
        up_axis: Source up axis vector (default +Y).
        forward_vec: Source facing direction vector (default +Z).

    Returns:
        (rest_pos_norm, rest_rot_norm, d_topo, R_align, t_align)
    """
    p_tensor, root_idx = validate_tree(parents)
    J = rest_pos_world.shape[0]
    dtype = rest_pos_world.dtype
    device = rest_pos_world.device

    _, d_topo = compute_geodesic_distances(rest_pos_world, p_tensor)
    scale = d_topo if d_topo > eps else 1.0

    R_align = compute_alignment_transform(up_axis=up_axis, forward_vec=forward_vec, dtype=dtype, device=device)
    t_align = rest_pos_world[root_idx].clone()

    rest_pos_norm = torch.matmul(rest_pos_world - t_align.unsqueeze(0), R_align.transpose(-1, -2)) / scale

    if rest_rot_world is None:
        eye = torch.eye(3, dtype=dtype, device=device).unsqueeze(0).expand(J, 3, 3)
        rest_rot_norm = torch.matmul(R_align.unsqueeze(0), eye)
    else:
        if rest_rot_world.shape != (J, 3, 3):
            raise ValueError(f"Expected rest_rot_world ({J}, 3, 3), got {tuple(rest_rot_world.shape)}")
        rest_rot_norm = torch.matmul(R_align.unsqueeze(0), rest_rot_world.to(dtype=dtype, device=device))

    return rest_pos_norm, rest_rot_norm, d_topo, R_align, t_align


def normalize_motion(
    world_pos: Tensor,
    root_idx: int,
    d_topo: float,
    R_align: Tensor,
    t_align: Tensor | None = None,
    world_rot: Tensor | None = None,
    eps: float = 1e-8,
) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
    """Normalize a motion clip (..., T, J, 3) using rest D_topo and alignment transform.

    Places initial root at frame t=0 at the origin when t_align is None, aligns to
    Y-up +Z-forward, and scales by 1 / D_topo.

    Returns:
        (pos_norm, p_root, root_pos_norm, rot_norm)
        - pos_norm: (..., T, J, 3) normalized world-space positions (initial root at origin)
        - p_root: (..., T, J, 3) root-relative normalized positions (p_root[..., root, :] == 0)
        - root_pos_norm: (..., T, 3) normalized root world trajectory
        - rot_norm: (..., T, J, 3, 3) or None if world_rot is None
    """
    scale = d_topo if d_topo > eps else 1.0
    R_align = R_align.to(dtype=world_pos.dtype, device=world_pos.device)

    if t_align is None:
        # Initial root position at t = 0
        t0 = world_pos[..., 0:1, root_idx : root_idx + 1, :]
    else:
        t0 = t_align.to(dtype=world_pos.dtype, device=world_pos.device)
        while t0.ndim < world_pos.ndim:
            t0 = t0.unsqueeze(-2)

    pos_norm = torch.matmul(world_pos - t0, R_align.transpose(-1, -2)) / scale
    root_pos_norm = pos_norm[..., root_idx, :]
    p_root = pos_norm - root_pos_norm.unsqueeze(-2)

    rot_norm: Tensor | None = None
    if world_rot is not None:
        rot_norm = torch.matmul(R_align, world_rot.to(dtype=world_pos.dtype, device=world_pos.device))

    return pos_norm, p_root, root_pos_norm, rot_norm


def denormalize_positions(
    pos_norm: Tensor,
    d_topo: float,
    R_align: Tensor,
    t_align: Tensor | None = None,
    eps: float = 1e-8,
) -> Tensor:
    """Invert geodesic diameter normalization back to original metric world coordinates."""
    scale = d_topo if d_topo > eps else 1.0
    R_align = R_align.to(dtype=pos_norm.dtype, device=pos_norm.device)
    # R_align is orthogonal so R_align^T @ p_norm == p_norm @ R_align for row vectors
    pos_world = torch.matmul(pos_norm * scale, R_align)
    if t_align is not None:
        t = t_align.to(dtype=pos_norm.dtype, device=pos_norm.device)
        pos_world = pos_world + t
    return pos_world


def build_canonical_bone_frames(
    rest_pos: Tensor,
    parents: Sequence[int] | Tensor,
    rest_rot_dcc: Tensor | None = None,
    eps: float = 1e-8,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Build deterministic canonical rest bone frames (+Y along bone) and static Q_dcc.

    Per AGENTS.md:
        Q_dcc = R_canon_rest^T @ R_dcc_rest

    For each joint j:
    - Single child c: +Y points along normalize(rest_pos[c] - rest_pos[j]).
    - Multiple children: +Y points along normalize(mean(rest_pos[children]) - rest_pos[j]),
      falling back to incoming bone direction or world +Y if degenerate.
    - Leaf (no children): +Y points along incoming bone normalize(rest_pos[j] - rest_pos[p]),
      falling back to parent's +Y or world +Y if zero-length.
    - Secondary axis deterministically aligns +Z near world +Z (falling back to world +Y
      when |y . +Z| >= 0.99), producing a right-handed SO(3) frame R_canon_rest = [x, y, z].

    Args:
        rest_pos: Normalized rest joint positions (J, 3).
        parents: Parent index array (J,).
        rest_rot_dcc: Optional DCC rest orientations (J, 3, 3) in the same normalized frame.
            If None, assumes identity rest frames.

    Returns:
        (R_canon_rest, Q_dcc, offsets_canon, offsets_dcc)
        - R_canon_rest: (J, 3, 3)
        - Q_dcc: (J, 3, 3) = R_canon_rest^T @ R_dcc_rest
        - offsets_canon: (J, 3) rest offsets in parent canonical frame
        - offsets_dcc: (J, 3) rest offsets in parent DCC frame
    """
    p_tensor, root_idx = validate_tree(parents)
    J = rest_pos.shape[0]
    dtype = rest_pos.dtype
    device = rest_pos.device
    p_list = p_tensor.detach().cpu().tolist()

    children: list[list[int]] = [[] for _ in range(J)]
    for j, p in enumerate(p_list):
        if p >= 0:
            children[p].append(j)

    pos64 = rest_pos.detach().to(dtype=torch.float64, device="cpu")
    y_axes = torch.zeros((J, 3), dtype=torch.float64)
    y_valid = [False] * J

    # First pass in topological BFS order so parent fallback is always available
    levels = compute_fk_levels(p_tensor, device="cpu")
    bfs_order = [int(j) for lvl in levels.level_nodes for j in lvl.tolist()]

    world_y = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64)
    world_z = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)

    for j in bfs_order:
        ch = children[j]
        p = p_list[j]
        vec: Tensor | None = None

        if len(ch) == 1:
            cand = pos64[ch[0]] - pos64[j]
            if float(torch.linalg.vector_norm(cand).item()) > eps:
                vec = cand
        elif len(ch) > 1:
            mean_child = pos64[ch].mean(dim=0)
            cand = mean_child - pos64[j]
            if float(torch.linalg.vector_norm(cand).item()) > eps:
                vec = cand

        # Leaf or degenerate outgoing vector -> use incoming bone direction
        if vec is None and p >= 0:
            cand = pos64[j] - pos64[p]
            if float(torch.linalg.vector_norm(cand).item()) > eps:
                vec = cand

        # Still degenerate -> inherit parent's +Y axis or world +Y
        if vec is None:
            if p >= 0 and y_valid[p]:
                y_axes[j] = y_axes[p]
            else:
                y_axes[j] = world_y
        else:
            y_axes[j] = vec / torch.linalg.vector_norm(vec)
        y_valid[j] = True

    R_canon_64 = torch.zeros((J, 3, 3), dtype=torch.float64)
    for j in range(J):
        y = y_axes[j]
        ref = world_z if abs(float(torch.dot(y, world_z).item())) < 0.99 else world_y
        x = torch.linalg.cross(y, ref, dim=-1)
        x = x / torch.linalg.vector_norm(x).clamp(min=eps)
        z = torch.linalg.cross(x, y, dim=-1)
        z = z / torch.linalg.vector_norm(z).clamp(min=eps)
        R_canon_64[j] = torch.stack([x, y, z], dim=-1)

    R_canon_rest = R_canon_64.to(dtype=dtype, device=device)

    if rest_rot_dcc is None:
        R_dcc_rest = torch.eye(3, dtype=dtype, device=device).unsqueeze(0).expand(J, 3, 3).clone()
    else:
        if rest_rot_dcc.shape != (J, 3, 3):
            raise ValueError(f"Expected rest_rot_dcc ({J}, 3, 3), got {tuple(rest_rot_dcc.shape)}")
        R_dcc_rest = rest_rot_dcc.to(dtype=dtype, device=device)

    Q_dcc = torch.matmul(R_canon_rest.transpose(-1, -2), R_dcc_rest)

    # Rest bone offsets in parent's canonical frame and parent's DCC frame
    p_clamped = p_tensor.to(device=device).clamp(min=0)
    delta_rest = rest_pos - rest_pos[p_clamped]  # (J, 3), zero at root after masking
    delta_rest = delta_rest.clone()
    delta_rest[root_idx] = 0.0

    R_canon_parent = R_canon_rest[p_clamped]
    R_dcc_parent = R_dcc_rest[p_clamped]
    offsets_canon = torch.matmul(R_canon_parent.transpose(-1, -2), delta_rest.unsqueeze(-1)).squeeze(-1)
    offsets_dcc = torch.matmul(R_dcc_parent.transpose(-1, -2), delta_rest.unsqueeze(-1)).squeeze(-1)
    offsets_canon[root_idx] = 0.0
    offsets_dcc[root_idx] = 0.0

    return R_canon_rest, Q_dcc, offsets_canon, offsets_dcc


def dcc_root_rot_to_canonical_6d(R_dcc_root: Tensor, Q_dcc: Tensor) -> Tensor:
    """Convert DCC root-space orientations (..., J, 3, 3) to canonical root-space 6D (..., J, 6).

    Uses R_canon = R_dcc @ Q_dcc^T.
    """
    Q = Q_dcc.to(dtype=R_dcc_root.dtype, device=R_dcc_root.device)
    R_canon = torch.matmul(R_dcc_root, Q.transpose(-1, -2))
    return rotmat_to_rot6d(R_canon)


def canonical_6d_to_dcc_root_rot(R_canon_6d: Tensor, Q_dcc: Tensor) -> Tensor:
    """Recover DCC root-space orientations (..., J, 3, 3) from canonical 6D (..., J, 6).

    Uses R_dcc = R_canon @ Q_dcc.
    """
    R_canon = rot6d_to_rotmat(R_canon_6d)
    Q = Q_dcc.to(dtype=R_canon.dtype, device=R_canon.device)
    return torch.matmul(R_canon, Q)


def canonical_6d_to_local_rot(
    R_canon_6d: Tensor,
    parents: Sequence[int] | Tensor,
    Q_dcc: Tensor | None = None,
    return_6d: bool = False,
) -> Tensor:
    """Closed-form conversion from canonical root-space 6D orientations to parent-local rotations.

    When Q_dcc is provided, recovers DCC parent-local rotations:
        R_dcc = R_canon @ Q_dcc
        L_dcc[root] = R_dcc[root]
        L_dcc[j]    = R_dcc[parent(j)]^T @ R_dcc[j]

    When Q_dcc is None, recovers canonical parent-local rotations:
        L_canon[root] = R_canon[root]
        L_canon[j]    = R_canon[parent(j)]^T @ R_canon[j]

    Args:
        R_canon_6d: Canonical root-space 6D orientations of shape (..., J, 6).
        parents: Parent index array of shape (J,) with -1 for root.
        Q_dcc: Optional static change-of-basis (J, 3, 3) = R_canon_rest^T @ R_dcc_rest
            (or broadcastable (..., J, 3, 3)).
        return_6d: If True, returns (..., J, 6); otherwise returns (..., J, 3, 3).

    Returns:
        Parent-local rotations of shape (..., J, 3, 3) or (..., J, 6).
    """
    R_root = rot6d_to_rotmat(R_canon_6d)
    if Q_dcc is not None:
        Q = Q_dcc.to(dtype=R_root.dtype, device=R_root.device)
        R_root = torch.matmul(R_root, Q)

    p_tensor = _as_tensor(parents, dtype=torch.long, device=R_root.device)
    J = R_root.shape[-3]
    if p_tensor.ndim == 1:
        if p_tensor.shape[0] != J:
            raise ValueError(f"Joint count mismatch: R_canon_6d has {J}, parents has {p_tensor.shape[0]}")
        is_root = p_tensor == -1
        p_clamped = p_tensor.clamp(min=0)
        R_parent = R_root.index_select(-3, p_clamped)
        L_all = torch.matmul(R_parent.transpose(-1, -2), R_root)
        root_mask = is_root.view((1,) * (R_root.ndim - 3) + (J, 1, 1))
        L_local = torch.where(root_mask, R_root, L_all)
    elif p_tensor.ndim == 2:
        B, J_p = p_tensor.shape
        if R_root.shape[0] != B or J_p != J:
            raise ValueError(
                f"Shape mismatch: R_canon_6d {tuple(R_canon_6d.shape)} vs parents {(B, J_p)}"
            )
        mid_dims = R_root.ndim - 4  # e.g. 1 when (B, T, J, 3, 3)
        view_shape = (B,) + (1,) * mid_dims + (J,)
        p_exp = p_tensor.view(view_shape)
        is_root_or_pad = p_exp < 0
        p_clamped = p_exp.clamp(min=0)
        gather_idx = p_clamped.unsqueeze(-1).unsqueeze(-1).expand_as(R_root)
        R_parent = torch.gather(R_root, dim=-3, index=gather_idx)
        L_all = torch.matmul(R_parent.transpose(-1, -2), R_root)
        L_local = torch.where(is_root_or_pad.unsqueeze(-1).unsqueeze(-1), R_root, L_all)
    else:
        raise ValueError(f"Expected 1D (J,) or 2D (B, J) parents, got shape {tuple(p_tensor.shape)}")

    if return_6d:
        return rotmat_to_rot6d(L_local)
    return L_local


def local_rot_to_canonical_6d(
    local_rot: Tensor,
    parents: Sequence[int] | Tensor | FKLevels,
    Q_dcc: Tensor | None = None,
) -> Tensor:
    """Closed-form conversion from parent-local rotations to canonical root-space 6D.

    Accepts local_rot as either 6D (..., J, 6) or rotation matrices (..., J, 3, 3).
    If Q_dcc is provided, local_rot is interpreted as DCC parent-local rotations and
    converted to canonical space via R_canon = R_dcc @ Q_dcc^T. If Q_dcc is None,
    local_rot is interpreted as canonical parent-local rotations.
    """
    if local_rot.shape[-1] == 6 and (local_rot.ndim < 2 or local_rot.shape[-2] != 3):
        local_rotmats = rot6d_to_rotmat(local_rot)
    elif local_rot.shape[-2:] == (3, 3):
        local_rotmats = local_rot
    else:
        raise ValueError(
            f"Expected local_rot of shape (..., J, 6) or (..., J, 3, 3), got {tuple(local_rot.shape)}"
        )

    R_root = accumulate_rotations(local_rotmats, parents)
    if Q_dcc is not None:
        Q = Q_dcc.to(dtype=R_root.dtype, device=R_root.device)
        R_canon = torch.matmul(R_root, Q.transpose(-1, -2))
    else:
        R_canon = R_root
    return rotmat_to_rot6d(R_canon)


def dcc_local_to_rest_delta(
    L_dcc: Tensor,
    rest_rot_dcc: Tensor,
    parents: Sequence[int] | Tensor,
) -> Tensor:
    """Convert absolute DCC parent-local rotations L_dcc to zero-at-rest pose deltas M_dcc.

    In Blender PoseBone / Maya JointOrient conventions:
        L_dcc[j] = L_dcc_rest[j] @ M_dcc[j]  =>  M_dcc[j] = L_dcc_rest[j]^T @ L_dcc[j]
    """
    p_tensor = _as_tensor(parents, dtype=torch.long, device=L_dcc.device)
    R_rest = rest_rot_dcc.to(dtype=L_dcc.dtype, device=L_dcc.device)
    p_clamped = p_tensor.clamp(min=0)
    L_rest = torch.matmul(R_rest[p_clamped].transpose(-1, -2), R_rest)
    root_mask = (p_tensor == -1).view(-1, 1, 1)
    L_rest = torch.where(root_mask, R_rest, L_rest)
    return torch.matmul(L_rest.transpose(-1, -2), L_dcc)


def rest_delta_to_dcc_local(
    M_dcc: Tensor,
    rest_rot_dcc: Tensor,
    parents: Sequence[int] | Tensor,
) -> Tensor:
    """Convert zero-at-rest DCC pose deltas M_dcc to absolute DCC parent-local rotations L_dcc."""
    p_tensor = _as_tensor(parents, dtype=torch.long, device=M_dcc.device)
    R_rest = rest_rot_dcc.to(dtype=M_dcc.dtype, device=M_dcc.device)
    p_clamped = p_tensor.clamp(min=0)
    L_rest = torch.matmul(R_rest[p_clamped].transpose(-1, -2), R_rest)
    root_mask = (p_tensor == -1).view(-1, 1, 1)
    L_rest = torch.where(root_mask, R_rest, L_rest)
    return torch.matmul(L_rest, M_dcc)


def partition_kinematic_chains(
    parents: Sequence[int] | Tensor,
    rest_pos: Tensor | None = None,
    eps: float = 1e-8,
) -> ChainPartition:
    """Deterministically partition a skeletal tree into maximal degree-2 kinematic chains.

    Every joint 0..J-1 belongs to exactly one chain:
    - If root has 1 child (e.g. a serpentine chain), the first chain starts at root and
      extends through degree-2 joints until the first leaf or branching junction (inclusive).
    - If root has 0 or >=2 children (e.g. humanoid/quadruped pelvis), root is its own
      1-joint chain `[root]`, and each child starts a maximal chain walking down through
      single-child (degree-2) joints until the first leaf or branching junction (inclusive).
    - Children at branching junctions are traversed in deterministic ascending index order.
    - `chain_u` is the normalized geodesic arc-length coordinate in [0, 1] along each chain,
      which is exact and invariant under collinear twist-bone subdivision.
    """
    p_tensor, root_idx = validate_tree(parents)
    J = int(p_tensor.shape[0])
    p_list = p_tensor.detach().cpu().tolist()

    children: list[list[int]] = [[] for _ in range(J)]
    for j, p in enumerate(p_list):
        if p >= 0:
            children[p].append(j)
    for ch in children:
        ch.sort()

    chains_py: list[tuple[int, ...]] = []

    def _trace_chain(start: int) -> None:
        chain = [start]
        curr = start
        while len(children[curr]) == 1:
            curr = children[curr][0]
            chain.append(curr)
        chains_py.append(tuple(chain))
        # If terminal node is a branching junction, start new chains at each child
        if len(children[curr]) >= 2:
            for c in children[curr]:
                _trace_chain(c)

    if len(children[root_idx]) == 1:
        _trace_chain(root_idx)
    else:
        chains_py.append((root_idx,))
        for c in children[root_idx]:
            _trace_chain(c)

    chain_ids = torch.full((J,), -1, dtype=torch.long)
    chain_u = torch.zeros((J,), dtype=torch.float32)

    pos64 = (
        rest_pos.detach().to(dtype=torch.float64, device="cpu")
        if rest_pos is not None
        else None
    )

    for cid, ch in enumerate(chains_py):
        k = len(ch)
        for j in ch:
            chain_ids[j] = cid
        if k == 1:
            chain_u[ch[0]] = 0.0
            continue

        if pos64 is not None:
            arc = [0.0] * k
            for i in range(1, k):
                seg = float(torch.linalg.vector_norm(pos64[ch[i]] - pos64[ch[i - 1]]).item())
                arc[i] = arc[i - 1] + seg
            total = arc[-1]
            if total > eps:
                for i, j in enumerate(ch):
                    chain_u[j] = float(arc[i] / total)
            else:
                for i, j in enumerate(ch):
                    chain_u[j] = float(i / (k - 1))
        else:
            for i, j in enumerate(ch):
                chain_u[j] = float(i / (k - 1))

    is_root = torch.zeros((J,), dtype=torch.float32)
    is_root[root_idx] = 1.0
    is_leaf = torch.tensor([1.0 if len(children[j]) == 0 else 0.0 for j in range(J)], dtype=torch.float32)

    device = rest_pos.device if rest_pos is not None else p_tensor.device
    return ChainPartition(
        chains=tuple(chains_py),
        chain_ids=chain_ids.to(device=device),
        chain_u=chain_u.to(device=device),
        is_root=is_root.to(device=device),
        is_leaf=is_leaf.to(device=device),
    )


# Discrete pairwise joint relation types for Geodesic Graph Attention Bias B^(h)
REL_SELF = 0
REL_PARENT = 1
REL_CHILD = 2
REL_ANCESTOR = 3
REL_DESCENDANT = 4
REL_SIBLING = 5
REL_OTHER = 6
NUM_JOINT_RELATIONS = 7


def compute_joint_relations(parents: Sequence[int] | Tensor) -> Tensor:
    """Compute (J, J) discrete tree relation types between query joint i and key joint j.

    Relation IDs (per AGENTS.md; never uses raw integer hop counts):
        0: self (i == j)
        1: parent (j == parent[i])
        2: child (i == parent[j])
        3: ancestor (j is strict non-parent ancestor of i)
        4: descendant (j is strict non-child descendant of i)
        5: sibling (i != j and parent[i] == parent[j] >= 0)
        6: other
    """
    p_tensor, _ = validate_tree(parents)
    J = int(p_tensor.shape[0])
    p_list = p_tensor.detach().cpu().tolist()

    rel = torch.full((J, J), REL_OTHER, dtype=torch.long)
    for i in range(J):
        rel[i, i] = REL_SELF
        # Walk ancestors of i
        curr = p_list[i]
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

    # Siblings share the exact same non-negative parent
    for i in range(J):
        pi = p_list[i]
        if pi < 0:
            continue
        for j in range(i + 1, J):
            if p_list[j] == pi:
                rel[i, j] = REL_SIBLING
                rel[j, i] = REL_SIBLING

    return rel.to(device=p_tensor.device)


def build_rig_topology(
    rest_pos_world: Tensor,
    parents: Sequence[int] | Tensor,
    rest_rot_world: Tensor | None = None,
    up_axis: Sequence[float] | Tensor = (0.0, 1.0, 0.0),
    forward_vec: Sequence[float] | Tensor = (0.0, 0.0, 1.0),
    joint_names: Sequence[str] | None = None,
) -> RigTopology:
    """Build a complete normalized RigTopology from world-space rest pose and parent array."""
    p_tensor, root_idx = validate_tree(parents)
    rest_pos_norm, rest_rot_norm, d_topo, R_align, t_align = normalize_rig_rest(
        rest_pos_world=rest_pos_world,
        parents=p_tensor,
        rest_rot_world=rest_rot_world,
        up_axis=up_axis,
        forward_vec=forward_vec,
    )
    R_canon_rest, Q_dcc, offsets_canon, offsets_dcc = build_canonical_bone_frames(
        rest_pos=rest_pos_norm,
        parents=p_tensor,
        rest_rot_dcc=rest_rot_norm,
    )
    dist_geo, _ = compute_geodesic_distances(rest_pos_norm, p_tensor)
    bone_lengths = torch.linalg.vector_norm(offsets_canon, dim=-1)
    partition = partition_kinematic_chains(p_tensor, rest_pos=rest_pos_norm)
    fk_levels = compute_fk_levels(p_tensor, device=rest_pos_norm.device)

    return RigTopology(
        parents=p_tensor.to(device=rest_pos_norm.device),
        root_idx=root_idx,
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
        is_root=partition.is_root,
        is_leaf=partition.is_leaf,
        chains=partition.chains,
        chain_ids=partition.chain_ids,
        chain_u=partition.chain_u,
        fk_levels=fk_levels,
        joint_names=tuple(joint_names) if joint_names is not None else None,
    )
