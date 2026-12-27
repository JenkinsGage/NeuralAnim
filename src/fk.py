"""Batched differentiable PyTorch forward kinematics and SO(3) rotation utilities.

All operations avoid in-place writes so autograd, double-backward, and torch.compile
work reliably on both CPU and CUDA.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Literal, Sequence

import torch
from torch import Tensor


@dataclass(frozen=True)
class FKLevels:
    """Precomputed topological depth levels for fast depth-batched FK."""

    root_idx: int
    level_nodes: tuple[Tensor, ...]
    level_parent_pos: tuple[Tensor, ...]
    inv_perm: Tensor
    num_joints: int

    def to(self, device: torch.device | str) -> FKLevels:
        return FKLevels(
            root_idx=self.root_idx,
            level_nodes=tuple(t.to(device) for t in self.level_nodes),
            level_parent_pos=tuple(t.to(device) for t in self.level_parent_pos),
            inv_perm=self.inv_perm.to(device),
            num_joints=self.num_joints,
        )


def rotmat_to_rot6d(rotmat: Tensor) -> Tensor:
    """Convert rotation matrices (..., 3, 3) to Zhou et al. 6D representation (..., 6).

    Stores the first two columns concatenated: [col_0, col_1].
    """
    if rotmat.shape[-2:] != (3, 3):
        raise ValueError(f"Expected (..., 3, 3) rotation matrix, got {tuple(rotmat.shape)}")
    return torch.cat([rotmat[..., :, 0], rotmat[..., :, 1]], dim=-1)


def rot6d_to_rotmat(rot6d: Tensor, eps: float = 1e-8) -> Tensor:
    """Convert 6D continuous rotation (..., 6) to orthonormal SO(3) matrices (..., 3, 3).

    Uses differentiable Gram-Schmidt orthogonalization on the two 3D column vectors.
    """
    if rot6d.shape[-1] != 6:
        raise ValueError(f"Expected (..., 6) 6D rotation, got {tuple(rot6d.shape)}")
    a1 = rot6d[..., 0:3]
    a2 = rot6d[..., 3:6]

    a1_norm = torch.linalg.vector_norm(a1, dim=-1, keepdim=True)
    # Safe fallback to +X if a1 is nearly zero
    fallback_x = torch.zeros_like(a1)
    fallback_x[..., 0] = 1.0
    b1 = torch.where(a1_norm > eps, a1 / a1_norm.clamp(min=eps), fallback_x)

    proj = (b1 * a2).sum(dim=-1, keepdim=True) * b1
    b2_raw = a2 - proj
    b2_norm = torch.linalg.vector_norm(b2_raw, dim=-1, keepdim=True)

    # Safe fallback orthogonal to b1 when a2 is collinear with b1
    fallback_ref = torch.zeros_like(b1)
    use_z = (b1[..., 1].abs() > 0.9).unsqueeze(-1)
    fallback_ref_y = torch.zeros_like(b1)
    fallback_ref_y[..., 1] = 1.0
    fallback_ref_z = torch.zeros_like(b1)
    fallback_ref_z[..., 2] = 1.0
    fallback_ref = torch.where(use_z, fallback_ref_z, fallback_ref_y)
    b2_fallback = torch.linalg.cross(fallback_ref, b1, dim=-1)
    b2_fallback = b2_fallback / torch.linalg.vector_norm(
        b2_fallback, dim=-1, keepdim=True
    ).clamp(min=eps)

    b2 = torch.where(b2_norm > eps, b2_raw / b2_norm.clamp(min=eps), b2_fallback)
    b3 = torch.linalg.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-1)


def quat_to_rotmat(
    quat: Tensor,
    order: Literal["wxyz", "xyzw"] = "wxyz",
    eps: float = 1e-8,
) -> Tensor:
    """Convert unit (or unnormalized) quaternions (..., 4) to rotation matrices (..., 3, 3)."""
    if quat.shape[-1] != 4:
        raise ValueError(f"Expected (..., 4) quaternion, got {tuple(quat.shape)}")
    norm = torch.linalg.vector_norm(quat, dim=-1, keepdim=True)
    if order == "wxyz":
        ident = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=quat.dtype, device=quat.device)
        q = torch.where(norm > eps, quat / norm.clamp(min=eps), ident)
        w, x, y, z = q.unbind(dim=-1)
    elif order == "xyzw":
        ident = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=quat.dtype, device=quat.device)
        q = torch.where(norm > eps, quat / norm.clamp(min=eps), ident)
        x, y, z, w = q.unbind(dim=-1)
    else:
        raise ValueError(f"Unsupported quaternion order: {order!r}")

    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    row0 = torch.stack([1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)], dim=-1)
    row1 = torch.stack([2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)], dim=-1)
    row2 = torch.stack([2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def rotmat_to_quat(
    rotmat: Tensor,
    order: Literal["wxyz", "xyzw"] = "wxyz",
    eps: float = 1e-8,
) -> Tensor:
    """Convert SO(3) rotation matrices (..., 3, 3) to unit quaternions (..., 4).

    Uses Shepperd's numerically stable four-branch method with positive-w canonical sign.
    """
    if rotmat.shape[-2:] != (3, 3):
        raise ValueError(f"Expected (..., 3, 3) rotation matrix, got {tuple(rotmat.shape)}")
    m00 = rotmat[..., 0, 0]
    m11 = rotmat[..., 1, 1]
    m22 = rotmat[..., 2, 2]
    m01 = rotmat[..., 0, 1]
    m10 = rotmat[..., 1, 0]
    m02 = rotmat[..., 0, 2]
    m20 = rotmat[..., 2, 0]
    m12 = rotmat[..., 1, 2]
    m21 = rotmat[..., 2, 1]

    # Four candidate magnitudes (4 * q_i^2)
    t0 = 1.0 + m00 + m11 + m22
    t1 = 1.0 + m00 - m11 - m22
    t2 = 1.0 - m00 + m11 - m22
    t3 = 1.0 - m00 - m11 + m22

    # Candidate quaternions (w, x, y, z) for each branch
    s0 = torch.sqrt(t0.clamp(min=eps)) * 2.0
    q0 = torch.stack([0.25 * s0, (m21 - m12) / s0, (m02 - m20) / s0, (m10 - m01) / s0], dim=-1)

    s1 = torch.sqrt(t1.clamp(min=eps)) * 2.0
    q1 = torch.stack([(m21 - m12) / s1, 0.25 * s1, (m01 + m10) / s1, (m02 + m20) / s1], dim=-1)

    s2 = torch.sqrt(t2.clamp(min=eps)) * 2.0
    q2 = torch.stack([(m02 - m20) / s2, (m01 + m10) / s2, 0.25 * s2, (m12 + m21) / s2], dim=-1)

    s3 = torch.sqrt(t3.clamp(min=eps)) * 2.0
    q3 = torch.stack([(m10 - m01) / s3, (m02 + m20) / s3, (m12 + m21) / s3, 0.25 * s3], dim=-1)

    branches = torch.stack([q0, q1, q2, q3], dim=-2)  # (..., 4, 4)
    scores = torch.stack([t0, t1, t2, t3], dim=-1)  # (..., 4)
    best = scores.argmax(dim=-1, keepdim=True)  # (..., 1)
    idx = best.unsqueeze(-1).expand(*rotmat.shape[:-2], 1, 4)
    q = torch.gather(branches, dim=-2, index=idx).squeeze(-2)
    q = q / torch.linalg.vector_norm(q, dim=-1, keepdim=True).clamp(min=eps)

    # Canonicalize sign so w >= 0
    neg_w = q[..., 0:1] < 0.0
    q = torch.where(neg_w, -q, q)

    if order == "wxyz":
        return q
    if order == "xyzw":
        return torch.cat([q[..., 1:4], q[..., 0:1]], dim=-1)
    raise ValueError(f"Unsupported quaternion order: {order!r}")


def compute_fk_levels(
    parents: Sequence[int] | Tensor,
    device: torch.device | str | None = None,
) -> FKLevels:
    """Precompute topological BFS depth levels for a 1D parent array (J,).

    Supports arbitrary joint index orderings (root need not be 0, parents need
    not be topologically sorted).
    """
    if isinstance(parents, Tensor):
        if parents.ndim != 1:
            raise ValueError(f"compute_fk_levels expects 1D parents, got shape {tuple(parents.shape)}")
        p_list = [int(x) for x in parents.detach().cpu().tolist()]
        target_device = parents.device if device is None else torch.device(device)
    else:
        p_list = [int(x) for x in parents]
        target_device = torch.device("cpu") if device is None else torch.device(device)

    num_joints = len(p_list)
    if num_joints == 0:
        raise ValueError("Skeleton must have at least 1 joint.")

    roots = [i for i, p in enumerate(p_list) if p == -1]
    if len(roots) != 1:
        raise ValueError(f"Expected exactly 1 root (parent == -1), found {len(roots)}: {roots}")
    root_idx = roots[0]

    children: list[list[int]] = [[] for _ in range(num_joints)]
    for j, p in enumerate(p_list):
        if p == -1:
            continue
        if p < 0 or p >= num_joints or p == j:
            raise ValueError(f"Invalid parent index {p} for joint {j} (num_joints={num_joints})")
        children[p].append(j)

    level_nodes_py: list[list[int]] = [[root_idx]]
    level_parent_pos_py: list[list[int]] = [[]]
    visited = 1

    while True:
        prev_level = level_nodes_py[-1]
        next_level: list[int] = []
        next_parent_pos: list[int] = []
        for pos_in_prev, node in enumerate(prev_level):
            for c in children[node]:
                next_level.append(c)
                next_parent_pos.append(pos_in_prev)
        if not next_level:
            break
        level_nodes_py.append(next_level)
        level_parent_pos_py.append(next_parent_pos)
        visited += len(next_level)

    if visited != num_joints:
        raise ValueError(
            f"Disconnected or cyclic parent array: visited {visited}/{num_joints} joints from root {root_idx}"
        )

    flat_order = [j for lvl in level_nodes_py for j in lvl]
    inv_perm_py = [0] * num_joints
    for pos, j in enumerate(flat_order):
        inv_perm_py[j] = pos

    level_nodes = tuple(torch.tensor(lvl, dtype=torch.long, device=target_device) for lvl in level_nodes_py)
    level_parent_pos = tuple(
        torch.tensor(pp, dtype=torch.long, device=target_device) for pp in level_parent_pos_py
    )
    inv_perm = torch.tensor(inv_perm_py, dtype=torch.long, device=target_device)

    return FKLevels(
        root_idx=root_idx,
        level_nodes=level_nodes,
        level_parent_pos=level_parent_pos,
        inv_perm=inv_perm,
        num_joints=num_joints,
    )


def _compute_batched_depths(parents_2d: Tensor) -> tuple[Tensor, int]:
    """Compute depth per (b, j) for heterogeneous batched parents (B, J).

    Supports padded joints with parent == -2 (assigned depth -1, skipped).
    """
    p_cpu = parents_2d.detach().cpu().tolist()
    B = len(p_cpu)
    J = len(p_cpu[0]) if B > 0 else 0
    depths = [[-1] * J for _ in range(B)]
    max_depth = 0

    for b in range(B):
        pb = p_cpu[b]
        for j in range(J):
            if pb[j] == -2:
                depths[b][j] = -1
                continue
            d = 0
            curr = j
            seen = 0
            while pb[curr] != -1:
                curr = pb[curr]
                if curr < 0 or curr >= J:
                    raise ValueError(f"Invalid parent index {curr} in batch {b}")
                d += 1
                seen += 1
                if seen > J:
                    raise ValueError(f"Cycle detected in parent array at batch {b}, joint {j}")
            depths[b][j] = d
            if d > max_depth:
                max_depth = d

    return torch.tensor(depths, dtype=torch.long, device=parents_2d.device), max_depth


def _fk_shared_topology(
    local_rotmats: Tensor,
    rest_offsets: Tensor | None,
    levels: FKLevels,
    root_pos: Tensor | None = None,
) -> tuple[Tensor | None, Tensor]:
    """Depth-batched autograd-safe FK for a single topology shared across all batch dims."""
    device = local_rotmats.device
    dtype = local_rotmats.dtype
    if levels.inv_perm.device != device:
        levels = levels.to(device)

    batch_shape = local_rotmats.shape[:-3]
    J = local_rotmats.shape[-3]
    if J != levels.num_joints:
        raise ValueError(f"Joint count mismatch: local_rotmats has {J}, parents has {levels.num_joints}")

    compute_pos = rest_offsets is not None
    if compute_pos:
        offsets_b = torch.broadcast_to(rest_offsets, (*batch_shape, J, 3))
    else:
        offsets_b = None

    # Depth 0 (root)
    nodes_0 = levels.level_nodes[0]
    rot_0 = local_rotmats.index_select(-3, nodes_0)  # (..., 1, 3, 3)
    level_rots: list[Tensor] = [rot_0]

    level_pos: list[Tensor] = []
    if compute_pos:
        if root_pos is None:
            pos_0 = torch.zeros((*batch_shape, 1, 3), dtype=dtype, device=device)
        else:
            pos_0 = torch.broadcast_to(root_pos, (*batch_shape, 3)).to(dtype=dtype).unsqueeze(-2)
        level_pos.append(pos_0)

    # Depth 1..D
    for d in range(1, len(levels.level_nodes)):
        nodes_d = levels.level_nodes[d]
        p_pos_idx = levels.level_parent_pos[d]

        parent_rot = level_rots[d - 1].index_select(-3, p_pos_idx)
        local_rot_d = local_rotmats.index_select(-3, nodes_d)
        rot_d = torch.matmul(parent_rot, local_rot_d)
        level_rots.append(rot_d)

        if compute_pos:
            assert offsets_b is not None
            parent_pos = level_pos[d - 1].index_select(-2, p_pos_idx)
            off_d = offsets_b.index_select(-2, nodes_d)
            pos_d = parent_pos + torch.matmul(parent_rot, off_d.unsqueeze(-1)).squeeze(-1)
            level_pos.append(pos_d)

    all_rots = torch.cat(level_rots, dim=-3)
    world_rots = all_rots.index_select(-3, levels.inv_perm)

    if not compute_pos:
        return None, world_rots

    all_pos = torch.cat(level_pos, dim=-2)
    positions = all_pos.index_select(-2, levels.inv_perm)
    return positions, world_rots


def _fk_batched_topology(
    local_rotmats: Tensor,
    rest_offsets: Tensor | None,
    parents_2d: Tensor,
    root_pos: Tensor | None = None,
) -> tuple[Tensor | None, Tensor]:
    """Out-of-place depth-level FK for heterogeneous per-batch topologies (B, J).

    Expects local_rotmats shape (B, ..., J, 3, 3) where dim 0 is B.
    """
    device = local_rotmats.device
    dtype = local_rotmats.dtype
    parents_2d = parents_2d.to(device=device, dtype=torch.long)
    B, J = parents_2d.shape
    if local_rotmats.shape[0] != B or local_rotmats.shape[-3] != J:
        raise ValueError(
            f"Shape mismatch: local_rotmats {tuple(local_rotmats.shape)} vs parents {(B, J)}"
        )

    batch_shape = local_rotmats.shape[:-3]  # (B, ...)
    mid_dims = len(batch_shape) - 1  # e.g., 1 when (B, T)

    depths, max_depth = _compute_batched_depths(parents_2d)  # (B, J)
    view_shape = (B,) + (1,) * mid_dims + (J,)
    depths_exp = depths.view(view_shape)
    parent_clamped = parents_2d.clamp(min=0).view(view_shape)

    compute_pos = rest_offsets is not None
    if compute_pos:
        offsets_b = torch.broadcast_to(rest_offsets, (*batch_shape, J, 3))
    else:
        offsets_b = None

    # Initialize identity rotations and root/zero positions (out-of-place updates each depth)
    eye = torch.eye(3, dtype=dtype, device=device).view((1,) * (len(batch_shape) + 1) + (3, 3))
    cur_rot = eye.expand(*batch_shape, J, 3, 3)

    is_root = (depths_exp == 0).unsqueeze(-1).unsqueeze(-1)
    cur_rot = torch.where(is_root, local_rotmats, cur_rot)

    if compute_pos:
        cur_pos = torch.zeros((*batch_shape, J, 3), dtype=dtype, device=device)
        if root_pos is not None:
            rpos = torch.broadcast_to(root_pos, (*batch_shape, 3)).to(dtype=dtype).unsqueeze(-2)
            cur_pos = torch.where((depths_exp == 0).unsqueeze(-1), rpos, cur_pos)
    else:
        cur_pos = None

    rot_gather_idx = parent_clamped.unsqueeze(-1).unsqueeze(-1).expand(*batch_shape, J, 3, 3)
    pos_gather_idx = parent_clamped.unsqueeze(-1).expand(*batch_shape, J, 3)

    for d in range(1, max_depth + 1):
        mask_j = depths_exp == d
        p_rot = torch.gather(cur_rot, dim=-3, index=rot_gather_idx)
        cand_rot = torch.matmul(p_rot, local_rotmats)
        cur_rot = torch.where(mask_j.unsqueeze(-1).unsqueeze(-1), cand_rot, cur_rot)

        if compute_pos:
            assert cur_pos is not None and offsets_b is not None
            p_pos = torch.gather(cur_pos, dim=-2, index=pos_gather_idx)
            cand_pos = p_pos + torch.matmul(p_rot, offsets_b.unsqueeze(-1)).squeeze(-1)
            cur_pos = torch.where(mask_j.unsqueeze(-1), cand_pos, cur_pos)

    return cur_pos, cur_rot


def accumulate_rotations(
    local_rotmats: Tensor,
    parents: Sequence[int] | Tensor | FKLevels,
) -> Tensor:
    """Accumulate parent-local rotation matrices (..., J, 3, 3) into root-space rotations."""
    if isinstance(parents, FKLevels):
        _, world_rots = _fk_shared_topology(local_rotmats, None, parents, None)
        return world_rots
    if isinstance(parents, Tensor) and parents.ndim == 2:
        _, world_rots = _fk_batched_topology(local_rotmats, None, parents, None)
        return world_rots
    levels = compute_fk_levels(parents, device=local_rotmats.device)
    _, world_rots = _fk_shared_topology(local_rotmats, None, levels, None)
    return world_rots


def forward_kinematics_rotmat(
    local_rotmats: Tensor,
    rest_offsets: Tensor,
    parents: Sequence[int] | Tensor | FKLevels,
    root_pos: Tensor | None = None,
    return_rotmats: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """Batched differentiable FK from parent-local 3x3 rotation matrices + rest offsets.

    Args:
        local_rotmats: Parent-local rotations of shape (..., J, 3, 3).
            At the root joint, this is the root's orientation in the normalized frame.
        rest_offsets: Bone rest offsets in parent's local frame, broadcastable to (..., J, 3).
            For non-root joint j with parent p: p_j = p_p + R_p @ rest_offsets[j].
        parents: Parent index array of shape (J,) (or precomputed FKLevels) for a shared
            topology, or (B, J) for heterogeneous per-batch topologies (with -1 for root
            and optional -2 for padded joints).
        root_pos: Optional root world translation broadcastable to (..., 3). When None,
            returns root-relative 3D positions with root at (0, 0, 0).
        return_rotmats: If True, returns (positions, world_rotmats).

    Returns:
        positions of shape (..., J, 3), or (positions, world_rotmats) if return_rotmats=True.
    """
    if local_rotmats.shape[-2:] != (3, 3):
        raise ValueError(f"Expected local_rotmats (..., J, 3, 3), got {tuple(local_rotmats.shape)}")
    if rest_offsets.shape[-1] != 3:
        raise ValueError(f"Expected rest_offsets (..., J, 3), got {tuple(rest_offsets.shape)}")

    rest_offsets = rest_offsets.to(device=local_rotmats.device, dtype=local_rotmats.dtype)

    # Keep FP32/FP64 kinematic chain matmuls out of BF16/FP16 autocast downcasting
    # so chained limb rotations never lose precision; native BF16/FP16 inputs still run natively.
    disable_amp = local_rotmats.dtype in (torch.float32, torch.float64) and local_rotmats.device.type in (
        "cuda",
        "cpu",
    )
    ctx = (
        torch.amp.autocast(device_type=local_rotmats.device.type, enabled=False)
        if disable_amp
        else nullcontext()
    )
    with ctx:
        if isinstance(parents, FKLevels):
            positions, world_rots = _fk_shared_topology(local_rotmats, rest_offsets, parents, root_pos)
        elif isinstance(parents, Tensor) and parents.ndim == 2:
            positions, world_rots = _fk_batched_topology(local_rotmats, rest_offsets, parents, root_pos)
        else:
            levels = compute_fk_levels(parents, device=local_rotmats.device)
            positions, world_rots = _fk_shared_topology(local_rotmats, rest_offsets, levels, root_pos)

    assert positions is not None
    if return_rotmats:
        return positions, world_rots
    return positions


def forward_kinematics(
    local_rot_6d: Tensor,
    rest_offsets: Tensor,
    parents: Sequence[int] | Tensor | FKLevels,
    root_pos: Tensor | None = None,
    return_rotmats: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """Batched differentiable FK from parent-local 6D rotations + rest offsets.

    Args:
        local_rot_6d: Parent-local 6D rotations of shape (..., J, 6).
        rest_offsets: Bone rest offsets in parent's local frame, broadcastable to (..., J, 3).
        parents: Parent index array of shape (J,) (or FKLevels) or (B, J).
        root_pos: Optional root world translation (..., 3); defaults to zero (root-relative).
        return_rotmats: If True, also returns accumulated root-space rotation matrices (..., J, 3, 3).

    Returns:
        Root-relative 3D joint positions of shape (..., J, 3), or (positions, world_rotmats).
    """
    if local_rot_6d.shape[-1] != 6:
        raise ValueError(f"Expected local_rot_6d (..., J, 6), got {tuple(local_rot_6d.shape)}")
    local_rotmats = rot6d_to_rotmat(local_rot_6d)
    return forward_kinematics_rotmat(
        local_rotmats=local_rotmats,
        rest_offsets=rest_offsets,
        parents=parents,
        root_pos=root_pos,
        return_rotmats=return_rotmats,
    )
