"""Milestone 1 verification tests: canonicalization, differentiable FK, chain partitioning, and packing.

Runs on both CPU and CUDA (RTX 3070 Ti) per AGENTS.md Hard Engineering Rules.
"""

from __future__ import annotations

import json
import struct
import tarfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import Tensor

from scripts.pack_uniml3d import pack_directory
from src.fk import (
    accumulate_rotations,
    forward_kinematics,
    forward_kinematics_rotmat,
    quat_to_rotmat,
    rot6d_to_rotmat,
    rotmat_to_quat,
    rotmat_to_rot6d,
)
from src.rig_io import (
    build_canonical_bone_frames,
    build_rig_topology,
    canonical_6d_to_dcc_root_rot,
    canonical_6d_to_local_rot,
    compute_geodesic_distances,
    dcc_local_to_rest_delta,
    dcc_root_rot_to_canonical_6d,
    denormalize_positions,
    infer_facing_vector,
    local_rot_to_canonical_6d,
    partition_kinematic_chains,
    rest_delta_to_dcc_local,
)

MAX_POS_ERR_METERS = 5e-4  # 0.5 mm strict threshold from Milestone 1 spec


# ---------------------------------------------------------------------------
# Synthetic rig generators (metric meters, arbitrary DCC bone rest orientations)
# ---------------------------------------------------------------------------


@dataclass
class SyntheticRig:
    name: str
    parents: list[int]
    rest_pos_m: Tensor  # (J, 3) float32 in meters, Y-up +Z-forward
    rest_rot_dcc: Tensor  # (J, 3, 3) float32 arbitrary DCC rest bone frames
    joint_names: list[str]
    orig_joint_indices: list[int] | None = None  # mapping from base rig for twist-subdivided


def _random_so3(shape: tuple[int, ...], seed: int, dtype: torch.dtype = torch.float32) -> Tensor:
    """Sample deterministic proper SO(3) rotation matrices via random unit quaternions."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    q = torch.randn((*shape, 4), generator=gen, dtype=torch.float64)
    q = q / torch.linalg.vector_norm(q, dim=-1, keepdim=True)
    return quat_to_rotmat(q, order="wxyz").to(dtype)


def _axis_angle_rotmat(axis: Tensor, angle: Tensor) -> Tensor:
    """Rodrigues formula for batched axis-angle -> (..., 3, 3)."""
    axis = axis / torch.linalg.vector_norm(axis, dim=-1, keepdim=True).clamp(min=1e-8)
    x, y, z = axis.unbind(dim=-1)
    zero = torch.zeros_like(x)
    K = torch.stack(
        [
            torch.stack([zero, -z, y], dim=-1),
            torch.stack([z, zero, -x], dim=-1),
            torch.stack([-y, x, zero], dim=-1),
        ],
        dim=-2,
    )
    eye = torch.eye(3, dtype=axis.dtype, device=axis.device).expand_as(K)
    s = torch.sin(angle).unsqueeze(-1).unsqueeze(-1)
    c = torch.cos(angle).unsqueeze(-1).unsqueeze(-1)
    return eye + s * K + (1.0 - c) * torch.matmul(K, K)


def make_humanoid_rig(seed: int = 101) -> SyntheticRig:
    """Generate a ~1.76 m humanoid rig (23 joints) with arbitrary DCC rest bone orientations."""
    joints: list[tuple[str, int, tuple[float, float, float]]] = [
        ("pelvis", -1, (0.00, 0.95, 0.00)),       # 0
        ("spine1", 0, (0.00, 1.10, 0.01)),        # 1
        ("spine2", 1, (0.00, 1.26, 0.00)),        # 2
        ("chest", 2, (0.00, 1.42, -0.01)),        # 3
        ("neck", 3, (0.00, 1.54, 0.00)),          # 4
        ("head", 4, (0.00, 1.66, 0.02)),          # 5
        ("head_tip", 5, (0.00, 1.76, 0.02)),      # 6
        ("l_clavicle", 3, (0.08, 1.44, 0.00)),    # 7
        ("l_shoulder", 7, (0.19, 1.43, 0.00)),    # 8
        ("l_elbow", 8, (0.47, 1.43, -0.02)),      # 9
        ("l_wrist", 9, (0.72, 1.43, 0.00)),       # 10
        ("l_hand_tip", 10, (0.84, 1.43, 0.00)),   # 11
        ("r_clavicle", 3, (-0.08, 1.44, 0.00)),   # 12
        ("r_shoulder", 12, (-0.19, 1.43, 0.00)),  # 13
        ("r_elbow", 13, (-0.47, 1.43, -0.02)),    # 14
        ("r_wrist", 14, (-0.72, 1.43, 0.00)),     # 15
        ("r_hand_tip", 15, (-0.84, 1.43, 0.00)),  # 16
        ("l_hip", 0, (0.10, 0.91, 0.00)),         # 17
        ("l_knee", 17, (0.10, 0.49, 0.02)),       # 18
        ("l_ankle", 18, (0.10, 0.08, 0.00)),      # 19
        ("l_toe", 19, (0.10, 0.02, 0.16)),        # 20
        ("r_hip", 0, (-0.10, 0.91, 0.00)),        # 21
        ("r_knee", 21, (-0.10, 0.49, 0.02)),      # 22
        ("r_ankle", 22, (-0.10, 0.08, 0.00)),     # 23
        ("r_toe", 23, (-0.10, 0.02, 0.16)),       # 24
    ]
    names = [j[0] for j in joints]
    parents = [j[1] for j in joints]
    rest_pos = torch.tensor([j[2] for j in joints], dtype=torch.float32)
    rest_rot = _random_so3((len(joints),), seed=seed)
    return SyntheticRig("humanoid", parents, rest_pos, rest_rot, names)


def make_quadruped_rig(seed: int = 202) -> SyntheticRig:
    """Generate a ~1.25 m long, ~0.95 m tall quadruped rig (29 joints) with arbitrary DCC frames."""
    joints: list[tuple[str, int, tuple[float, float, float]]] = [
        ("pelvis", -1, (0.00, 0.72, -0.35)),       # 0
        ("lumbar", 0, (0.00, 0.75, -0.10)),        # 1
        ("thorax", 1, (0.00, 0.76, 0.15)),         # 2
        ("chest", 2, (0.00, 0.74, 0.38)),          # 3
        ("neck1", 3, (0.00, 0.84, 0.52)),          # 4
        ("neck2", 4, (0.00, 0.93, 0.63)),          # 5
        ("head", 5, (0.00, 0.96, 0.76)),           # 6
        ("snout", 6, (0.00, 0.91, 0.90)),          # 7
        ("tail1", 0, (0.00, 0.70, -0.52)),         # 8
        ("tail2", 8, (0.00, 0.65, -0.68)),         # 9
        ("tail3", 9, (0.00, 0.58, -0.82)),         # 10
        ("tail4", 10, (0.00, 0.52, -0.94)),        # 11
        ("fl_scapula", 3, (0.12, 0.70, 0.36)),     # 12
        ("fl_shoulder", 12, (0.14, 0.54, 0.38)),   # 13
        ("fl_elbow", 13, (0.14, 0.34, 0.34)),      # 14
        ("fl_wrist", 14, (0.14, 0.14, 0.37)),      # 15
        ("fl_paw", 15, (0.14, 0.02, 0.44)),        # 16
        ("fr_scapula", 3, (-0.12, 0.70, 0.36)),    # 17
        ("fr_shoulder", 17, (-0.14, 0.54, 0.38)),  # 18
        ("fr_elbow", 18, (-0.14, 0.34, 0.34)),     # 19
        ("fr_wrist", 19, (-0.14, 0.14, 0.37)),     # 20
        ("fr_paw", 20, (-0.14, 0.02, 0.44)),       # 21
        ("rl_hip", 0, (0.13, 0.66, -0.36)),        # 22
        ("rl_knee", 22, (0.14, 0.44, -0.28)),      # 23
        ("rl_hock", 23, (0.14, 0.24, -0.40)),      # 24
        ("rl_paw", 24, (0.14, 0.02, -0.34)),       # 25
        ("rr_hip", 0, (-0.13, 0.66, -0.36)),       # 26
        ("rr_knee", 26, (-0.14, 0.44, -0.28)),     # 27
        ("rr_hock", 27, (-0.14, 0.24, -0.40)),     # 28
        ("rr_paw", 28, (-0.14, 0.02, -0.34)),      # 29
    ]
    names = [j[0] for j in joints]
    parents = [j[1] for j in joints]
    rest_pos = torch.tensor([j[2] for j in joints], dtype=torch.float32)
    rest_rot = _random_so3((len(joints),), seed=seed)
    return SyntheticRig("quadruped", parents, rest_pos, rest_rot, names)


def make_twist_subdivided_humanoid(
    base: SyntheticRig | None = None,
    subdivisions_per_limb_bone: int = 2,
    seed: int = 303,
) -> SyntheticRig:
    """Subdivide limb bones of the humanoid rig with collinear twist bones.

    Each subdivided bone (p -> c) becomes p -> twist_1 -> ... -> twist_k -> c along the
    exact same 3D line segment, with arbitrary twisted DCC rest frames on each twist bone.
    """
    if base is None:
        base = make_humanoid_rig(seed=101)

    name_to_idx = {n: i for i, n in enumerate(base.joint_names)}
    # Limb segments to subdivide: (parent_name, child_name)
    subdivide_edges = {
        (name_to_idx["l_shoulder"], name_to_idx["l_elbow"]),
        (name_to_idx["l_elbow"], name_to_idx["l_wrist"]),
        (name_to_idx["r_shoulder"], name_to_idx["r_elbow"]),
        (name_to_idx["r_elbow"], name_to_idx["r_wrist"]),
        (name_to_idx["l_hip"], name_to_idx["l_knee"]),
        (name_to_idx["l_knee"], name_to_idx["l_ankle"]),
        (name_to_idx["r_hip"], name_to_idx["r_knee"]),
        (name_to_idx["r_knee"], name_to_idx["r_ankle"]),
    }

    parents = list(base.parents)
    positions = [base.rest_pos_m[i].clone() for i in range(len(base.parents))]
    names = list(base.joint_names)
    orig_indices = list(range(len(base.parents)))

    for p_idx, c_idx in sorted(subdivide_edges):
        p_pos = base.rest_pos_m[p_idx]
        c_pos = base.rest_pos_m[c_idx]
        prev = p_idx
        for k in range(1, subdivisions_per_limb_bone + 1):
            frac = k / (subdivisions_per_limb_bone + 1)
            new_idx = len(parents)
            parents.append(prev)
            positions.append((1.0 - frac) * p_pos + frac * c_pos)
            names.append(f"{base.joint_names[p_idx]}_twist_{k}")
            prev = new_idx
        # Re-parent original child to the last twist bone
        parents[c_idx] = prev

    rest_pos = torch.stack(positions, dim=0)
    rest_rot = _random_so3((len(parents),), seed=seed)
    return SyntheticRig(
        name="twist_subdivided_humanoid",
        parents=parents,
        rest_pos_m=rest_pos,
        rest_rot_dcc=rest_rot,
        joint_names=names,
        orig_joint_indices=orig_indices,
    )


def _sample_animated_dcc_motion(
    rig: SyntheticRig,
    batch_size: int = 4,
    num_frames: int = 24,
    seed: int = 777,
    device: torch.device | str = "cpu",
) -> tuple[Tensor, Tensor, Tensor]:
    """Generate smooth animated DCC local rotations, root translation, and ground-truth metric positions.

    Returns:
        (local_rot_dcc: (B, T, J, 3, 3), root_pos_m: (B, T, 3), gt_pos_m: (B, T, J, 3))
    """
    J = len(rig.parents)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    # Smooth sinusoidal + large-angle joint deltas M_dcc(t) around random axes
    axes = torch.randn((batch_size, 1, J, 3), generator=gen)
    freqs = torch.rand((batch_size, 1, J), generator=gen) * 2.5 + 0.5
    phases = torch.rand((batch_size, 1, J), generator=gen) * 2.0 * torch.pi
    amps = torch.rand((batch_size, 1, J), generator=gen) * 1.4  # up to ~80 deg per joint
    t_grid = torch.linspace(0.0, 2.0, num_frames).view(1, num_frames, 1)
    angles = amps * torch.sin(freqs * t_grid + phases)

    M_dcc = _axis_angle_rotmat(axes.expand(batch_size, num_frames, J, 3), angles)
    # Apply arbitrary full-SO(3) root orientation offset per batch item
    root_spin = _random_so3((batch_size, num_frames), seed=seed + 1)
    M_dcc[:, :, 0] = root_spin

    # Convert rest-relative deltas to absolute DCC parent-local rotations L_dcc
    L_dcc = rest_delta_to_dcc_local(M_dcc, rig.rest_rot_dcc, rig.parents)

    # Root world trajectory in meters
    root_vel = torch.randn((batch_size, 1, 3), generator=gen) * 0.6
    root_pos_m = rig.rest_pos_m[0].view(1, 1, 3) + root_vel * t_grid

    # Ground-truth metric FK computed directly in DCC rest offsets (float64 reference)
    p_tensor = torch.tensor(rig.parents, dtype=torch.long)
    p_clamped = p_tensor.clamp(min=0)
    delta_rest = rig.rest_pos_m.double() - rig.rest_pos_m.double()[p_clamped]
    delta_rest[0] = 0.0
    R_dcc_p = rig.rest_rot_dcc.double()[p_clamped]
    offsets_dcc_m = torch.matmul(R_dcc_p.transpose(-1, -2), delta_rest.unsqueeze(-1)).squeeze(-1)
    offsets_dcc_m[0] = 0.0

    gt_pos_m = forward_kinematics_rotmat(
        L_dcc.double(), offsets_dcc_m, p_tensor, root_pos=root_pos_m.double()
    ).float()

    return L_dcc.to(device), root_pos_m.to(device), gt_pos_m.to(device)


# ---------------------------------------------------------------------------
# Parametrized devices (CPU + RTX 3070 Ti CUDA) and rigs
# ---------------------------------------------------------------------------


def _test_devices() -> list[str]:
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
    return devices


ALL_RIGS = [
    make_humanoid_rig(seed=101),
    make_quadruped_rig(seed=202),
    make_twist_subdivided_humanoid(seed=303),
]


@pytest.mark.parametrize("device", _test_devices())
@pytest.mark.parametrize("rig", ALL_RIGS, ids=lambda r: r.name)
def test_full_canonicalization_and_fk_roundtrip(rig: SyntheticRig, device: str) -> None:
    """Full forward + inverse canonicalization + PyTorch FK roundtrip < 0.5 mm & exact bone lengths."""
    L_dcc_gt, root_pos_m, gt_pos_m = _sample_animated_dcc_motion(
        rig, batch_size=4, num_frames=24, seed=777, device=device
    )

    # Build normalized canonical rig topology (D_topo normalization + Q_dcc + chains)
    topo = build_rig_topology(
        rest_pos_world=rig.rest_pos_m.to(device),
        parents=rig.parents,
        rest_rot_world=rig.rest_rot_dcc.to(device),
        joint_names=rig.joint_names,
    )

    # Check geodesic diameter D_topo normalization
    assert topo.d_topo > 1.0, "Expected metric geodesic diameter > 1 m"
    assert abs(float(topo.dist_geo.max().item()) - 1.0) < 1e-5
    assert torch.allclose(topo.rest_pos[topo.root_idx], torch.zeros(3, device=device), atol=1e-6)

    # Check +Y axis of R_canon_rest points along every non-branching bone
    children_count = [0] * topo.num_joints
    for j, p in enumerate(rig.parents):
        if p >= 0:
            children_count[p] += 1
    for j, p in enumerate(rig.parents):
        if p >= 0 and children_count[p] == 1:
            bone_dir = topo.rest_pos[j] - topo.rest_pos[p]
            bone_dir = bone_dir / torch.linalg.vector_norm(bone_dir)
            y_axis = topo.R_canon_rest[p, :, 1]
            assert float(torch.dot(bone_dir, y_axis).item()) > 1.0 - 1e-5

    # Forward canonicalization: DCC parent-local rotations -> canonical root-space 6D
    R_canon_6d = local_rot_to_canonical_6d(L_dcc_gt, topo.fk_levels, Q_dcc=topo.Q_dcc)
    assert R_canon_6d.shape == (4, 24, topo.num_joints, 6)

    # Inverse canonicalization Path A: recover DCC parent-local 6D via Q_dcc -> PyTorch FK
    L_dcc_rec_6d = canonical_6d_to_local_rot(
        R_canon_6d, topo.parents, Q_dcc=topo.Q_dcc, return_6d=True
    )
    p_root_dcc_norm = forward_kinematics(L_dcc_rec_6d, topo.offsets_dcc, topo.fk_levels)
    p_world_dcc_m = denormalize_positions(p_root_dcc_norm, topo.d_topo, topo.R_align) + root_pos_m.unsqueeze(-2)

    # Inverse canonicalization Path B: recover canonical parent-local 6D -> PyTorch FK
    L_canon_rec_6d = canonical_6d_to_local_rot(
        R_canon_6d, topo.parents, Q_dcc=None, return_6d=True
    )
    p_root_canon_norm = forward_kinematics(L_canon_rec_6d, topo.offsets_canon, topo.fk_levels)
    p_world_canon_m = denormalize_positions(p_root_canon_norm, topo.d_topo, topo.R_align) + root_pos_m.unsqueeze(-2)

    # Assert max joint position error < 0.5 mm (5e-4 m) for BOTH paths
    err_dcc_m = torch.linalg.vector_norm(p_world_dcc_m - gt_pos_m, dim=-1).max().item()
    err_canon_m = torch.linalg.vector_norm(p_world_canon_m - gt_pos_m, dim=-1).max().item()
    assert err_dcc_m < MAX_POS_ERR_METERS, (
        f"{rig.name} ({device}) DCC FK error {err_dcc_m * 1000:.4f} mm >= 0.5 mm"
    )
    assert err_canon_m < MAX_POS_ERR_METERS, (
        f"{rig.name} ({device}) Canonical FK error {err_canon_m * 1000:.4f} mm >= 0.5 mm"
    )

    # Assert exact bone-length invariance across all (B, T, J)
    p_t = topo.parents
    non_root = p_t >= 0
    parent_idx = p_t[non_root]
    rest_lens_m = torch.linalg.vector_norm(
        rig.rest_pos_m.to(device)[non_root] - rig.rest_pos_m.to(device)[parent_idx], dim=-1
    )
    for label, pos_m in (("dcc_fk", p_world_dcc_m), ("canon_fk", p_world_canon_m)):
        anim_lens_m = torch.linalg.vector_norm(
            pos_m[..., non_root, :] - pos_m[..., parent_idx, :], dim=-1
        )
        max_len_err = (anim_lens_m - rest_lens_m.view(1, 1, -1)).abs().max().item()
        assert max_len_err < 1e-5, (
            f"{rig.name} ({device}, {label}) bone-length drift {max_len_err * 1000:.6f} mm"
        )

    # Verify closed-form DCC local rotation matrix recovery & rest-delta roundtrip
    L_dcc_rec_mat = canonical_6d_to_local_rot(R_canon_6d, topo.parents, Q_dcc=topo.Q_dcc)
    rot_err = (L_dcc_rec_mat - L_dcc_gt).abs().max().item()
    assert rot_err < 1e-4, f"{rig.name} ({device}) DCC local rotation recovery error {rot_err}"
    M_rec = dcc_local_to_rest_delta(L_dcc_rec_mat, topo.R_dcc_rest, topo.parents)
    L_back = rest_delta_to_dcc_local(M_rec, topo.R_dcc_rest, topo.parents)
    assert (L_back - L_dcc_gt).abs().max().item() < 1e-4


@pytest.mark.parametrize("rig", ALL_RIGS, ids=lambda r: r.name)
def test_world_alignment_z_up_and_arbitrary_yaw(rig: SyntheticRig) -> None:
    """Rigs authored in Z-up with arbitrary yaw + world translation roundtrip < 0.5 mm."""
    # Rotate Y-up +Z-forward rig into Blender-style Z-up + rotated yaw + large offset
    yaw = torch.tensor(1.13)
    cy, sy = torch.cos(yaw), torch.sin(yaw)
    R_yaw = torch.tensor([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=torch.float32)
    # Map Y-up -> Z-up: (x, y, z) -> (x, -z, y)
    R_y_to_z = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=torch.float32)
    R_world = R_y_to_z @ R_yaw
    t_world = torch.tensor([12.34, -5.67, 8.91], dtype=torch.float32)

    rest_pos_zup = (rig.rest_pos_m @ R_world.T) + t_world
    rest_rot_zup = torch.matmul(R_world.unsqueeze(0), rig.rest_rot_dcc)
    up_src = R_world @ torch.tensor([0.0, 1.0, 0.0])
    fwd_src = R_world @ torch.tensor([0.0, 0.0, 1.0])

    # Verify facing pair helper on humanoid
    if rig.name == "humanoid":
        l_sh = rig.joint_names.index("l_shoulder")
        r_sh = rig.joint_names.index("r_shoulder")
        inferred_fwd = infer_facing_vector(rest_pos_zup, l_sh, r_sh, up_axis=up_src)
        assert torch.allclose(inferred_fwd, fwd_src, atol=1e-5)

    topo = build_rig_topology(
        rest_pos_world=rest_pos_zup,
        parents=rig.parents,
        rest_rot_world=rest_rot_zup,
        up_axis=up_src,
        forward_vec=fwd_src,
    )

    # Compare normalized rest pose against directly normalized Y-up rig
    topo_ref = build_rig_topology(
        rest_pos_world=rig.rest_pos_m,
        parents=rig.parents,
        rest_rot_world=rig.rest_rot_dcc,
    )
    assert abs(topo.d_topo - topo_ref.d_topo) < 1e-5
    assert torch.allclose(topo.rest_pos, topo_ref.rest_pos, atol=1e-5)

    # Animate in Z-up world, canonicalize, run FK, and denormalize back to Z-up world
    L_dcc_gt, root_pos_m, gt_pos_m = _sample_animated_dcc_motion(rig, batch_size=2, num_frames=12)
    # Only root orientation changes by R_world; non-root parent-local rotations are rigid invariants!
    L_dcc_zup = L_dcc_gt.clone()
    L_dcc_zup[:, :, 0] = torch.matmul(R_world, L_dcc_gt[:, :, 0])
    root_pos_zup = (root_pos_m @ R_world.T) + t_world
    gt_pos_zup = (gt_pos_m @ R_world.T) + t_world

    R_dcc_world = accumulate_rotations(L_dcc_zup, topo.fk_levels)
    R_dcc_aligned = torch.matmul(topo.R_align, R_dcc_world)
    R_canon_6d = dcc_root_rot_to_canonical_6d(R_dcc_aligned, topo.Q_dcc)

    L_dcc_aligned_6d = canonical_6d_to_local_rot(
        R_canon_6d, topo.parents, Q_dcc=topo.Q_dcc, return_6d=True
    )
    p_root_norm = forward_kinematics(L_dcc_aligned_6d, topo.offsets_dcc, topo.fk_levels)
    p_rec_zup = denormalize_positions(p_root_norm, topo.d_topo, topo.R_align) + root_pos_zup.unsqueeze(-2)

    max_err_m = torch.linalg.vector_norm(p_rec_zup - gt_pos_zup, dim=-1).max().item()
    assert max_err_m < MAX_POS_ERR_METERS, f"Z-up roundtrip error {max_err_m * 1000:.4f} mm >= 0.5 mm"


@pytest.mark.parametrize("rig", ALL_RIGS, ids=lambda r: r.name)
def test_dcc_bone_axis_invariance(rig: SyntheticRig) -> None:
    """Two rigs with identical geometry/motion but completely different DCC bone rolls produce identical R_canon_6d."""
    L_dcc_a, _, _ = _sample_animated_dcc_motion(rig, batch_size=2, num_frames=10, seed=555)
    R_dcc_world_a = accumulate_rotations(L_dcc_a, rig.parents)

    # Physical world delta W_j(t) = R_dcc_a(t) @ R_dcc_rest_a^T
    W_phys = torch.matmul(R_dcc_world_a, rig.rest_rot_dcc.transpose(-1, -2))

    # Author a second rig with completely independent random DCC rest bone orientations
    rest_rot_b = _random_so3((len(rig.parents),), seed=9999)
    R_dcc_world_b = torch.matmul(W_phys, rest_rot_b)

    topo_a = build_rig_topology(rig.rest_pos_m, rig.parents, rest_rot_world=rig.rest_rot_dcc)
    topo_b = build_rig_topology(rig.rest_pos_m, rig.parents, rest_rot_world=rest_rot_b)

    R_canon_6d_a = dcc_root_rot_to_canonical_6d(R_dcc_world_a, topo_a.Q_dcc)
    R_canon_6d_b = dcc_root_rot_to_canonical_6d(R_dcc_world_b, topo_b.Q_dcc)

    max_diff = (R_canon_6d_a - R_canon_6d_b).abs().max().item()
    assert max_diff < 1e-5, f"DCC axis invariance broken for {rig.name}: max diff {max_diff}"

    # Recovering each rig's own DCC orientations back matches exactly
    R_dcc_rec_b = canonical_6d_to_dcc_root_rot(R_canon_6d_a, topo_b.Q_dcc)
    assert (R_dcc_rec_b - R_dcc_world_b).abs().max().item() < 1e-5


def test_twist_bone_subdivision_invariance() -> None:
    """Geodesic diameter D_topo, pairwise geodesic distances, chain count, and chain_u are invariant to twist subdivision."""
    base = make_humanoid_rig(seed=101)
    sub = make_twist_subdivided_humanoid(base=base, subdivisions_per_limb_bone=3, seed=303)
    assert sub.orig_joint_indices is not None
    orig = sub.orig_joint_indices

    topo_base = build_rig_topology(base.rest_pos_m, base.parents, rest_rot_world=base.rest_rot_dcc)
    topo_sub = build_rig_topology(sub.rest_pos_m, sub.parents, rest_rot_world=sub.rest_rot_dcc)

    # 1. Exact geodesic diameter D_topo invariance (never height, never hop count!)
    assert abs(topo_base.d_topo - topo_sub.d_topo) < 1e-6

    # 2. Exact pairwise geodesic distances between all original joints
    sub_geo_orig = topo_sub.dist_geo[orig][:, orig]
    assert torch.allclose(topo_base.dist_geo, sub_geo_orig, atol=1e-6)

    # 3. Exact same number of deterministic degree-2 kinematic chains
    assert topo_base.num_chains == topo_sub.num_chains

    # 4. Exact same geodesic chain_u at every original joint
    assert torch.allclose(topo_base.chain_u, topo_sub.chain_u[orig], atol=1e-6)


def test_deterministic_chain_partitioning_edge_cases() -> None:
    """Verify strict partitioning, determinism, and edge cases (single joint, snake, humanoid, quadruped)."""
    # Single joint
    p1 = partition_kinematic_chains([-1])
    assert p1.chains == ((0,),)
    assert p1.chain_ids.tolist() == [0]
    assert p1.chain_u.tolist() == [0.0]
    assert p1.is_root.tolist() == [1.0]
    assert p1.is_leaf.tolist() == [1.0]

    # Single-chain serpentine rig (root has 1 child -> entire snake is 1 chain)
    snake_parents = [-1, 0, 1, 2, 3]
    snake_pos = torch.tensor(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.1], [0.0, 0.0, 0.3], [0.0, 0.0, 0.6], [0.0, 0.0, 1.0]]
    )
    ps = partition_kinematic_chains(snake_parents, rest_pos=snake_pos)
    assert ps.chains == ((0, 1, 2, 3, 4),)
    assert torch.allclose(ps.chain_u, torch.tensor([0.0, 0.1, 0.3, 0.6, 1.0]), atol=1e-6)

    # Humanoid & Quadruped strict partition + determinism
    for rig in ALL_RIGS:
        part_a = partition_kinematic_chains(rig.parents, rest_pos=rig.rest_pos_m)
        part_b = partition_kinematic_chains(rig.parents, rest_pos=rig.rest_pos_m)
        assert part_a.chains == part_b.chains
        assert torch.equal(part_a.chain_ids, part_b.chain_ids)
        assert torch.allclose(part_a.chain_u, part_b.chain_u)

        # Every joint 0..J-1 appears in exactly one chain
        flat = [j for ch in part_a.chains for j in ch]
        assert sorted(flat) == list(range(len(rig.parents)))

        # Every consecutive pair inside a chain is a valid (parent -> child) edge
        for ch in part_a.chains:
            for a, b in zip(ch[:-1], ch[1:]):
                assert rig.parents[b] == a
            # Chain_u is monotonically non-decreasing in [0, 1]
            us = [float(part_a.chain_u[j].item()) for j in ch]
            assert us[0] == 0.0
            if len(ch) > 1:
                assert abs(us[-1] - 1.0) < 1e-6
            assert all(u0 <= u1 + 1e-6 for u0, u1 in zip(us[:-1], us[1:]))


def test_differentiable_fk_gradcheck_and_cuda_backward() -> None:
    """Verify exact analytical gradients via float64 gradcheck and CUDA/BF16 execution on RTX 3070 Ti."""
    rig = make_humanoid_rig(seed=42)
    topo = build_rig_topology(rig.rest_pos_m.double(), rig.parents, rest_rot_world=rig.rest_rot_dcc.double())
    J = topo.num_joints

    # Float64 numerical gradcheck on forward_kinematics w.r.t. local_rot_6d and rest_offsets
    gen = torch.Generator(device="cpu").manual_seed(123)
    local_6d = (
        rotmat_to_rot6d(torch.eye(3, dtype=torch.float64).expand(2, J, 3, 3))
        + 0.15 * torch.randn((2, J, 6), generator=gen, dtype=torch.float64)
    ).requires_grad_(True)
    offsets = topo.offsets_canon.clone().detach().requires_grad_(True)

    assert torch.autograd.gradcheck(
        lambda r6d, off: forward_kinematics(r6d, off, topo.fk_levels),
        (local_6d, offsets),
        eps=1e-6,
        atol=1e-4,
    )

    # End-to-end differentiable pipeline check on CUDA (RTX 3070 Ti)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    topo_d = build_rig_topology(
        rig.rest_pos_m.to(device), rig.parents, rest_rot_world=rig.rest_rot_dcc.to(device)
    )
    R_canon_6d = (
        rotmat_to_rot6d(topo_d.R_canon_rest).unsqueeze(0).unsqueeze(0).expand(2, 8, J, 6).clone()
        + 0.1 * torch.randn((2, 8, J, 6), device=device)
    ).detach().requires_grad_(True)

    L_canon_6d = canonical_6d_to_local_rot(R_canon_6d, topo_d.parents, Q_dcc=None, return_6d=True)
    pos = forward_kinematics(L_canon_6d, topo_d.offsets_canon, topo_d.fk_levels)
    loss = (pos ** 2).mean()
    loss.backward()

    assert R_canon_6d.grad is not None
    assert torch.isfinite(R_canon_6d.grad).all()
    assert R_canon_6d.grad.abs().max().item() > 1e-4

    # BF16 autocast and native BF16 checks on CUDA (matches AGENTS.md BF16 requirement)
    if device == "cuda":
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            pos_amp = forward_kinematics(L_canon_6d.detach(), topo_d.offsets_canon, topo_d.fk_levels)
        assert torch.isfinite(pos_amp).all()
        assert torch.allclose(pos_amp.float(), pos.detach(), atol=5e-3)

        pos_bf16 = forward_kinematics(
            L_canon_6d.detach().to(torch.bfloat16),
            topo_d.offsets_canon.to(torch.bfloat16),
            topo_d.fk_levels,
        )
        assert pos_bf16.dtype == torch.bfloat16
        assert torch.isfinite(pos_bf16).all()


@pytest.mark.parametrize("device", _test_devices())
def test_heterogeneous_batched_fk(device: str) -> None:
    """Verify heterogeneous per-batch parents (B, J) with -2 padding matches per-rig FK exactly."""
    hum = make_humanoid_rig(seed=101)
    quad = make_quadruped_rig(seed=202)
    J_max = max(len(hum.parents), len(quad.parents))
    T = 8

    L_h, _, _ = _sample_animated_dcc_motion(hum, batch_size=1, num_frames=T, seed=11, device=device)
    L_q, _, _ = _sample_animated_dcc_motion(quad, batch_size=1, num_frames=T, seed=22, device=device)
    topo_h = build_rig_topology(hum.rest_pos_m.to(device), hum.parents, hum.rest_rot_dcc.to(device))
    topo_q = build_rig_topology(quad.rest_pos_m.to(device), quad.parents, quad.rest_rot_dcc.to(device))

    ref_h = forward_kinematics(rotmat_to_rot6d(L_h[0]), topo_h.offsets_dcc, topo_h.parents)
    ref_q = forward_kinematics(rotmat_to_rot6d(L_q[0]), topo_q.offsets_dcc, topo_q.parents)

    # Pack into padded batch (B=2, T, J_max)
    parents_b = torch.full((2, J_max), -2, dtype=torch.long, device=device)
    parents_b[0, : len(hum.parents)] = topo_h.parents
    parents_b[1, : len(quad.parents)] = topo_q.parents

    rot6d_b = rotmat_to_rot6d(torch.eye(3, device=device)).view(1, 1, 1, 6).repeat(2, T, J_max, 1)
    rot6d_b[0, :, : len(hum.parents)] = rotmat_to_rot6d(L_h[0])
    rot6d_b[1, :, : len(quad.parents)] = rotmat_to_rot6d(L_q[0])

    off_b = torch.zeros((2, 1, J_max, 3), device=device)
    off_b[0, 0, : len(hum.parents)] = topo_h.offsets_dcc
    off_b[1, 0, : len(quad.parents)] = topo_q.offsets_dcc

    pos_b = forward_kinematics(rot6d_b, off_b, parents_b)
    assert torch.allclose(pos_b[0, :, : len(hum.parents)], ref_h, atol=1e-5)
    assert torch.allclose(pos_b[1, :, : len(quad.parents)], ref_q, atol=1e-5)


def _write_minimal_rigged_glb(path: Path, rig: SyntheticRig, num_frames: int = 16, fps: float = 30.0) -> None:
    """Create a valid binary glTF 2.0 (.glb) file with a skinned skeleton and 30 FPS animation."""
    J = len(rig.parents)
    L_dcc, root_pos_m, _ = _sample_animated_dcc_motion(rig, batch_size=1, num_frames=num_frames, seed=888)
    L_dcc_np = L_dcc[0]  # (T, J, 3, 3)
    root_pos_np = root_pos_m[0].numpy().astype(np.float32)

    # Compute rest local TRS from rig.rest_pos_m & rig.rest_rot_dcc
    p_tensor = torch.tensor(rig.parents, dtype=torch.long)
    p_clamped = p_tensor.clamp(min=0)
    delta_rest = rig.rest_pos_m - rig.rest_pos_m[p_clamped]
    delta_rest[0] = rig.rest_pos_m[0]
    R_p = rig.rest_rot_dcc[p_clamped]
    rest_local_t = torch.matmul(R_p.transpose(-1, -2), delta_rest.unsqueeze(-1)).squeeze(-1)
    rest_local_t[0] = rig.rest_pos_m[0]
    rest_local_R = torch.matmul(R_p.transpose(-1, -2), rig.rest_rot_dcc)
    rest_local_R[0] = rig.rest_rot_dcc[0]
    rest_local_q_xyzw = rotmat_to_quat(rest_local_R, order="xyzw")

    children: list[list[int]] = [[] for _ in range(J)]
    for j, p in enumerate(rig.parents):
        if p >= 0:
            children[p].append(j)

    nodes = []
    for j in range(J):
        node: dict = {
            "name": rig.joint_names[j],
            "translation": [float(x) for x in rest_local_t[j].tolist()],
            "rotation": [float(x) for x in rest_local_q_xyzw[j].tolist()],
        }
        if children[j]:
            node["children"] = children[j]
        nodes.append(node)

    # Pack binary buffer: timestamps + root translations + per-joint xyzw quaternion tracks
    buf = bytearray()
    buffer_views = []
    accessors = []

    def _add_accessor(arr: np.ndarray, acc_type: str) -> int:
        # 4-byte align
        while len(buf) % 4 != 0:
            buf.append(0)
        offset = len(buf)
        raw = arr.astype(np.float32, copy=False).tobytes()
        buf.extend(raw)
        bv_idx = len(buffer_views)
        buffer_views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(raw)})
        acc_idx = len(accessors)
        acc = {
            "bufferView": bv_idx,
            "componentType": 5126,  # FLOAT
            "count": int(arr.shape[0]),
            "type": acc_type,
        }
        if acc_type == "SCALAR":
            acc["min"] = [float(arr.min())]
            acc["max"] = [float(arr.max())]
        accessors.append(acc)
        return acc_idx

    times = (np.arange(num_frames, dtype=np.float32) / float(fps)).astype(np.float32)
    time_acc = _add_accessor(times, "SCALAR")
    root_t_acc = _add_accessor(root_pos_np, "VEC3")

    samplers = [{"input": time_acc, "interpolation": "LINEAR", "output": root_t_acc}]
    channels = [{"sampler": 0, "target": {"node": 0, "path": "translation"}}]

    q_anim_xyzw = rotmat_to_quat(L_dcc_np, order="xyzw").numpy().astype(np.float32)
    for j in range(J):
        q_acc = _add_accessor(q_anim_xyzw[:, j, :], "VEC4")
        s_idx = len(samplers)
        samplers.append({"input": time_acc, "interpolation": "LINEAR", "output": q_acc})
        channels.append({"sampler": s_idx, "target": {"node": j, "path": "rotation"}})

    while len(buf) % 4 != 0:
        buf.append(0)

    gltf = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": nodes,
        "skins": [{"joints": list(range(J)), "skeleton": 0}],
        "animations": [{"name": "walk", "channels": channels, "samplers": samplers}],
        "buffers": [{"byteLength": len(buf)}],
        "bufferViews": buffer_views,
        "accessors": accessors,
    }
    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "

    total_len = 12 + 8 + len(json_bytes) + 8 + len(buf)
    header = struct.pack("<4sII", b"glTF", 2, total_len)
    json_chunk = struct.pack("<II", len(json_bytes), 0x4E4F534A) + json_bytes
    bin_chunk = struct.pack("<II", len(buf), 0x004E4942) + bytes(buf)
    path.write_bytes(header + json_chunk + bin_chunk)


def test_pack_uniml3d_npz_and_glb_end_to_end(tmp_path: Path) -> None:
    """Test packing synthetic UniML3D (.npz + cond.npy at 60 FPS) and generic .glb into float16 30 FPS .pt shards."""
    raw_dir = tmp_path / "raw_dataset"
    motions_dir = raw_dir / "features" / "synthetic_src" / "motions"
    motions_dir.mkdir(parents=True)

    # 1. Write UniML3D Stage 4 style cond.npy + 60 FPS .npz (resamples cleanly to 30 FPS)
    quad = make_quadruped_rig(seed=202)
    L_q, root_q, _ = _sample_animated_dcc_motion(quad, batch_size=1, num_frames=61, seed=404)
    cond = {
        "quad_obj": {
            "parents": np.asarray(quad.parents, dtype=np.int64),
            "rest_pos": quad.rest_pos_m.numpy(),
            "rest_rot": quad.rest_rot_dcc.numpy(),
            "joint_names": quad.joint_names,
        }
    }
    np.save(raw_dir / "features" / "synthetic_src" / "cond.npy", cond)
    np.savez_compressed(
        motions_dir / "quad_obj-trot-001.npz",
        anim_local_rot=rotmat_to_quat(L_q[0], order="wxyz").numpy(),
        root_pos=root_q[0].numpy(),
        fps=np.array(60.0),
    )

    # 2. Write a generic rigged binary .glb (humanoid at 30 FPS)
    hum = make_humanoid_rig(seed=101)
    _write_minimal_rigged_glb(raw_dir / "humanoid_walk.glb", hum, num_frames=16, fps=30.0)

    out_dir = tmp_path / "packed_shards"
    manifest = pack_directory(
        input_dir=raw_dir,
        output_dir=out_dir,
        fmt="auto",
        target_fps=30.0,
        shard_size=10,
        verify_fk=True,
        create_tar=True,
    )

    assert manifest["num_clips"] == 2
    assert manifest["num_shards"] == 1
    assert manifest["num_skipped"] == 0
    assert manifest["fps"] == 30.0
    assert manifest["dtype"] == "float16"

    shard_path = out_dir / "shard_00000.pt"
    assert shard_path.exists()
    shard = torch.load(shard_path, weights_only=False)
    assert shard["fps"] == 30.0
    assert shard["dtype"] == "float16"
    assert len(shard["clips"]) == 2

    by_id = {c["clip_id"]: c for c in shard["clips"]}
    assert "quad_obj-trot-001" in by_id
    assert "humanoid_walk_walk" in by_id

    # 61 frames @ 60 FPS (1.0 s) -> 31 frames @ 30 FPS
    q_clip = by_id["quad_obj-trot-001"]
    assert q_clip["num_frames"] == 31
    assert q_clip["num_joints"] == len(quad.parents)
    # Dynamic trajectories are float16; static per-rig fields are float32 (schema v2)
    assert q_clip["p_root"].dtype == torch.float16
    assert q_clip["R_canon_6d"].dtype == torch.float16
    assert q_clip["v_root"].dtype == torch.float16
    assert q_clip["contact"].dtype == torch.float16
    assert q_clip["rest_pos"].dtype == torch.float32
    assert q_clip["offsets_canon"].dtype == torch.float32
    assert q_clip["Q_dcc"].dtype == torch.float32

    h_clip = by_id["humanoid_walk_walk"]
    assert h_clip["num_frames"] == 16
    assert h_clip["num_joints"] == len(hum.parents)

    # Verify Drive-ready tar archive contains manifest + shard
    tar_path = Path(manifest["tar_path"])
    assert tar_path.exists()
    with tarfile.open(tar_path, "r") as tf:
        names = set(tf.getnames())
    assert {"manifest.json", "shard_00000.pt"} <= names
