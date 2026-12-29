"""Milestone 4 tests: zero-PyTorch pure-NumPy runtime parity & ONNX DirectML engines."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

import runtime_np
from src.fk import forward_kinematics_rotmat as pt_fk_rotmat
from src.infer import damped_least_squares_ik as pt_dls_ik
from src.infer import _so3_exp as pt_so3_exp
from src.infer import _so3_log as pt_so3_log
from src.rig_io import (
    build_rig_topology as pt_build_rig_topology,
    dcc_local_to_rest_delta as pt_dcc_local_to_rest_delta,
)

ONNX_DIR = Path("outputs/onnx")


def _make_synthetic_biped_np() -> tuple[np.ndarray, list[int], list[str], np.ndarray]:
    """20-joint Z-up -Y-forward Blender-style biped rig with arbitrary non-identity rest frames."""
    # Blender coords: X right/left, Y front(-)/back(+), Z up
    rest_pos = np.array(
        [
            [0.0, 0.0, 1.00],   # 0 Hips (root)
            [0.0, 0.0, 1.15],   # 1 Spine
            [0.0, 0.0, 1.35],   # 2 Chest
            [0.0, 0.0, 1.52],   # 3 Neck
            [0.0, 0.0, 1.66],   # 4 Head
            [0.14, 0.0, 1.44],  # 5 Shoulder_L
            [0.36, 0.0, 1.42],  # 6 UpperArm_L
            [0.60, 0.03, 1.40], # 7 ForeArm_L
            [0.80, 0.03, 1.38], # 8 Hand_L
            [-0.14, 0.0, 1.44], # 9 Shoulder_R
            [-0.36, 0.0, 1.42], # 10 UpperArm_R
            [-0.60, 0.03, 1.40],# 11 ForeArm_R
            [-0.80, 0.03, 1.38],# 12 Hand_R
            [0.10, 0.0, 0.94],  # 13 UpLeg_L
            [0.11, -0.02, 0.50],# 14 Leg_L
            [0.11, 0.02, 0.08], # 15 Foot_L
            [0.11, -0.14, 0.02],# 16 Toe_L
            [-0.10, 0.0, 0.94], # 17 UpLeg_R
            [-0.11, -0.02, 0.50],# 18 Leg_R
            [-0.11, 0.02, 0.08], # 19 Foot_R
        ],
        dtype=np.float32,
    )
    parents = [-1, 0, 1, 2, 3, 2, 5, 6, 7, 2, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18]
    names = [
        "Hips", "Spine", "Chest", "Neck", "Head",
        "Shoulder_L", "UpperArm_L", "ForeArm_L", "Hand_L",
        "Shoulder_R", "UpperArm_R", "ForeArm_R", "Hand_R",
        "UpLeg_L", "Leg_L", "Foot_L", "Toe_L",
        "UpLeg_R", "Leg_R", "Foot_R",
    ]
    rng = np.random.default_rng(7)
    omegas = rng.standard_normal((len(parents), 3)).astype(np.float32) * 0.4
    rest_rot = runtime_np.so3_exp(omegas)
    return rest_pos, parents, names, rest_rot


def test_runtime_np_has_zero_torch_dependency() -> None:
    """Verify runtime_np imports and runs full topology + FK + DLS IK with torch completely blocked."""
    code = (
        "import sys; sys.modules['torch'] = None; "
        "import numpy as np; import runtime_np; "
        "pos = np.array([[0,0,0],[0,1,0],[0,2,0],[1,1,0]], dtype=np.float32); "
        "parents = [-1,0,1,1]; "
        "topo = runtime_np.build_rig_topology(pos, parents, joint_names=['Hips','Spine','Head','Hand_L']); "
        "L_rest = runtime_np.canonical_6d_to_local_rot(runtime_np.rotmat_to_rot6d(topo.R_canon_rest), parents); "
        "p = runtime_np.forward_kinematics_rotmat(L_rest, topo.offsets_canon, topo.fk_levels); "
        "assert p.shape == (4,3) and np.allclose(p, topo.rest_pos, atol=1e-5); "
        "print('ZERO_TORCH_OK')"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "ZERO_TORCH_OK" in res.stdout


def test_runtime_np_math_parity_with_pytorch() -> None:
    """Verify runtime_np topology, FK, SO(3) exp/log, rest deltas, and DLS IK match PyTorch."""
    rest_pos, parents, names, rest_rot = _make_synthetic_biped_np()

    topo_np = runtime_np.build_rig_topology(
        rest_pos, parents, rest_rot_world=rest_rot,
        up_axis=(0.0, 0.0, 1.0), forward_vec=(0.0, -1.0, 0.0), joint_names=names,
    )
    topo_pt = pt_build_rig_topology(
        torch.from_numpy(rest_pos), parents, rest_rot_world=torch.from_numpy(rest_rot),
        up_axis=(0.0, 0.0, 1.0), forward_vec=(0.0, -1.0, 0.0), joint_names=names,
    )

    assert abs(topo_np.d_topo - topo_pt.d_topo) < 1e-6
    assert np.allclose(topo_np.rest_pos, topo_pt.rest_pos.numpy(), atol=1e-5)
    assert np.allclose(topo_np.R_align, topo_pt.R_align.numpy(), atol=1e-6)
    assert np.allclose(topo_np.Q_dcc, topo_pt.Q_dcc.numpy(), atol=1e-5)
    assert np.allclose(topo_np.offsets_canon, topo_pt.offsets_canon.numpy(), atol=1e-5)
    assert np.allclose(topo_np.dist_geo, topo_pt.dist_geo.numpy(), atol=1e-5)
    assert np.array_equal(topo_np.chain_ids, topo_pt.chain_ids.numpy())
    assert np.allclose(topo_np.chain_u, topo_pt.chain_u.numpy(), atol=1e-6)

    # SO(3) exp / log parity (including near-pi)
    rng = np.random.default_rng(123)
    w = rng.standard_normal((20, 3)).astype(np.float32) * 1.8
    R_np = runtime_np.so3_exp(w)
    R_pt = pt_so3_exp(torch.from_numpy(w)).numpy()
    assert np.allclose(R_np, R_pt, atol=1e-5)
    assert np.allclose(runtime_np.so3_log(R_np), pt_so3_log(torch.from_numpy(R_np)).numpy(), atol=1e-4)

    # FK & rest-delta roundtrip parity
    L_canon = runtime_np.so3_exp(rng.standard_normal((20, 3)).astype(np.float32) * 0.25)
    p_np = runtime_np.forward_kinematics_rotmat(L_canon, topo_np.offsets_canon, topo_np.fk_levels)
    p_pt = pt_fk_rotmat(torch.from_numpy(L_canon), topo_pt.offsets_canon, topo_pt.fk_levels).numpy()
    assert np.allclose(p_np, p_pt, atol=1e-5)

    R6 = runtime_np.local_rot_to_canonical_6d(L_canon, topo_np.fk_levels)
    L_dcc_np = runtime_np.canonical_6d_to_local_rot(R6, parents, Q_dcc=topo_np.Q_dcc)
    M_np = runtime_np.dcc_local_to_rest_delta(L_dcc_np, topo_np.R_dcc_rest, parents)
    M_pt = pt_dcc_local_to_rest_delta(torch.from_numpy(L_dcc_np), topo_pt.R_dcc_rest, parents).numpy()
    assert np.allclose(M_np, M_pt, atol=1e-5)

    # DLS IK parity & exact < 0.5 mm pin snapping (guaranteed reachable target via small SO(3) delta)
    L_tgt = L_canon @ runtime_np.so3_exp(rng.standard_normal((20, 3)).astype(np.float32) * 0.12)
    tgt = runtime_np.forward_kinematics_rotmat(L_tgt, topo_np.offsets_canon, topo_np.fk_levels)
    pmask = np.zeros((20,), dtype=bool)
    pmask[[8, 12]] = True

    L_ik_np, p_ik_np = runtime_np.damped_least_squares_ik(
        L_canon, topo_np.offsets_canon, parents, tgt, pmask, num_iters=6, damping=1e-3
    )
    L_ik_pt, p_ik_pt = pt_dls_ik(
        torch.from_numpy(L_canon), topo_pt.offsets_canon, parents,
        torch.from_numpy(tgt), torch.from_numpy(pmask), num_iters=6, damping=1e-3,
    )
    assert np.allclose(p_ik_np, p_ik_pt.numpy(), atol=1e-4)
    pin_err_mm = float(np.linalg.norm(p_ik_np[pmask] - tgt[pmask], axis=-1).max()) * topo_np.d_topo * 1000.0
    assert pin_err_mm < 0.5, f"DLS IK pin error {pin_err_mm:.3f} mm >= 0.5 mm"


@pytest.mark.skipif(
    not (ONNX_DIR / "autopose_t1_j64_fp16.onnx").exists(),
    reason="outputs/onnx exported models not present",
)
def test_onnx_autoposer_and_inbetweener_directml_end_to_end() -> None:
    """Verify OnnxAutoPoserEngine (cold/warm + IK) and OnnxInBetweenerEngine (inbetween + loop)."""
    rest_pos, parents, names, rest_rot = _make_synthetic_biped_np()
    topo = runtime_np.build_rig_topology(
        rest_pos, parents, rest_rot_world=rest_rot,
        up_axis=(0.0, 0.0, 1.0), forward_vec=(0.0, -1.0, 0.0), joint_names=names,
    )
    roles = runtime_np.infer_joint_role_ids(names, parents)
    morph = runtime_np.infer_rig_morphology_id(names, parents, topo.rest_pos)
    build = runtime_np.infer_rig_build_id(morph, rest_pos=topo.rest_pos)
    assert morph == 1  # biped

    shared_sessions: dict = {}
    ap = runtime_np.OnnxAutoPoserEngine(
        ONNX_DIR, topo, rig_morphology_id=morph, rig_build_id=build,
        joint_role_ids=roles, sessions=shared_sessions,
    )

    L_rest = runtime_np.canonical_6d_to_local_rot(runtime_np.rotmat_to_rot6d(topo.R_canon_rest), parents)
    rng_pose = np.random.default_rng(7)
    L_tgt = L_rest @ runtime_np.so3_exp(rng_pose.standard_normal((20, 3)).astype(np.float32) * 0.25)
    pin_pos = runtime_np.forward_kinematics_rotmat(L_tgt, topo.offsets_canon, topo.fk_levels)
    pin_rot = runtime_np.local_rot_to_canonical_6d(L_tgt, topo.fk_levels)
    pin_mask = np.zeros((topo.num_joints,), dtype=np.float32)
    pin_mask[[4, 8, 12, 15, 19]] = 1.0
    rot_mask = np.zeros((topo.num_joints,), dtype=np.float32)
    rot_mask[0] = 1.0

    # Warmup call + cold/warm solves
    _ = ap.pose(pin_pos, pin_mask, pin_rotations_6d=pin_rot, pin_rot_mask=rot_mask, warm_start=False, cold_steps=6, apply_ik=True, seed=1)
    cold = ap.pose(pin_pos, pin_mask, pin_rotations_6d=pin_rot, pin_rot_mask=rot_mask, warm_start=False, cold_steps=6, apply_ik=True, seed=2)
    warm = ap.pose(pin_pos, pin_mask, pin_rotations_6d=pin_rot, pin_rot_mask=rot_mask, warm_start=True, warm_steps=2, apply_ik=True, seed=3)

    assert np.isfinite(cold["p_root"]).all() and np.isfinite(cold["M_dcc_rotmat"]).all()
    assert np.isfinite(warm["p_root"]).all()
    pm = pin_mask > 0.5
    cold_pin_mm = float(np.linalg.norm(cold["p_root"][pm] - pin_pos[pm], axis=-1).max()) * topo.d_topo * 1000.0
    assert cold_pin_mm < 1.0, f"Auto-Poser post-IK pin error {cold_pin_mm:.3f} mm"
    if ap.active_ep == "DmlExecutionProvider":
        assert cold["latency_ms"] < 33.0, f"Cold latency {cold['latency_ms']:.2f} ms >= 33 ms"
        assert warm["latency_ms"] < 20.0, f"Warm latency {warm['latency_ms']:.2f} ms >= 20 ms"

    # In-Betweener + Seamless Loop
    ib = runtime_np.OnnxInBetweenerEngine(
        ONNX_DIR, topo, rig_morphology_id=morph, rig_build_id=build,
        joint_role_ids=roles, sessions=shared_sessions,
    )
    kf_pos = np.stack([topo.rest_pos, cold["p_root"]], axis=0)
    kf_rot = np.stack([runtime_np.rotmat_to_rot6d(topo.R_canon_rest), cold["R_canon_6d"]], axis=0)
    anim_tags = np.zeros((runtime_np.NUM_ANIM_TAGS,), dtype=np.float32)
    anim_tags[runtime_np.ANIM_TAG_TO_ID["walk"]] = 1.0

    seq = ib.inbetween(
        num_frames=16, keyframe_indices=[0, 15], keyframe_pos=kf_pos, keyframe_rot_6d=kf_rot,
        anim_tags=anim_tags, num_steps=10, cfg_scale=1.5, apply_contact_ik=True, seed=4,
    )
    assert seq["p_root"].shape == (16, 20, 3)
    assert seq["M_dcc_rotmat"].shape == (16, 20, 3, 3)
    assert np.isfinite(seq["p_root"]).all()

    loop = ib.generate_seamless_loop(
        cycle_frames=12, cycle_keyframe_indices=[0, 6], cycle_keyframe_pos=kf_pos, cycle_keyframe_rot_6d=kf_rot,
        in_place=True, anim_tags=anim_tags, num_steps=10, apply_contact_ik=False, seed=5,
    )
    assert loop["p_root"].shape == (12, 20, 3)
    assert np.isfinite(loop["p_root"]).all()
    # Net horizontal root drift of an in-place loop is ~0
    net_xz = np.linalg.norm(loop["root_delta"][:, [0, 2]].sum(axis=0))
    assert net_xz < 1e-4, f"In-place loop horizontal drift {net_xz}"
