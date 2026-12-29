"""Milestone 3 verification tests: DLS IK (<1mm), AutoPoser, seamless loops, and local train.py + --resume auto."""

from __future__ import annotations

import csv
import json
import math
import struct
from pathlib import Path

import numpy as np
import pytest
import torch

from src.fk import forward_kinematics_rotmat, rotmat_to_rot6d
from src.infer import AutoPoserEngine, InBetweenerEngine, damped_least_squares_ik
from src.model import ModelConfig, RigFlowTransformer
from src.rig_io import build_rig_topology, canonical_6d_to_local_rot
from src.train import encode_gif, parse_args, train
from tests.test_fk_roundtrip import make_humanoid_rig

SHARDS_DIR = Path("data/shards_sample")


def test_dls_ik_pin_clamping_under_1mm_and_exact_bone_lengths() -> None:
    """4-iteration analytical SO(3) DLS IK snaps reachable pins to <1.0 mm with exact bone-length invariance."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rig = make_humanoid_rig(seed=101)
    topo = build_rig_topology(
        rig.rest_pos_m.to(device), rig.parents, rest_rot_world=rig.rest_rot_dcc.to(device)
    )
    J = topo.num_joints

    # Start from a realistic non-singular bent pose (~25 cm away from target pins)
    from src.infer import _so3_exp

    L_rest = canonical_6d_to_local_rot(
        rotmat_to_rot6d(topo.R_canon_rest), topo.parents, Q_dcc=None, return_6d=False
    )
    dw_init = (torch.randn((J, 3), generator=torch.Generator().manual_seed(88)) * 0.25).to(device)
    dw_init[0] = 0.0
    L_init = torch.matmul(L_rest, _so3_exp(dw_init))

    dw_drag = (torch.randn((J, 3), generator=torch.Generator().manual_seed(77)) * 0.06).to(device)
    dw_drag[0] = 0.0
    L_target = torch.matmul(L_init, _so3_exp(dw_drag))
    p_target = forward_kinematics_rotmat(L_target, topo.offsets_canon, topo.fk_levels)

    # Pin left hand, right hand, left toe, right toe, head_tip
    pin_names = ["l_hand_tip", "r_hand_tip", "l_toe", "r_toe", "head_tip"]
    pin_idxs = [rig.joint_names.index(n) for n in pin_names]
    pin_mask = torch.zeros((J,), dtype=torch.bool, device=device)
    pin_mask[pin_idxs] = True

    L_solved, p_solved = damped_least_squares_ik(
        local_rotmats=L_init,
        offsets_canon=topo.offsets_canon,
        parents=topo.parents,
        target_positions=p_target,
        pin_mask=pin_mask,
        num_iters=4,
        damping=1e-3,
        lock_root_rot=True,
    )

    # Pin error in metric mm (< 1.0 mm required)
    pin_err_mm = (
        torch.linalg.vector_norm(p_solved[pin_idxs] - p_target[pin_idxs], dim=-1).max().item()
        * topo.d_topo
        * 1000.0
    )
    assert pin_err_mm < 1.0, f"DLS IK pin error {pin_err_mm:.4f} mm >= 1.0 mm"

    # Exact bone-length invariance across entire skeleton
    nr = topo.parents >= 0
    bl_solved = torch.linalg.vector_norm(p_solved[nr] - p_solved[topo.parents[nr]], dim=-1)
    bl_err_mm = (bl_solved - topo.bone_lengths[nr]).abs().max().item() * topo.d_topo * 1000.0
    assert bl_err_mm < 0.05, f"DLS IK bone-length drift {bl_err_mm:.4f} mm"


def test_autoposer_engine_realtime_and_warm_start() -> None:
    """Verify AutoPoserEngine CUDA Graph BF16 cold & warm-start dragging + DLS IK pin snapping."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rig = make_humanoid_rig(seed=101)
    topo = build_rig_topology(rig.rest_pos_m, rig.parents, rest_rot_world=rig.rest_rot_dcc)
    model = RigFlowTransformer(ModelConfig.from_preset("pilot_l4"))

    engine = AutoPoserEngine(model=model, topo=topo, device=device, use_cuda_graph=(device.type == "cuda"))

    pin_idxs = [rig.joint_names.index("l_hand_tip"), rig.joint_names.index("r_hand_tip")]
    pin_mask = torch.zeros((topo.num_joints,), dtype=torch.float32)
    pin_mask[pin_idxs] = 1.0
    pin_pos = topo.rest_pos.clone()

    out_cold = engine.pose(pin_pos, pin_mask, warm_start=False, cold_steps=4, apply_ik=True, ik_iters=4, seed=1)
    assert out_cold["p_root"].shape == (topo.num_joints, 3)
    assert out_cold["L_dcc_rotmat"].shape == (topo.num_joints, 3, 3)
    assert torch.isfinite(out_cold["p_root"]).all()

    # Warm-started drag frame
    out_warm = engine.pose(pin_pos, pin_mask, warm_start=True, warm_steps=2, apply_ik=True, ik_iters=4, seed=2)
    assert torch.isfinite(out_warm["p_root"]).all()
    if device.type == "cuda":
        assert out_warm["latency_ms"] < 33.0, f"Warm Auto-Poser exceeded 33ms budget: {out_warm['latency_ms']:.2f}ms"


def test_inbetweener_seamless_loop_boundary_continuity() -> None:
    """Verify _so3_log/_so3_exp exactness, exclusive phase-0 periodic loop, root-Y closure, and wrap continuity."""
    from src.infer import _so3_exp, _so3_log

    # 1. Verify SO(3) log/exp roundtrip including small angles and near-pi angles
    axes = torch.randn(32, 3, generator=torch.Generator().manual_seed(5))
    axes = axes / axes.norm(dim=-1, keepdim=True)
    angles = torch.cat([torch.tensor([0.0, 1e-5, 0.5, 2.0, 3.141]), torch.rand(27) * 3.1])
    R_in = _so3_exp(axes * angles.unsqueeze(-1))
    R_rec = _so3_exp(_so3_log(R_in))
    assert (R_rec - R_in).abs().max().item() < 1e-4

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rig = make_humanoid_rig(seed=101)
    topo = build_rig_topology(rig.rest_pos_m, rig.parents, rest_rot_world=rig.rest_rot_dcc)
    model = RigFlowTransformer(ModelConfig.from_preset("pilot_l4"))
    engine = InBetweenerEngine(model=model, topo=topo, device=device)

    T_cycle = 16
    kf_pos = topo.rest_pos.unsqueeze(0).clone()
    kf_pos[:, 0] = 0.0  # Joint 0 Delta_p_world = 0
    kf_rot = rotmat_to_rot6d(topo.R_canon_rest).unsqueeze(0).clone()

    # Forward-moving seamless loop
    loop_fwd = engine.generate_seamless_loop(
        cycle_frames=T_cycle,
        cycle_keyframe_indices=[0],
        cycle_keyframe_pos=kf_pos,
        cycle_keyframe_rot_6d=kf_rot,
        in_place=False,
        target_root_vel=torch.tensor([0.0, 0.0, 0.4]),
        num_steps=8,
        cfg_scale=1.2,
        apply_contact_ik=False,
        seed=42,
    )
    assert loop_fwd["p_root"].shape == (T_cycle, topo.num_joints, 3)
    assert torch.isfinite(loop_fwd["p_root"]).all()

    # Root Y vertical drift over the full cycle must be strictly zero (no ground-height dip)
    net_y = loop_fwd["root_delta"][:, 1].sum().abs().item()
    assert net_y < 1e-5, f"Loop retained vertical root Y drift: {net_y}"

    # Check wrap boundary continuity: jump from frame T-1 -> 0 bounded by interior step size
    p = loop_fwd["p_root"]
    internal_steps = torch.linalg.vector_norm(p[1:] - p[:-1], dim=-1).mean().item()
    wrap_step = torch.linalg.vector_norm(p[0] - p[-1], dim=-1).mean().item()
    assert wrap_step <= max(internal_steps * 2.5, 0.05), (
        f"Loop boundary discontinuity: wrap_step={wrap_step:.4f} vs internal={internal_steps:.4f}"
    )

    # Check exact bone-length preservation across the seamless loop
    nr = topo.parents >= 0
    bl = torch.linalg.vector_norm(
        p[:, nr] - p[:, topo.parents.to(p.device)[nr]], dim=-1
    )
    assert (bl - topo.bone_lengths.to(p.device)[nr]).abs().max().item() < 1e-4

    # In-place loop strips horizontal (X, Z) AND vertical (Y) net drift cleanly
    loop_ip = engine.generate_seamless_loop(
        cycle_frames=T_cycle,
        cycle_keyframe_indices=[0],
        cycle_keyframe_pos=kf_pos,
        cycle_keyframe_rot_6d=kf_rot,
        in_place=True,
        num_steps=8,
        apply_contact_ik=False,
        seed=42,
    )
    net_xyz = loop_ip["root_delta"].sum(dim=0).abs().max().item()
    assert net_xyz < 1e-5, f"in_place loop retained net root drift {net_xyz}"

    # Verify C^2 full-cycle SO(3) + root-Y closure eliminates a deliberate boundary mismatch
    # cleanly across the full cycle without any sharp snap at the wrap frame L-1 -> 0.
    L_syn = 24
    T_buf_syn = 2 * L_syn + 1
    J_syn = topo.num_joints
    t_arr = torch.arange(T_buf_syn, dtype=torch.float32, device=device)
    phase = 2.0 * torch.pi * t_arr / float(L_syn)
    # Periodic base oscillation + deliberate linear drift across the 2x cycle
    ang = (0.35 * torch.sin(phase) + 0.08 * (t_arr / float(L_syn))).view(T_buf_syn, 1, 1)
    axis = torch.zeros((1, J_syn, 3), device=device)
    axis[..., 2] = 1.0
    axis[:, 0, :] = 0.0
    L_syn_rot = _so3_exp(ang * axis)
    rd_syn = torch.zeros((T_buf_syn, 3), device=device)
    rd_syn[:, 1] = 0.006 * torch.cos(phase) + 0.002  # periodic bounce + constant vertical drift
    rd_syn[:, 2] = 0.015  # forward jog velocity

    orig_inbetween = engine.inbetween

    def _mock_smooth_inbetween(**kwargs):
        return {
            "L_canon_rotmat": L_syn_rot,
            "root_delta": rd_syn,
            "contact": torch.zeros((T_buf_syn, J_syn, 1), device=device),
        }

    engine.inbetween = _mock_smooth_inbetween  # type: ignore[method-assign]
    try:
        closed = engine.generate_seamless_loop(
            cycle_frames=L_syn,
            cycle_keyframe_indices=[0],
            cycle_keyframe_pos=kf_pos,
            cycle_keyframe_rot_6d=kf_rot,
            in_place=True,
            apply_contact_ik=False,
            seed=42,
        )
    finally:
        engine.inbetween = orig_inbetween  # type: ignore[method-assign]

    p_c = closed["p_root"].clone()
    p_c[..., 1] = p_c[..., 1] + closed["root_pos"][:, 1:2]
    v_c = torch.cat([p_c[1:, 1:] - p_c[:-1, 1:], p_c[0:1, 1:] - p_c[-1:, 1:]], dim=0)
    int_acc = (v_c[1:-1] - v_c[:-2]).norm(dim=-1).max().item()
    wrap_acc = torch.maximum((v_c[0] - v_c[-1]).norm(dim=-1), (v_c[-1] - v_c[-2]).norm(dim=-1)).max().item()
    assert wrap_acc <= int_acc * 1.15 + 1e-4, f"C^2 closure created wrap hitch: {wrap_acc:.5f} vs interior {int_acc:.5f}"
    assert closed["root_delta"][:, 1].sum().abs().item() < 1e-5


@pytest.mark.skipif(not SHARDS_DIR.exists(), reason="data/shards_sample not present")
def test_local_train_20_steps_resume_auto_and_zero_shot_val(tmp_path: Path) -> None:
    """Run src/train.py locally for 12 steps + --resume auto to step 20 with held-out skeleton val."""
    out_dir = tmp_path / "run_pilot"

    args1 = parse_args(
        [
            "--data", str(SHARDS_DIR),
            "--out", str(out_dir),
            "--config", "pilot_l4",
            "--steps", "12",
            "--batch-size", "4",
            "--temporal-min-T", "8",
            "--temporal-max-T", "16",
            "--val-every", "12",
            "--val-heun-steps", "8",
            "--log-every", "6",
            "--twin-prob", "0.5",
            "--no-wandb",
            "--resume", "none",
        ]
    )
    sum1 = train(args1)
    assert sum1["step"] == 12
    assert (out_dir / "latest.pt").exists()
    assert (out_dir / "best_val.pt").exists()
    for key in ("inbetween_fk_mpjpe", "autopose_pinned_err", "autopose_fk_mpjpe", "bone_len_drift", "contact_acc"):
        assert key in sum1["val"], f"Missing validation metric {key}"
    assert sum1["val"]["bone_len_drift"] < 1e-4
    _assert_drive_monitor_files(out_dir, expect_step=12)

    # Resume automatically from latest.pt to step 20
    args2 = parse_args(
        [
            "--data", str(SHARDS_DIR),
            "--out", str(out_dir),
            "--config", "pilot_l4",
            "--steps", "20",
            "--batch-size", "4",
            "--temporal-min-T", "8",
            "--temporal-max-T", "16",
            "--val-every", "20",
            "--val-heun-steps", "8",
            "--log-every", "4",
            "--twin-prob", "0.5",
            "--no-wandb",
            "--resume", "auto",
        ]
    )
    sum2 = train(args2)
    assert sum2["step"] == 20
    assert torch.isfinite(torch.tensor(sum2["train"]["loss_total"]))
    _assert_drive_monitor_files(out_dir, expect_step=20)

    # Resume appended to metrics.csv: val rows from both sessions, no duplicate (step, split) rows
    with open(out_dir / "metrics.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    keys = [(r["step"], r["split"]) for r in rows]
    assert len(keys) == len(set(keys)), f"Duplicate metrics.csv rows after resume: {keys}"
    assert {("12", "val"), ("20", "val")} <= set(keys)


def _assert_drive_monitor_files(out_dir: Path, expect_step: int) -> None:
    """metrics.csv, status.json, previews/step_<N>.gif and loss_curve.png are written into --out."""
    status = json.loads((out_dir / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "finished"
    assert status["step"] == expect_step
    for key in ("total_steps", "steps_per_sec", "eta_hours", "train_loss", "val"):
        assert key in status, f"status.json missing {key}"
    assert status["total_steps"] == expect_step and status["eta_hours"] == 0.0
    assert math.isfinite(status["train_loss"]) and status["steps_per_sec"] > 0
    assert "inbetween_fk_mpjpe" in status["val"] and status["val_step"] == expect_step

    with open(out_dir / "metrics.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    splits_at_step = {r["split"] for r in rows if r["step"] == str(expect_step)}
    assert splits_at_step == {"train", "val"}, f"metrics.csv rows at step {expect_step}: {splits_at_step}"
    assert all(r["loss_total"] for r in rows if r["split"] == "train")

    gif = out_dir / "previews" / f"step_{expect_step:06d}.gif"
    assert gif.exists() and gif.read_bytes()[:6] == b"GIF89a", f"Missing/invalid preview {gif}"
    assert (out_dir / "loss_curve.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert not list(out_dir.rglob("*.tmp")), "Leftover non-atomic temp files in --out"


def test_builtin_gif_encoder_roundtrip() -> None:
    """Dependency-free GIF fallback decodes back to the exact source frames (incl. LZW table resets)."""
    rng = np.random.default_rng(0)
    palette = rng.integers(0, 256, size=(40, 3), dtype=np.uint8)
    frames = [palette[rng.integers(0, 40, size=(96, 128))] for _ in range(3)]
    frames.append(np.full((96, 128, 3), 22, dtype=np.uint8))
    decoded = _decode_gif(encode_gif(frames, fps=15))
    assert len(decoded) == len(frames)
    for a, b in zip(decoded, frames):
        assert np.array_equal(a, b)


def _decode_gif(data: bytes) -> list[np.ndarray]:
    """Minimal reference GIF decoder (global palette, full-frame images) for verifying encode_gif."""
    W, H, packed = struct.unpack("<HHB", data[6:11])
    n_pal = 2 ** ((packed & 7) + 1)
    pal = np.frombuffer(data[13 : 13 + 3 * n_pal], dtype=np.uint8).reshape(n_pal, 3)
    i, frames = 13 + 3 * n_pal, []
    while data[i] != 0x3B:
        if data[i] == 0x21:  # extension: skip sub-blocks
            i += 2
            while data[i]:
                i += data[i] + 1
            i += 1
            continue
        assert data[i] == 0x2C
        i += 10
        mcs = data[i]
        i += 1
        blob = bytearray()
        while data[i]:
            blob += data[i + 1 : i + 1 + data[i]]
            i += data[i] + 1
        i += 1
        clear, eoi = 1 << mcs, (1 << mcs) + 1
        bits = int.from_bytes(bytes(blob), "little")
        pos, size, table, prev, out = 0, mcs + 1, None, None, []
        while True:
            code = (bits >> pos) & ((1 << size) - 1)
            pos += size
            if code == clear:
                table = [bytes([c]) for c in range(clear)] + [b"", b""]
                size, prev = mcs + 1, None
                continue
            if code == eoi:
                break
            if prev is None:
                entry = table[code]
            else:
                entry = table[code] if code < len(table) else prev + prev[:1]
                if len(table) < 4096:
                    table.append(prev + entry[:1])
            out.append(entry)
            prev = entry
            if len(table) == (1 << size) and size < 12:
                size += 1
        idx = np.frombuffer(b"".join(out), dtype=np.uint8)[: W * H]
        frames.append(pal[idx].reshape(H, W, 3))
    return frames


def test_worst_case_l4_vram_and_loss_scale_balance() -> None:
    """Verify worst-case pilot_l4 step (B=16 -> twin B//2=8 in 2x4 chunks, T=64, J=96) VRAM & loss scales."""
    from src.losses import LossConfig, RigFlowLoss, make_rectified_flow_step, paired_twin_consistency_loss

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = ModelConfig.from_preset("pilot_l4")
    loss_cfg = LossConfig(use_logit_normal_tau=False)
    loss_fn = RigFlowLoss(loss_cfg)

    def _make_synth_batch(B: int, T: int, J: int, seed: int) -> dict[str, torch.Tensor]:
        g = torch.Generator(device="cpu").manual_seed(seed)
        # Valid chain-tree skeleton: parent[0]=-1, parent[j]=j-1 (or branching every 16 joints)
        parents_1d = torch.tensor([-1] + [0 if j % 16 == 0 else j - 1 for j in range(1, J)], dtype=torch.long)
        parents = parents_1d.unsqueeze(0).expand(B, J).contiguous().to(device)
        offsets = torch.zeros((B, J, 3), dtype=torch.float32, device=device)
        offsets[:, 1:, 1] = 0.05
        # Smooth synthetic trajectory (small per-frame motion ~0.01 in D_topo units)
        t_grid = torch.linspace(0.0, 2.0 * math.pi, T, device=device).view(1, T, 1)
        p_root_gt = torch.zeros((B, T, J, 3), dtype=torch.float32, device=device)
        p_root_gt[:, :, 1:, 1] = torch.arange(1, J, device=device).view(1, 1, J - 1) * 0.01
        p_root_gt[:, :, 1:, 0] = 0.03 * torch.sin(t_grid)
        x = torch.zeros((B, T, J, 13), dtype=torch.float32, device=device)
        x[..., 0:3] = p_root_gt
        x[..., 3] = 1.0  # identity 6D col 1 = (1,0,0)
        x[..., 7] = 1.0  # identity 6D col 2 = (0,1,0)
        c = torch.zeros((B, T, J, 19), dtype=torch.float32, device=device)
        c[:, :, 1::16, 7] = 1.0  # sparse pins
        c[:, :, 1::16, 8] = 1.0
        d_geo = torch.rand((B, J, J), generator=g).to(device)
        d_euc = torch.rand((B, J, J), generator=g).to(device)
        rel_type = torch.randint(0, 7, (B, J, J), generator=g).to(device)
        chain_ids = (torch.arange(J, dtype=torch.long) // 4).clamp(max=23).unsqueeze(0).expand(B, J).contiguous().to(device)
        joint_mask = torch.ones((B, J), dtype=torch.bool, device=device)
        return {
            "x": x,
            "c": c,
            "p_root_gt": p_root_gt,
            "parents": parents,
            "offsets_canon": offsets,
            "dist_geo": d_geo,
            "dist_euc": d_euc,
            "rel_type": rel_type,
            "chain_ids": chain_ids,
            "joint_mask": joint_mask,
            "rig_morphology_id": torch.ones((B,), dtype=torch.long, device=device),
            "rig_build_id": torch.ones((B,), dtype=torch.long, device=device),
            "anim_tags": torch.zeros((B, 16), dtype=torch.float32, device=device),
            "joint_role_ids": torch.zeros((B, J), dtype=torch.long, device=device),
            "target_root_vel": torch.zeros((B, T, 3), dtype=torch.float32, device=device),
            "mask_root_vel": torch.ones((B, T, 1), dtype=torch.float32, device=device),
        }

    # 1. Verify activation checkpointing matches standard forward/backward gradients exactly
    m_plain = RigFlowTransformer(cfg).to(device).train()
    m_ckpt = RigFlowTransformer(cfg).to(device).train()
    m_ckpt.load_state_dict(m_plain.state_dict())
    m_ckpt.set_grad_checkpointing(True)
    bs = _make_synth_batch(B=2, T=8, J=16, seed=7)
    x_tau, v_tgt, tau = make_rectified_flow_step(
        bs["x"], bs["joint_mask"], tau=torch.full((2,), 0.6, device=device), eps=torch.zeros_like(bs["x"])
    )
    vp1, cl1 = m_plain(
        x_tau, bs["c"], tau, bs["dist_geo"], bs["dist_euc"], bs["rel_type"], bs["chain_ids"], bs["joint_mask"],
        return_chain_latents=True,
    )
    vp2, cl2 = m_ckpt(
        x_tau, bs["c"], tau, bs["dist_geo"], bs["dist_euc"], bs["rel_type"], bs["chain_ids"], bs["joint_mask"],
        return_chain_latents=True,
    )
    assert torch.allclose(vp1, vp2, atol=1e-5)
    assert torch.allclose(cl1, cl2, atol=1e-5)
    (vp1.pow(2).mean() + cl1.pow(2).mean()).backward()
    (vp2.pow(2).mean() + cl2.pow(2).mean()).backward()
    for p1, p2 in zip(m_plain.parameters(), m_ckpt.parameters()):
        if p1.grad is not None and p2.grad is not None:
            assert torch.allclose(p1.grad, p2.grad, atol=1e-4)
    del m_plain, m_ckpt, bs, vp1, vp2, cl1, cl2

    # 2. Worst-case L4 twin batch: B=16 -> twin B//2=8 in 2x4 chunks, T=64, J=96, grad_checkpoint=True
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    model = RigFlowTransformer(cfg).to(device).train()
    model.set_grad_checkpointing(True)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95))
    opt.zero_grad(set_to_none=True)

    # Simulate realistic step-100 prediction residual (~0.05 normalized) for loss-scale balance check
    B_chunk, T_wc, J_wc = 4, 64, 96
    last_met: dict[str, torch.Tensor] = {}
    for ch in range(2):
        b_s = _make_synth_batch(B=B_chunk, T=T_wc, J=J_wc, seed=100 + ch)
        b_t = _make_synth_batch(B=B_chunk, T=T_wc, J=J_wc, seed=200 + ch)
        shared_map = torch.arange(J_wc, dtype=torch.long, device=device).unsqueeze(0).expand(B_chunk, J_wc)
        x_tau_s, v_tgt_s, tau = make_rectified_flow_step(b_s["x"], b_s["joint_mask"], logit_normal=True)
        x_tau_t, v_tgt_t, _ = make_rectified_flow_step(b_t["x"], b_t["joint_mask"], tau=tau)

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            v_pred_s, clat_s = model(
                x_tau_s, b_s["c"], tau, b_s["dist_geo"], b_s["dist_euc"], b_s["rel_type"],
                b_s["chain_ids"], b_s["joint_mask"],
                rig_morphology_id=b_s["rig_morphology_id"], rig_build_id=b_s["rig_build_id"],
                anim_tags=b_s["anim_tags"], joint_role_ids=b_s["joint_role_ids"],
                target_root_vel=b_s["target_root_vel"], mask_root_vel=b_s["mask_root_vel"],
                return_chain_latents=True,
            )
            v_pred_t, clat_t = model(
                x_tau_t, b_t["c"], tau, b_t["dist_geo"], b_t["dist_euc"], b_t["rel_type"],
                b_t["chain_ids"], b_t["joint_mask"],
                rig_morphology_id=b_t["rig_morphology_id"], rig_build_id=b_t["rig_build_id"],
                anim_tags=b_t["anim_tags"], joint_role_ids=b_t["joint_role_ids"],
                target_root_vel=b_t["target_root_vel"], mask_root_vel=b_t["mask_root_vel"],
                return_chain_latents=True,
            )
            loss_s, met_s, aux_s = loss_fn(
                v_pred_s, v_tgt_s, x_tau_s, b_s["x"], tau,
                b_s["p_root_gt"], b_s["parents"], b_s["offsets_canon"], b_s["joint_mask"],
                c=b_s["c"], return_aux=True,
            )
            loss_t, _, aux_t = loss_fn(
                v_pred_t, v_tgt_t, x_tau_t, b_t["x"], tau,
                b_t["p_root_gt"], b_t["parents"], b_t["offsets_canon"], b_t["joint_mask"],
                c=b_t["c"], return_aux=True,
            )
            loss_twin, _ = paired_twin_consistency_loss(
                aux_s["x1_hat"], aux_t["x1_hat"], aux_s["p_fk_hat"], aux_t["p_fk_hat"],
                clat_s, clat_t, b_s["chain_ids"], b_t["chain_ids"], shared_map, b_s["joint_mask"], tau,
            )
            loss = 0.5 * (loss_s + loss_t) + loss_twin
        assert torch.isfinite(loss)
        (loss * 0.5).backward()
        last_met = met_s

    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0).item())
    opt.step()
    assert math.isfinite(grad_norm)

    # Verify loss_fk_vel and loss_fk_accel scales do NOT dwarf loss_v_* (no 900x fps^2 inflation)
    w_vel_contrib = loss_cfg.w_fk_vel * float(last_met["loss_fk_vel"].item())
    w_acc_contrib = loss_cfg.w_fk_accel * float(last_met["loss_fk_accel"].item())
    assert w_vel_contrib < 1.5, f"Weighted loss_fk_vel too large: {w_vel_contrib:.4f}"
    assert w_acc_contrib < 1.0, f"Weighted loss_fk_accel too large: {w_acc_contrib:.4f}"
    assert w_acc_contrib <= w_vel_contrib * 0.75 + 1e-4, (
        f"L_accel ({w_acc_contrib:.4f}) should stay modest relative to L_vel ({w_vel_contrib:.4f})"
    )

    if device.type == "cuda":
        peak_gib = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)
        # Strictly well below 16 GiB L4 budget (measured ~1.8 GiB on RTX 3070 Ti!)
        assert peak_gib < 6.0, f"Worst-case T=64, J=96, twin=True peak VRAM too high: {peak_gib:.2f} GiB"


@pytest.mark.skipif(not SHARDS_DIR.exists(), reason="data/shards_sample not present")
def test_dataloader_workers_and_grad_accum_twin_rate(tmp_path: Path) -> None:
    """Verify --num-workers CLI, bucket-padded J % 16 == 0, and exact 0.25 twin rate under grad_accum > 1."""
    from src.augment import AugmentConfig, MorphologyBalancedBucketSampler, PackedShardDataset
    from src.train import _RigMicroBatchDataset, _StepPlannedMicroBatchSampler

    ds = PackedShardDataset(SHARDS_DIR, max_joints=96)
    aug_cfg = AugmentConfig(prob_single_frame=0.30, temporal_min_frames=8, temporal_max_frames=16, max_joints=96)

    # 1. Verify twin_prob stays ~0.25 (NOT 1 - 0.75^2 = 0.4375) when grad_accum == 2
    base_sampler = MorphologyBalancedBucketSampler(
        ds.clips, batch_size=4, aug_cfg=aug_cfg, steps_per_epoch=400, seed=123
    )
    step_sampler = _StepPlannedMicroBatchSampler(
        base_sampler=base_sampler, grad_accum=2, twin_prob=0.25, no_aug=False, seed=456
    )
    step_sampler.set_epoch(0)
    specs = list(step_sampler)
    assert len(specs) % 2 == 0
    step_twin_flags: list[bool] = []
    for i in range(0, len(specs), 2):
        # Both micro-batches of an optimizer step share the exact same twin decision
        assert specs[i][2] == specs[i + 1][2]
        step_twin_flags.append(specs[i][2])
    twin_rate = sum(step_twin_flags) / float(len(step_twin_flags))
    assert 0.18 <= twin_rate <= 0.32, f"Expected twin rate ~0.25 under grad_accum=2, got {twin_rate:.3f}"

    # 2. Verify worker dataset pads J to {32, 64, 96} (multiples of 16 for zero SDPA compile breaks)
    wds = _RigMicroBatchDataset(ds.clips, aug_cfg, pad_to_bucket=True, chunk_heavy_batches=True)
    for sp in specs[:8]:
        payload = wds[sp]
        for ch in payload["chunks"]:
            if payload["use_twin"]:
                assert ch["b_s"]["x"].shape[2] in (32, 64, 96)
                assert ch["b_t"]["x"].shape[2] in (32, 64, 96)
            else:
                assert ch["batch"]["x"].shape[2] in (32, 64, 96)

    # 3. Verify --num-workers 2 --grad-accum 2 end-to-end inside src/train.py
    out_dir = tmp_path / "run_workers"
    args = parse_args(
        [
            "--data", str(SHARDS_DIR),
            "--out", str(out_dir),
            "--config", "pilot_l4",
            "--steps", "4",
            "--batch-size", "4",
            "--grad-accum", "2",
            "--num-workers", "2",
            "--prefetch-factor", "2",
            "--temporal-min-T", "8",
            "--temporal-max-T", "12",
            "--val-every", "4",
            "--val-heun-steps", "4",
            "--log-every", "2",
            "--no-wandb",
            "--no-previews",
            "--resume", "none",
        ]
    )
    summary = train(args)
    assert summary["step"] == 4
    assert math.isfinite(summary["train"]["loss_total"])


def test_per_block_compile_grad_checkpoint_parity_and_vram() -> None:
    """Verify compile_blocks() + grad_checkpoint=True keeps state_dict keys, grad parity, and low VRAM."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = ModelConfig.from_preset("full_a100")

    torch.manual_seed(42)
    m_eager = RigFlowTransformer(cfg).to(device).train()
    m_eager.set_grad_checkpointing(True)
    orig_keys = list(m_eager.state_dict().keys())

    m_comp = RigFlowTransformer(cfg).to(device).train()
    m_comp.load_state_dict(m_eager.state_dict())
    m_comp.set_grad_checkpointing(True)
    m_comp.compile_blocks(backend="aot_eager_decomp_partition", dynamic=True)
    assert list(m_comp.state_dict().keys()) == orig_keys

    B, T, J = 4, 16, 32
    x = torch.randn(B, T, J, 13, device=device)
    c = torch.randn(B, T, J, 19, device=device)
    tau = torch.rand(B, device=device)
    d_geo = torch.rand(B, J, J, device=device)
    d_euc = torch.rand(B, J, J, device=device)
    rel = torch.zeros(B, J, J, dtype=torch.long, device=device)
    chain_ids = torch.arange(J, device=device).clamp(max=7).unsqueeze(0).expand(B, J).contiguous()
    jmask = torch.ones(B, J, dtype=torch.bool, device=device)

    amp_enabled = device.type == "cuda"
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
        v1, cl1 = m_eager(x, c, tau, d_geo, d_euc, rel, chain_ids, jmask, max_chains=J, return_chain_latents=True)
        l1 = v1.float().pow(2).mean() + cl1.float().pow(2).mean()
    l1.backward()

    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
        v2, cl2 = m_comp(x, c, tau, d_geo, d_euc, rel, chain_ids, jmask, return_chain_latents=True)
        l2 = v2.float().pow(2).mean() + cl2.float().pow(2).mean()
    l2.backward()

    assert (v1 - v2).abs().max().item() < 1e-2
    max_gdiff = max(
        (p1.grad - p2.grad).abs().max().item()
        for p1, p2 in zip(m_eager.parameters(), m_comp.parameters())
        if p1.grad is not None and p2.grad is not None
    )
    assert max_gdiff < 1e-2

    if device.type == "cuda":
        del m_eager, v1, cl1, l1, v2, cl2, l2
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        m_comp.zero_grad(set_to_none=True)
        # Worst-case L4 chunk (B=16, T=41, J=64) -> must stay well under 4 GiB (so B=32 stays ~6 GiB on 22.5 GiB L4)
        B2, T2, J2 = 16, 41, 64
        x2 = torch.randn(B2, T2, J2, 13, device=device)
        c2 = torch.randn(B2, T2, J2, 19, device=device)
        tau2 = torch.rand(B2, device=device)
        d_geo2 = torch.rand(B2, J2, J2, device=device)
        d_euc2 = torch.rand(B2, J2, J2, device=device)
        rel2 = torch.zeros(B2, J2, J2, dtype=torch.long, device=device)
        chain_ids2 = torch.arange(J2, device=device).clamp(max=15).unsqueeze(0).expand(B2, J2).contiguous()
        jmask2 = torch.ones(B2, J2, dtype=torch.bool, device=device)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            out2 = m_comp(x2, c2, tau2, d_geo2, d_euc2, rel2, chain_ids2, jmask2)
            loss2 = out2.float().pow(2).mean()
        loss2.backward()
        peak_gib = torch.cuda.max_memory_allocated() / (1024**3)
        assert peak_gib < 4.0, f"Per-block compiled full_a100 B=16 T=41 J=64 peaked at {peak_gib:.2f} GiB"


@pytest.mark.skipif(not SHARDS_DIR.exists(), reason="data/shards_sample not present")
def test_init_from_loads_ema_without_ema_warmup_collapse(tmp_path: Path) -> None:
    """Verify --init-from loads EMA into both model & EMA, disables EMA warmup, saves val ckpts & accel."""
    from src.train import ModelEMA

    cfg = ModelConfig.from_preset("pilot_l4")
    m_raw = RigFlowTransformer(cfg)
    ema_src = ModelEMA(m_raw, decay=0.999)
    with torch.no_grad():
        m_raw.out_proj.bias.fill_(-0.50)
        ema_src.ema.out_proj.bias.fill_(0.75)

    src_ckpt = tmp_path / "source_74k.pt"
    torch.save(
        {
            "step": 74000,
            "best_val": 0.05,
            "cfg": cfg.__dict__,
            "model": m_raw.state_dict(),
            "ema": ema_src.state_dict(),
        },
        src_ckpt,
    )

    # 1. Direct unit check on ModelEMA(warmup=False) vs ModelEMA(warmup=True)
    m_a = RigFlowTransformer(cfg)
    m_b = RigFlowTransformer(cfg)
    with torch.no_grad():
        m_a.out_proj.bias.fill_(1.0)
        m_b.out_proj.bias.fill_(1.0)
    ema_no_warmup = ModelEMA(m_a, decay=0.998, warmup=False)
    ema_warmup = ModelEMA(m_b, decay=0.998, warmup=True)
    with torch.no_grad():
        m_a.out_proj.bias.fill_(0.0)
        m_b.out_proj.bias.fill_(0.0)
    ema_no_warmup.update(m_a, step=1)
    ema_warmup.update(m_b, step=1)
    # Without warmup: 0.998 * 1.0 + 0.002 * 0.0 = 0.998
    assert torch.allclose(ema_no_warmup.ema.out_proj.bias, torch.full_like(m_a.out_proj.bias, 0.998), atol=1e-6)
    # With warmup: (2/11) * 1.0 + (9/11) * 0.0 ≈ 0.1818 (would erase pretrained weights!)
    assert float(ema_warmup.ema.out_proj.bias.mean().item()) < 0.20

    # 2. End-to-end --init-from run (also verifies --save-val-checkpoints, --val-step-zero, inbetween_accel)
    out_dir = tmp_path / "polish_run"
    args = parse_args(
        [
            "--data", str(SHARDS_DIR),
            "--out", str(out_dir),
            "--config", "pilot_l4",
            "--init-from", str(src_ckpt),
            "--steps", "2",
            "--batch-size", "4",
            "--num-workers", "0",
            "--lr", "1e-3",
            "--warmup-steps", "1",
            "--ema-decay", "0.998",
            "--grad-clip", "1.0",
            "--spike-grad-thresh", "0",
            "--temporal-min-T", "8",
            "--temporal-max-T", "12",
            "--val-every", "2",
            "--val-heun-steps", "4",
            "--val-step-zero",
            "--save-val-checkpoints",
            "--log-every", "1",
            "--no-wandb",
            "--resume", "none",
        ]
    )
    summary = train(args)
    assert summary["step"] == 2
    assert (out_dir / "step_000002.pt").exists()
    assert (out_dir / "previews" / "step_000000.gif").exists()
    assert (out_dir / "previews" / "step_000002.gif").exists()
    assert "inbetween_accel" in summary["val"]
    assert "inbetween_accel_mm" in summary["val"]
    assert "inbetween_accel_ratio" in summary["val"]

    latest = torch.load(out_dir / "latest.pt", map_location="cpu", weights_only=False)
    assert latest["ema"]["warmup"] is False
    assert abs(float(latest["ema"]["decay"]) - 0.998) < 1e-9
    # Both model and EMA must have initialized from EMA's 0.75 (NOT raw model's -0.50), and EMA did NOT collapse
    ema_bias = float(latest["ema"]["state_dict"]["out_proj.bias"].mean().item())
    model_bias = float(latest["model"]["out_proj.bias"].mean().item())
    assert abs(ema_bias - 0.75) < 0.01, f"EMA drifted unexpectedly from 0.75 -> {ema_bias}"
    assert abs(model_bias - 0.75) < 0.05, f"Model did not initialize from EMA 0.75 (got {model_bias})"

    # 3. Verify fallback to 'model' when source checkpoint has no 'ema' key
    src_no_ema = tmp_path / "source_model_only.pt"
    torch.save({"step": 100, "cfg": cfg.__dict__, "model": m_raw.state_dict()}, src_no_ema)
    out_dir2 = tmp_path / "polish_fallback"
    args2 = parse_args(
        [
            "--data", str(SHARDS_DIR),
            "--out", str(out_dir2),
            "--config", "pilot_l4",
            "--init-from", str(src_no_ema),
            "--steps", "1",
            "--batch-size", "4",
            "--num-workers", "0",
            "--lr", "1e-5",
            "--ema-decay", "0.998",
            "--spike-grad-thresh", "0",
            "--temporal-min-T", "8",
            "--temporal-max-T", "12",
            "--val-every", "1",
            "--val-heun-steps", "4",
            "--no-wandb",
            "--no-previews",
            "--resume", "none",
        ]
    )
    train(args2)
    latest2 = torch.load(out_dir2 / "latest.pt", map_location="cpu", weights_only=False)
    assert abs(float(latest2["ema"]["state_dict"]["out_proj.bias"].mean().item()) - (-0.50)) < 0.01


@pytest.mark.skipif(not SHARDS_DIR.exists(), reason="data/shards_sample not present")
def test_spike_grad_thresh_skips_opt_and_ema_and_logs_jsonl(tmp_path: Path) -> None:
    """Verify --spike-grad-thresh skips both optimizer.step() and ema.update() and logs skipped_spikes.jsonl."""
    from src.train import ModelEMA

    cfg = ModelConfig.from_preset("pilot_l4")
    m_src = RigFlowTransformer(cfg)
    ema_src = ModelEMA(m_src, decay=0.998, warmup=False)
    src_ckpt = tmp_path / "src_for_spike.pt"
    torch.save(
        {"step": 5000, "cfg": cfg.__dict__, "model": m_src.state_dict(), "ema": ema_src.state_dict()},
        src_ckpt,
    )

    out_dir = tmp_path / "spike_run"
    args = parse_args(
        [
            "--data", str(SHARDS_DIR),
            "--out", str(out_dir),
            "--config", "pilot_l4",
            "--init-from", str(src_ckpt),
            "--steps", "3",
            "--batch-size", "4",
            "--num-workers", "0",
            "--lr", "1e-3",
            "--ema-decay", "0.998",
            "--grad-clip", "1.0",
            "--spike-grad-thresh", "1e-6",
            "--temporal-min-T", "8",
            "--temporal-max-T", "12",
            "--val-every", "3",
            "--val-heun-steps", "4",
            "--no-wandb",
            "--no-previews",
            "--resume", "none",
        ]
    )
    summary = train(args)
    assert summary["skipped_spikes"] == 3

    # Verify BOTH model weights and EMA weights stayed bit-for-bit identical (zero updates applied!)
    latest = torch.load(out_dir / "latest.pt", map_location="cpu", weights_only=False)
    src_sd = m_src.state_dict()
    for k, v in src_sd.items():
        assert torch.equal(latest["model"][k], v), f"Model weight {k} mutated despite spike skip!"
        assert torch.equal(latest["ema"]["state_dict"][k], v), f"EMA weight {k} mutated despite spike skip!"

    # Verify skipped_spikes.jsonl schema
    spikes_file = out_dir / "skipped_spikes.jsonl"
    assert spikes_file.exists()
    lines = [json.loads(line) for line in spikes_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 3
    for i, rec in enumerate(lines, start=1):
        assert rec["step"] == i
        assert rec["T"] >= 1
        assert isinstance(rec["grad_norm"], float) and rec["grad_norm"] > 1e-6
        assert "loss_v_rot" in rec["losses"] and "loss_v_vel" in rec["losses"]
        assert "loss_fk_vel" in rec["losses"] and "loss_fk_accel" in rec["losses"]
        assert isinstance(rec["clips"], list) and len(rec["clips"]) > 0
        assert "clip_id" in rec["clips"][0] and "skeleton_id" in rec["clips"][0]


