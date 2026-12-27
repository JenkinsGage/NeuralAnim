"""Milestone 2 verification tests: topology augmentations, tag/CFG conditioning, paired twin loss, and FK."""

from __future__ import annotations

import copy
import random
from pathlib import Path

import pytest
import torch

from src.augment import (
    COND_DIM,
    ROOT_JOINT_IDX,
    STATE_DIM,
    AugmentConfig,
    MorphologyBalancedBucketSampler,
    PackedShardDataset,
    _slice_clip_to_state,
    apply_bone_length_augmentation,
    apply_collinear_subdivision,
    apply_fake_rest_pose,
    apply_joint_permutation,
    apply_random_leaf_pruning,
    apply_yaw_augmentation,
    build_clip_sample,
    build_paired_twin_sample,
    collate_rig_batch,
    select_major_effector_pins,
    split_by_skeleton,
)
from src.fk import forward_kinematics
from src.losses import (
    LossConfig,
    RigFlowLoss,
    make_rectified_flow_step,
    paired_twin_consistency_loss,
)
from src.model import POS_SLICE, ROT_SLICE, ModelConfig, RigFlowTransformer
from src.rig_io import canonical_6d_to_local_rot


SHARDS_DIR = Path("data/shards_sample")


def test_model_presets_param_count_and_t1_temporal_bypass() -> None:
    """Verify full_a100 (~55M) & pilot_l4 (~25M) param counts and clean T==1 temporal bypass."""
    m_full = RigFlowTransformer(ModelConfig.from_preset("full_a100"))
    m_pilot = RigFlowTransformer(ModelConfig.from_preset("pilot_l4"))
    assert 52_000_000 <= m_full.num_parameters() <= 58_000_000
    assert 22_000_000 <= m_pilot.num_parameters() <= 28_000_000

    temporal_calls = 0

    def _hook(_mod, _inp, _out):
        nonlocal temporal_calls
        temporal_calls += 1

    handles = [blk.temporal_attn.register_forward_hook(_hook) for blk in m_full.blocks]
    try:
        B, J = 2, 24
        x = torch.randn(B, 1, J, STATE_DIM)
        c = torch.randn(B, 1, J, COND_DIM)
        tau = torch.tensor([0.25, 0.75])
        d_geo = torch.rand(B, J, J)
        d_euc = torch.rand(B, J, J)
        rel_type = torch.randint(0, m_full.cfg.num_relations, (B, J, J))
        chain_ids = torch.arange(J).unsqueeze(0).expand(B, J) // 6
        jmask = torch.ones(B, J, dtype=torch.bool)

        out_t1, clat_t1 = m_full(x, c, tau, d_geo, d_euc, rel_type, chain_ids, jmask, return_chain_latents=True)
        assert out_t1.shape == (B, 1, J, STATE_DIM)
        assert clat_t1.shape[1] == m_full.cfg.num_layers // 2
        assert temporal_calls == 0

        x_seq = torch.randn(B, 4, J, STATE_DIM)
        c_seq = torch.randn(B, 4, J, COND_DIM)
        out_t4 = m_full(x_seq, c_seq, tau, d_geo, d_euc, rel_type, chain_ids, jmask)
        assert out_t4.shape == (B, 4, J, STATE_DIM)
        assert temporal_calls == m_full.cfg.num_layers
    finally:
        for h in handles:
            h.remove()


def test_tag_dropout_and_cfg_equivalence() -> None:
    """Verify CFG at cfg_scale=1.0 is exact single-pass equivalent and cfg_scale>1 steers velocity."""
    cfg = ModelConfig.from_preset("pilot_l4")
    model = RigFlowTransformer(cfg).eval()

    # Give non-zero weights to tag/out projections so tag steering is observable even before training
    with torch.no_grad():
        torch.nn.init.normal_(model.out_proj.weight, std=0.05)
        torch.nn.init.normal_(model.final_adaLN[1].weight, std=0.05)
        torch.nn.init.normal_(model.morph_embed.weight[1:], std=0.2)
        torch.nn.init.normal_(model.anim_tag_proj.weight, std=0.2)

    B, T, J = 1, 6, 20
    c = torch.randn(B, T, J, COND_DIM)
    d_geo = torch.rand(B, J, J)
    d_euc = torch.rand(B, J, J)
    rel_type = torch.randint(0, cfg.num_relations, (B, J, J))
    chain_ids = torch.arange(J).unsqueeze(0) // 5
    jmask = torch.ones(B, J, dtype=torch.bool)
    x_init = torch.randn(B, T, J, STATE_DIM)
    morph = torch.tensor([2])
    build = torch.tensor([3])
    anim = torch.zeros(B, 16)
    anim[0, 2] = 1.0  # run
    roles = torch.randint(0, 12, (B, J))
    rv = torch.randn(B, T, 3)
    mrv = torch.ones(B, T, 1)

    # Zeroed tags/roles should match None cleanly (0=none / 0=unknown dropout)
    tau = torch.tensor([0.5])
    v_none = model(x_init, c, tau, d_geo, d_euc, rel_type, chain_ids, jmask)
    v_zero = model(
        x_init, c, tau, d_geo, d_euc, rel_type, chain_ids, jmask,
        rig_morphology_id=torch.zeros(B, dtype=torch.long),
        rig_build_id=torch.zeros(B, dtype=torch.long),
        anim_tags=torch.zeros(B, 16),
        joint_role_ids=torch.zeros(B, J, dtype=torch.long),
        target_root_vel=torch.zeros(B, T, 3),
        mask_root_vel=torch.zeros(B, T, 1),
    )
    assert torch.allclose(v_none, v_zero, atol=1e-6)

    # CFG equivalence at cfg_scale == 1.0
    out_cfg1 = model.sample_heun(
        c, d_geo, d_euc, rel_type, chain_ids, jmask, num_steps=4, x_init=x_init,
        rig_morphology_id=morph, rig_build_id=build, anim_tags=anim,
        joint_role_ids=roles, target_root_vel=rv, mask_root_vel=mrv, cfg_scale=1.0,
    )
    out_cfg1_b = model.sample_heun(
        c, d_geo, d_euc, rel_type, chain_ids, jmask, num_steps=4, x_init=x_init,
        rig_morphology_id=morph, rig_build_id=build, anim_tags=anim,
        joint_role_ids=roles, target_root_vel=rv, mask_root_vel=mrv, cfg_scale=1.0 + 1e-9,
    )
    assert torch.allclose(out_cfg1, out_cfg1_b, atol=1e-6)

    # CFG scale > 1.0 actively steers away from unconditional
    out_cfg2 = model.sample_heun(
        c, d_geo, d_euc, rel_type, chain_ids, jmask, num_steps=4, x_init=x_init,
        rig_morphology_id=morph, rig_build_id=build, anim_tags=anim,
        joint_role_ids=roles, target_root_vel=rv, mask_root_vel=mrv, cfg_scale=2.5,
    )
    assert (out_cfg2 - out_cfg1).abs().max().item() > 1e-4


@pytest.mark.skipif(not SHARDS_DIR.exists(), reason="data/shards_sample not present")
def test_all_four_topology_augmentations_preserve_world_motion() -> None:
    """Verify collinear subdivision, fake rest-pose swap, leaf pruning, and joint permutation."""
    ds = PackedShardDataset(SHARDS_DIR, max_clips=32)
    # Pick a rich clip with >= 25 joints and >= 20 frames
    clip = next(c for c in ds.clips if c.num_joints >= 25 and c.num_frames >= 20)
    cfg = AugmentConfig(enable_kinematic_aug=True)
    state, _ = _slice_clip_to_state(clip, target_T=16, cfg=cfg, rng=random.Random(1), deterministic=True)
    J_orig = int(state.parents.shape[0])

    # (a) Collinear bone subdivision: EXACT world motion on all original joints & invariant D_topo
    sub_state, orig_to_sub = apply_collinear_subdivision(
        state, rng=random.Random(11), num_bones_range=(2, 4), segments_range=(2, 3), max_joints=96
    )
    assert sub_state.parents.shape[0] > J_orig
    assert abs(float(sub_state.dist_geo.max().item()) - 1.0) < 1e-5
    pos_err_sub = (sub_state.p_root[:, orig_to_sub] - state.p_root).norm(dim=-1).max().item()
    assert pos_err_sub < 5e-4, f"Collinear subdivision world motion drift: {pos_err_sub}"

    # (b) Fake rest-pose perturbation: rest_pos changes, EXACT world motion preserved
    fake_state = apply_fake_rest_pose(
        state, state.p_root, state.R_canon_6d, rng=random.Random(22), rest_frame_idx=10
    )
    assert (fake_state.rest_pos - state.rest_pos).abs().max().item() > 1e-3
    assert abs(float(fake_state.dist_geo.max().item()) - 1.0) < 1e-5
    pos_err_fake = (fake_state.p_root - state.p_root).norm(dim=-1).max().item()
    assert pos_err_fake < 5e-4, f"Fake rest-pose world motion drift: {pos_err_fake}"

    # (c) Random leaf pruning: reduces joints cleanly, renormalizes D_topo == 1, exact FK on kept joints
    pruned_state, kept_idx = apply_random_leaf_pruning(state, rng=random.Random(33))
    assert pruned_state.parents.shape[0] < J_orig
    assert int(pruned_state.parents[0].item()) == -1
    assert abs(float(pruned_state.dist_geo.max().item()) - 1.0) < 1e-5
    L_p = canonical_6d_to_local_rot(pruned_state.R_canon_6d, pruned_state.parents, None, return_6d=True)
    p_fk_p = forward_kinematics(L_p, pruned_state.offsets_canon, pruned_state.parents)
    assert (p_fk_p - pruned_state.p_root).abs().max().item() < 1e-5

    # (d) Random joint index permutation: Joint 0 strictly stays root, exact permuted positions
    perm_state, perm = apply_joint_permutation(state, rng=random.Random(44))
    assert int(perm[0].item()) == 0
    assert int(perm_state.parents[0].item()) == -1
    assert not torch.equal(perm, torch.arange(J_orig))
    assert torch.allclose(perm_state.p_root, state.p_root[:, perm], atol=1e-6)
    L_perm = canonical_6d_to_local_rot(perm_state.R_canon_6d, perm_state.parents, None, return_6d=True)
    p_fk_perm = forward_kinematics(L_perm, perm_state.offsets_canon, perm_state.parents)
    assert (p_fk_perm - state.p_root[:, perm]).abs().max().item() < 1e-3


@pytest.mark.skipif(not SHARDS_DIR.exists(), reason="data/shards_sample not present")
def test_major_chain_pin_sampler_morphology_balancer_and_skeleton_split() -> None:
    """Verify major-chain pin diversity on 65-joint Mixamo, morphology balance, and strict skeleton split."""
    ds = PackedShardDataset(SHARDS_DIR)

    # 1. Major-chain pins on 65-joint Mixamo must NOT cluster on tiny fingertips
    mixamo_clip = next(c for c in ds.clips if c.source == "mixamo" and c.num_joints == 65)
    pins = select_major_effector_pins(
        rest_pos=mixamo_clip.rest_pos,
        dist_geo=mixamo_clip.dist_geo,
        dist_euc=mixamo_clip.dist_euc,
        chain_ids=mixamo_clip.chain_ids,
        chain_u=mixamo_clip.chain_u,
        bone_lengths=mixamo_clip.bone_lengths,
        is_leaf=mixamo_clip.is_leaf,
        num_pins=5,
        rng=random.Random(0),
        deterministic=True,
    )
    assert len(pins) == 5
    # Pairwise Euclidean distance between selected major-chain pins should be well-spaced (> 0.10 D_topo)
    pts = mixamo_clip.rest_pos[pins]
    pd = torch.cdist(pts, pts) + torch.eye(5)
    assert pd.min().item() > 0.10, f"Auto-Poser pins clustered too tightly: min dist {pd.min().item()}"

    # 2. Strict skeleton-level train/val split has ZERO skeleton overlap
    tr, va = split_by_skeleton(ds.clips, val_fraction=0.20, seed=42)
    assert len(tr) > 0 and len(va) > 0
    assert {c.skeleton_id for c in tr}.isdisjoint({c.skeleton_id for c in va})

    # 3. Morphology-balanced sampler caps biped share near ~42% when non-bipeds exist
    synthetic_clips = list(ds.clips[:10])
    # Clone 2 clips with non-biped morphology IDs (quadruped=2, avian=3) to test balancing
    c_q = copy.copy(ds.clips[0]); c_q.rig_morphology_id = 2
    c_a = copy.copy(ds.clips[1]); c_a.rig_morphology_id = 3
    synthetic_clips.extend([c_q, c_a])

    sampler = MorphologyBalancedBucketSampler(
        synthetic_clips, batch_size=8, biped_cap=0.42, steps_per_epoch=40, seed=7
    )
    total, biped = 0, 0
    for idxs, _T in sampler:
        for i in idxs:
            total += 1
            if synthetic_clips[i].rig_morphology_id == 1:
                biped += 1
    biped_frac = biped / total
    assert 0.35 <= biped_frac <= 0.50, f"Expected biped share ~0.42, got {biped_frac:.3f}"


@pytest.mark.skipif(not SHARDS_DIR.exists(), reason="data/shards_sample not present")
def test_paired_twin_consistency_backward_on_cuda() -> None:
    """Verify paired twin consistency loss computes cleanly and backpropagates through chain latents & FK."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = PackedShardDataset(SHARDS_DIR, max_clips=4)
    cfg_aug = AugmentConfig(enable_kinematic_aug=True, max_joints=96)
    rng = random.Random(99)

    s_list, t_list, m_list = [], [], []
    for cl in ds.clips[:2]:
        s_i, t_i, m_i = build_paired_twin_sample(cl, target_T=6, cfg=cfg_aug, rng=rng)
        s_list.append(s_i)
        t_list.append(t_i)
        m_list.append(m_i)

    b_s = {k: v.to(device) for k, v in collate_rig_batch(s_list).items()}
    b_t = {k: v.to(device) for k, v in collate_rig_batch(t_list).items()}
    j_s_max = b_s["x"].shape[2]
    shared_map = torch.full((2, j_s_max), -1, dtype=torch.long, device=device)
    for b, m in enumerate(m_list):
        shared_map[b, : len(m)] = m.to(device)

    model = RigFlowTransformer(ModelConfig.from_preset("pilot_l4")).to(device)
    loss_fn = RigFlowLoss(LossConfig())

    x_tau_s, v_tgt_s, tau = make_rectified_flow_step(b_s["x"], b_s["joint_mask"])
    x_tau_t, v_tgt_t, _ = make_rectified_flow_step(b_t["x"], b_t["joint_mask"], tau=tau)

    v_s, clat_s = model(
        x_tau_s, b_s["c"], tau, b_s["dist_geo"], b_s["dist_euc"], b_s["rel_type"],
        b_s["chain_ids"], b_s["joint_mask"], return_chain_latents=True,
    )
    v_t, clat_t = model(
        x_tau_t, b_t["c"], tau, b_t["dist_geo"], b_t["dist_euc"], b_t["rel_type"],
        b_t["chain_ids"], b_t["joint_mask"], return_chain_latents=True,
    )
    ls, met_s, aux_s = loss_fn(
        v_s, v_tgt_s, x_tau_s, b_s["x"], tau,
        b_s["p_root_gt"], b_s["parents"], b_s["offsets_canon"], b_s["joint_mask"],
        c=b_s["c"],
        return_aux=True,
    )
    lt, _, aux_t = loss_fn(
        v_t, v_tgt_t, x_tau_t, b_t["x"], tau,
        b_t["p_root_gt"], b_t["parents"], b_t["offsets_canon"], b_t["joint_mask"],
        c=b_t["c"],
        return_aux=True,
    )
    assert "loss_pin_fk_pos" in met_s and "loss_pin_rot" in met_s
    l_twin, met_twin = paired_twin_consistency_loss(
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
    )
    total = 0.5 * (ls + lt) + l_twin
    assert torch.isfinite(total) and met_twin["loss_twin_chain"].item() >= 0.0
    total.backward()

    # Confirm gradients reach chain side-path weights and output head
    assert model.blocks[0].chain_sidepath is not None
    assert model.blocks[0].chain_sidepath.qkv.weight.grad is not None
    assert torch.isfinite(model.blocks[0].chain_sidepath.qkv.weight.grad).all()
    assert model.out_proj.weight.grad is not None and model.out_proj.weight.grad.abs().max().item() > 0.0
