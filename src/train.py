#!/usr/bin/env python3
"""Production trainer for the Topology-Invariant Rig Auto-Poser & In-Betweener (Milestone 3).

Supports:
  - `--config pilot_l4` (~24.3M: d_model=384, 6 layers) and `--config full_a100` (~55.6M: d_model=512, 8 layers)
  - Joint-count length bucketing (J<=32, <=64, <=96) + morphology-balanced sampling (biped capped ~42%)
  - Dual-speed batches (30% T=1, 70% T=16..64), 80/20 logit-normal + uniform tau sampling
  - BF16 autocast, optional `torch.compile`, EMA 0.999, paired twin topology consistency on 25% of batches
  - Strict skeleton-level held-out zero-shot validation reporting:
      inbetween_fk_mpjpe, autopose_pinned_err, autopose_fk_mpjpe, bone_len_drift, contact_acc
  - W&B logging (with `--no-wandb` fallback) + periodic 3D stick-figure preview renders/GIFs
  - Atomic `latest.pt` + `best_val.pt` checkpointing every 20 minutes and `--resume auto`
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch import Tensor

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.augment import (
    AugmentConfig,
    LoadedClip,
    MorphologyBalancedBucketSampler,
    PackedShardDataset,
    build_clip_sample,
    build_paired_twin_sample,
    collate_rig_batch,
    split_by_skeleton,
)
from src.fk import forward_kinematics
from src.losses import (
    LossConfig,
    RigFlowLoss,
    make_rectified_flow_step,
    paired_twin_consistency_loss,
)
from src.model import (
    COND_MASK_POS_IDX,
    COND_TARGET_POS_SLICE,
    CONTACT_SLICE,
    POS_SLICE,
    ROOT_JOINT_IDX,
    ROT_SLICE,
    ModelConfig,
    RigFlowTransformer,
)
from src.rig_io import canonical_6d_to_local_rot


# ---------------------------------------------------------------------------
# EMA helper (0.999 exponential moving average)
# ---------------------------------------------------------------------------


class ModelEMA:
    """Maintains an FP32 exponential moving average of model weights."""

    def __init__(self, model: RigFlowTransformer, decay: float = 0.999) -> None:
        self.decay = decay
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: RigFlowTransformer, step: int) -> None:
        # Warm up EMA decay early in training so early checkpoints reflect learned weights
        eff_decay = min(self.decay, (1.0 + step) / (10.0 + step))
        src_sd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            src_v = src_sd[k].detach()
            if v.dtype.is_floating_point:
                v.mul_(eff_decay).add_(src_v.to(dtype=v.dtype), alpha=1.0 - eff_decay)
            else:
                v.copy_(src_v)

    def state_dict(self) -> dict[str, Any]:
        return {"decay": self.decay, "state_dict": self.ema.state_dict()}

    def load_state_dict(self, payload: dict[str, Any]) -> None:
        self.decay = float(payload.get("decay", self.decay))
        self.ema.load_state_dict(payload["state_dict"])


# ---------------------------------------------------------------------------
# Lightweight 3D Stick-Figure Preview Renderer (pure NumPy -> RGB frames / GIF)
# ---------------------------------------------------------------------------


def _draw_line(img: np.ndarray, x0: int, y0: int, x1: int, y1: int, color: tuple[int, int, int]) -> None:
    H, W, _ = img.shape
    steps = max(abs(x1 - x0), abs(y1 - y0), 1)
    xs = np.round(np.linspace(x0, x1, steps + 1)).astype(np.int32)
    ys = np.round(np.linspace(y0, y1, steps + 1)).astype(np.int32)
    valid = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
    img[ys[valid], xs[valid]] = color


def render_stick_figure_gif(
    p_pred: Tensor,
    p_gt: Tensor,
    parents: Tensor,
    out_path: Path,
    size: int = 256,
    fps: int = 15,
) -> Path | None:
    """Render side-by-side GT (green) vs Predicted (cyan) 3D stick-figure preview GIF/PNG."""
    T, J, _ = p_pred.shape
    p_p = p_pred.detach().cpu().numpy()
    p_g = p_gt.detach().cpu().numpy()
    par = parents.detach().cpu().tolist()

    # Slight 3/4 camera yaw so depth is legible
    ang = math.radians(28.0)
    ca, sa = math.cos(ang), math.sin(ang)

    frames: list[np.ndarray] = []
    for t in range(T):
        canvas = np.full((size, size * 2, 3), 22, dtype=np.uint8)
        for panel_i, (pts, col) in enumerate(((p_g[t], (90, 230, 140)), (p_p[t], (90, 200, 255)))):
            # Project (x, y, z) -> (u, v)
            x_rot = pts[:, 0] * ca + pts[:, 2] * sa
            y_val = pts[:, 1]
            u = ((x_rot * 0.85 + 0.5) * size).astype(np.int32) + panel_i * size
            v = ((0.55 - y_val * 0.85) * size).astype(np.int32)
            for j, pj in enumerate(par):
                if pj >= 0:
                    _draw_line(canvas, int(u[pj]), int(v[pj]), int(u[j]), int(v[j]), col)
            for j in range(J):
                ux, vy = int(u[j]), int(v[j])
                if 1 <= ux < size * 2 - 1 and 1 <= vy < size - 1:
                    canvas[vy - 1 : vy + 2, ux - 1 : ux + 2] = (255, 255, 255)
        frames.append(canvas)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import imageio.v2 as imageio  # type: ignore[import-not-found]

        imageio.mimsave(out_path, frames, fps=fps, loop=0)
        return out_path
    except Exception:
        try:
            from PIL import Image  # type: ignore[import-not-found]

            pil_frames = [Image.fromarray(f) for f in frames]
            if len(pil_frames) > 1:
                pil_frames[0].save(
                    out_path, save_all=True, append_images=pil_frames[1:], duration=int(1000 / fps), loop=0
                )
            else:
                pil_frames[0].save(out_path.with_suffix(".png"))
                return out_path.with_suffix(".png")
            return out_path
        except Exception:
            return None


# ---------------------------------------------------------------------------
# Held-Out Zero-Shot Rig Validation
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_zero_shot_val(
    model: RigFlowTransformer,
    val_clips: Sequence[LoadedClip],
    aug_cfg: AugmentConfig,
    device: torch.device,
    eval_T: int = 16,
    autopose_steps: int = 6,
    inbetween_steps: int = 30,
    max_val_clips: int = 16,
    preview_out: Path | None = None,
    seed: int = 2026,
) -> dict[str, float]:
    """Held-out zero-shot rig validation reporting all 5 Milestone 3 metrics."""
    model.eval()
    subset = list(val_clips[:max_val_clips])
    if not subset:
        return {}

    # 1. Auto-Poser validation (T=1, 6-step Euler, major-chain weighted pins)
    samples_t1 = [
        build_clip_sample(c, target_T=1, cfg=aug_cfg, rng=random.Random(seed + i), deterministic=True)
        for i, c in enumerate(subset)
    ]
    b_t1 = {k: v.to(device) for k, v in collate_rig_batch(samples_t1).items()}

    with torch.amp.autocast(
        device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
    ):
        x_ap = model.sample_euler(
            c=b_t1["c"],
            d_geo=b_t1["dist_geo"],
            d_euc=b_t1["dist_euc"],
            rel_type=b_t1["rel_type"],
            chain_ids=b_t1["chain_ids"],
            joint_mask=b_t1["joint_mask"],
            num_steps=autopose_steps,
            clamp_keyframes=False,
            rig_morphology_id=b_t1["rig_morphology_id"],
            rig_build_id=b_t1["rig_build_id"],
            anim_tags=b_t1["anim_tags"],
            joint_role_ids=b_t1["joint_role_ids"],
        )

    x_ap_f = x_ap.float()
    L_ap = canonical_6d_to_local_rot(x_ap_f[..., ROT_SLICE], b_t1["parents"], Q_dcc=None, return_6d=True)
    p_ap = forward_kinematics(L_ap, b_t1["offsets_canon"].unsqueeze(1), b_t1["parents"], root_pos=None)

    child_m = b_t1["joint_mask"].clone()
    child_m[:, ROOT_JOINT_IDX] = False
    ap_err = torch.linalg.vector_norm(p_ap - b_t1["p_root_gt"], dim=-1)  # (B, 1, J)
    autopose_fk_mpjpe = float(((ap_err * child_m.unsqueeze(1)).sum() / child_m.sum().clamp(min=1)).item())

    pin_m = (b_t1["c"][..., COND_MASK_POS_IDX] > 0.5) & child_m.unsqueeze(1)
    if pin_m.any():
        autopose_pinned_err = float(((ap_err * pin_m).sum() / pin_m.sum().clamp(min=1)).item())
    else:
        autopose_pinned_err = autopose_fk_mpjpe

    # 2. In-Betweener validation (T=eval_T, 30-step Heun w/ bridge clamping)
    samples_seq = [
        build_clip_sample(c, target_T=eval_T, cfg=aug_cfg, rng=random.Random(seed + 100 + i), deterministic=True)
        for i, c in enumerate(subset)
    ]
    b_seq = {k: v.to(device) for k, v in collate_rig_batch(samples_seq).items()}

    with torch.amp.autocast(
        device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
    ):
        x_ib = model.sample_heun(
            c=b_seq["c"],
            d_geo=b_seq["dist_geo"],
            d_euc=b_seq["dist_euc"],
            rel_type=b_seq["rel_type"],
            chain_ids=b_seq["chain_ids"],
            joint_mask=b_seq["joint_mask"],
            num_steps=inbetween_steps,
            clamp_keyframes=True,
            rig_morphology_id=b_seq["rig_morphology_id"],
            rig_build_id=b_seq["rig_build_id"],
            anim_tags=b_seq["anim_tags"],
            joint_role_ids=b_seq["joint_role_ids"],
            target_root_vel=b_seq["target_root_vel"],
            mask_root_vel=b_seq["mask_root_vel"],
        )

    x_ib_f = x_ib.float()
    L_ib = canonical_6d_to_local_rot(x_ib_f[..., ROT_SLICE], b_seq["parents"], Q_dcc=None, return_6d=True)
    p_ib = forward_kinematics(L_ib, b_seq["offsets_canon"].unsqueeze(1), b_seq["parents"], root_pos=None)

    child_seq = b_seq["joint_mask"].clone()
    child_seq[:, ROOT_JOINT_IDX] = False
    ib_err = torch.linalg.vector_norm(p_ib - b_seq["p_root_gt"], dim=-1)  # (B, T, J)
    inbetween_fk_mpjpe = float(
        ((ib_err * child_seq.unsqueeze(1)).sum() / (child_seq.sum() * eval_T).clamp(min=1)).item()
    )

    # 3. Bone-length drift check across FK outputs
    max_bl_drift = 0.0
    for bi in range(len(subset)):
        J_i = subset[bi].num_joints
        p_i = b_seq["parents"][bi, :J_i]
        nr = p_i >= 0
        rest_bl = torch.linalg.vector_norm(b_seq["offsets_canon"][bi, :J_i][nr], dim=-1)
        pred_bl = torch.linalg.vector_norm(p_ib[bi, :, :J_i][:, nr] - p_ib[bi, :, :J_i][:, p_i[nr]], dim=-1)
        max_bl_drift = max(max_bl_drift, float((pred_bl - rest_bl.unsqueeze(0)).abs().max().item()))

    # 4. Contact accuracy across valid joints
    c_pred = x_ib_f[..., CONTACT_SLICE] > 0.5
    c_gt = b_seq["x"][..., CONTACT_SLICE] > 0.5
    vm = b_seq["joint_mask"].view(len(subset), 1, -1, 1)
    contact_acc = float((((c_pred == c_gt) & vm).sum() / (vm.sum() * eval_T).clamp(min=1)).item())

    if preview_out is not None:
        J0 = subset[0].num_joints
        render_stick_figure_gif(
            p_pred=p_ib[0, :, :J0],
            p_gt=b_seq["p_root_gt"][0, :, :J0],
            parents=b_seq["parents"][0, :J0],
            out_path=preview_out,
        )

    return {
        "inbetween_fk_mpjpe": inbetween_fk_mpjpe,
        "inbetween_fk_mpjpe_mm": inbetween_fk_mpjpe * 2400.0,
        "autopose_pinned_err": autopose_pinned_err,
        "autopose_pinned_err_mm": autopose_pinned_err * 2400.0,
        "autopose_fk_mpjpe": autopose_fk_mpjpe,
        "autopose_fk_mpjpe_mm": autopose_fk_mpjpe * 2400.0,
        "bone_len_drift": max_bl_drift,
        "contact_acc": contact_acc,
    }


# ---------------------------------------------------------------------------
# Atomic Checkpointing & --resume auto
# ---------------------------------------------------------------------------


def save_train_checkpoint(
    out_dir: Path,
    filename: str,
    step: int,
    model: RigFlowTransformer,
    ema: ModelEMA,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    best_val: float,
    metrics: dict[str, float],
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / filename
    tmp = out_dir / f"{filename}.tmp"
    # Unwrap torch.compile _orig_mod if present
    raw_model = getattr(model, "_orig_mod", model)
    payload = {
        "step": step,
        "best_val": best_val,
        "cfg": raw_model.cfg.__dict__,
        "model": raw_model.state_dict(),
        "ema": ema.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "metrics": metrics,
    }
    torch.save(payload, tmp)
    tmp.replace(target)
    return target


def resolve_resume_path(out_dir: Path, resume_arg: str) -> Path | None:
    if resume_arg == "none":
        return None
    if resume_arg == "auto":
        latest = out_dir / "latest.pt"
        return latest if latest.exists() else None
    p = Path(resume_arg)
    if not p.exists():
        raise FileNotFoundError(f"Checkpoint not found: {p}")
    return p


# ---------------------------------------------------------------------------
# Paired Twin Collation Helper
# ---------------------------------------------------------------------------


def _collate_twin_mappings(mappings: Sequence[Tensor], j_s_max: int) -> Tensor:
    B = len(mappings)
    out = torch.full((B, j_s_max), -1, dtype=torch.long)
    for b, m in enumerate(mappings):
        out[b, : len(m)] = m
    return out


# ---------------------------------------------------------------------------
# Main Production Training Loop
# ---------------------------------------------------------------------------


def train(args: argparse.Namespace) -> dict[str, Any]:
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"

    dataset = PackedShardDataset(args.data, max_joints=args.max_joints, min_frames=1)
    train_clips, val_clips = split_by_skeleton(dataset.clips, val_fraction=args.val_fraction, seed=args.seed)
    train_skels = {c.skeleton_id for c in train_clips}
    val_skels = {c.skeleton_id for c in val_clips}
    assert train_skels.isdisjoint(val_skels), "Skeleton leakage detected between train and val!"

    print(
        f"Device: {gpu_name} | Preset: {args.config} | "
        f"Train: {len(train_clips)} clips ({len(train_skels)} skels) | "
        f"Val: {len(val_clips)} clips ({len(val_skels)} skels)"
    )

    cfg = ModelConfig.from_preset(args.config)
    model = RigFlowTransformer(cfg).to(device)
    ema = ModelEMA(model, decay=args.ema_decay)
    print(f"RigFlowTransformer params: {model.num_parameters():,} ({model.num_parameters() / 1e6:.2f}M)")

    if args.compile and device.type == "cuda":
        model = torch.compile(model)  # type: ignore[assignment]

    aug_cfg = AugmentConfig(
        prob_single_frame=0.30,
        temporal_min_frames=args.temporal_min_T,
        temporal_max_frames=args.temporal_max_T,
        max_joints=args.max_joints,
        enable_kinematic_aug=not args.no_aug,
    )
    sampler = MorphologyBalancedBucketSampler(
        train_clips,
        batch_size=args.batch_size,
        aug_cfg=aug_cfg,
        biped_cap=args.biped_cap,
        steps_per_epoch=max(1, math.ceil(len(train_clips) / args.batch_size)),
        seed=args.seed,
    )

    loss_cfg = LossConfig(use_logit_normal_tau=True)
    loss_fn = RigFlowLoss(loss_cfg)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay
    )

    warmup_steps = min(args.warmup_steps, max(1, args.steps // 10))

    def _lr_lambda(s: int) -> float:
        if s < warmup_steps:
            return float(s + 1) / float(max(warmup_steps, 1))
        progress = float(s - warmup_steps) / float(max(args.steps - warmup_steps, 1))
        progress = min(max(progress, 0.0), 1.0)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    out_dir = Path(args.out)
    start_step = 0
    best_val = math.inf

    resume_path = resolve_resume_path(out_dir, args.resume)
    if resume_path is not None:
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        raw_model = getattr(model, "_orig_mod", model)
        raw_model.load_state_dict(ckpt["model"])
        if "ema" in ckpt:
            ema.load_state_dict(ckpt["ema"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])
        start_step = int(ckpt["step"])
        best_val = float(ckpt.get("best_val", math.inf))
        print(f"Resumed cleanly from {resume_path} at step {start_step} (best_val={best_val:.5f})")

    # Optional Weights & Biases logging
    wandb_run = None
    if not args.no_wandb:
        try:
            import wandb  # type: ignore[import-not-found]

            wandb_run = wandb.init(
                project=args.wandb_project,
                name=args.run_name or out_dir.name,
                config={**vars(args), **cfg.__dict__},
                resume="allow",
            )
        except Exception as exc:
            print(f"W&B unavailable ({exc}); continuing with local logging only.")

    step = start_step
    epoch = 0
    last_save_time = time.monotonic()
    last_metrics: dict[str, float] = {}
    last_val_metrics: dict[str, float] = {}
    rng = random.Random(args.seed + start_step)

    model.train()
    while step < args.steps:
        sampler.set_epoch(epoch)
        epoch += 1
        for clip_idxs, target_T in sampler:
            if step >= args.steps:
                break

            use_twin = (rng.random() < args.twin_prob) and (not args.no_aug)
            optimizer.zero_grad(set_to_none=True)

            if use_twin:
                s_list, t_list, map_list = [], [], []
                for idx in clip_idxs:
                    s_item, t_item, m_item = build_paired_twin_sample(
                        train_clips[idx], target_T=target_T, cfg=aug_cfg, rng=rng, apply_tag_dropout=True
                    )
                    s_list.append(s_item)
                    t_list.append(t_item)
                    map_list.append(m_item)
                b_s = {k: v.to(device, non_blocking=True) for k, v in collate_rig_batch(s_list).items()}
                b_t = {k: v.to(device, non_blocking=True) for k, v in collate_rig_batch(t_list).items()}
                shared_map = _collate_twin_mappings(map_list, b_s["x"].shape[2]).to(device)

                # Shared flow timestep tau across S and mutated twin S'
                x_tau_s, v_tgt_s, tau = make_rectified_flow_step(b_s["x"], b_s["joint_mask"], logit_normal=True)
                x_tau_t, v_tgt_t, _ = make_rectified_flow_step(b_t["x"], b_t["joint_mask"], tau=tau)

                with torch.amp.autocast(
                    device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
                ):
                    v_pred_s, clat_s = model(
                        x_tau=x_tau_s, c=b_s["c"], tau=tau,
                        d_geo=b_s["dist_geo"], d_euc=b_s["dist_euc"], rel_type=b_s["rel_type"],
                        chain_ids=b_s["chain_ids"], joint_mask=b_s["joint_mask"],
                        rig_morphology_id=b_s["rig_morphology_id"], rig_build_id=b_s["rig_build_id"],
                        anim_tags=b_s["anim_tags"], joint_role_ids=b_s["joint_role_ids"],
                        target_root_vel=b_s["target_root_vel"], mask_root_vel=b_s["mask_root_vel"],
                        return_chain_latents=True,
                    )
                    v_pred_t, clat_t = model(
                        x_tau=x_tau_t, c=b_t["c"], tau=tau,
                        d_geo=b_t["dist_geo"], d_euc=b_t["dist_euc"], rel_type=b_t["rel_type"],
                        chain_ids=b_t["chain_ids"], joint_mask=b_t["joint_mask"],
                        rig_morphology_id=b_t["rig_morphology_id"], rig_build_id=b_t["rig_build_id"],
                        anim_tags=b_t["anim_tags"], joint_role_ids=b_t["joint_role_ids"],
                        target_root_vel=b_t["target_root_vel"], mask_root_vel=b_t["mask_root_vel"],
                        return_chain_latents=True,
                    )
                    loss_s, met_s, aux_s = loss_fn(
                        v_pred_s, v_tgt_s, x_tau_s, b_s["x"], tau,
                        b_s["p_root_gt"], b_s["parents"], b_s["offsets_canon"], b_s["joint_mask"],
                        c=b_s["c"],
                        return_aux=True,
                    )
                    loss_t, _met_t, aux_t = loss_fn(
                        v_pred_t, v_tgt_t, x_tau_t, b_t["x"], tau,
                        b_t["p_root_gt"], b_t["parents"], b_t["offsets_canon"], b_t["joint_mask"],
                        c=b_t["c"],
                        return_aux=True,
                    )
                    loss_twin, met_twin = paired_twin_consistency_loss(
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
                        w_chain=loss_cfg.w_twin_chain,
                        w_traj=loss_cfg.w_twin_traj,
                    )
                    loss = 0.5 * (loss_s + loss_t) + loss_twin
                    metrics = {**met_s, **met_twin}
            else:
                samples = [
                    build_clip_sample(
                        train_clips[idx], target_T=target_T, cfg=aug_cfg, rng=rng,
                        deterministic=False, apply_tag_dropout=True,
                    )
                    for idx in clip_idxs
                ]
                batch = {k: v.to(device, non_blocking=True) for k, v in collate_rig_batch(samples).items()}
                x_tau, v_tgt, tau = make_rectified_flow_step(batch["x"], batch["joint_mask"], logit_normal=True)

                with torch.amp.autocast(
                    device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
                ):
                    v_pred = model(
                        x_tau=x_tau, c=batch["c"], tau=tau,
                        d_geo=batch["dist_geo"], d_euc=batch["dist_euc"], rel_type=batch["rel_type"],
                        chain_ids=batch["chain_ids"], joint_mask=batch["joint_mask"],
                        rig_morphology_id=batch["rig_morphology_id"], rig_build_id=batch["rig_build_id"],
                        anim_tags=batch["anim_tags"], joint_role_ids=batch["joint_role_ids"],
                        target_root_vel=batch["target_root_vel"], mask_root_vel=batch["mask_root_vel"],
                    )
                    loss, metrics = loss_fn(
                        v_pred, v_tgt, x_tau, batch["x"], tau,
                        batch["p_root_gt"], batch["parents"], batch["offsets_canon"], batch["joint_mask"],
                        c=batch["c"],
                    )

            assert torch.isfinite(loss), f"Non-finite loss at step {step + 1}"
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0).item())
            optimizer.step()
            scheduler.step()
            raw_model = getattr(model, "_orig_mod", model)
            ema.update(raw_model, step)

            step += 1
            last_metrics = {
                "step": float(step),
                "lr": float(scheduler.get_last_lr()[0]),
                "T": float(target_T),
                "twin": float(use_twin),
                "grad_norm": grad_norm,
                **{k: float(v.item()) for k, v in metrics.items()},
            }

            if step == 1 or step % args.log_every == 0 or step == args.steps:
                twin_str = f" twin={last_metrics.get('loss_twin_total', 0.0):.4f}" if use_twin else ""
                print(
                    f"[step {step:6d}/{args.steps}] T={target_T:2d} lr={last_metrics['lr']:.2e} "
                    f"loss={last_metrics['loss_total']:.4f} fk={last_metrics['loss_fk_pos']:.4f} "
                    f"mpjpe={last_metrics['fk_mpjpe_norm']*2400:.1f}mm{twin_str} gn={grad_norm:.2f}"
                )
                if wandb_run is not None:
                    wandb_run.log({f"train/{k}": v for k, v in last_metrics.items()}, step=step)

            # Periodic zero-shot held-out skeleton validation
            if step % args.val_every == 0 or step == args.steps:
                preview_path = out_dir / "previews" / f"val_step_{step:06d}.gif" if args.render_previews else None
                last_val_metrics = evaluate_zero_shot_val(
                    model=ema.ema,
                    val_clips=val_clips,
                    aug_cfg=aug_cfg,
                    device=device,
                    eval_T=min(16, args.temporal_max_T),
                    autopose_steps=6,
                    inbetween_steps=args.val_heun_steps,
                    preview_out=preview_path,
                    seed=args.seed,
                )
                print(
                    f"  [VAL step {step:6d}] "
                    f"inbetween_fk={last_val_metrics['inbetween_fk_mpjpe']:.4f} ({last_val_metrics['inbetween_fk_mpjpe_mm']:.1f}mm) | "
                    f"ap_pin={last_val_metrics['autopose_pinned_err']:.4f} ({last_val_metrics['autopose_pinned_err_mm']:.1f}mm) | "
                    f"ap_fk={last_val_metrics['autopose_fk_mpjpe']:.4f} ({last_val_metrics['autopose_fk_mpjpe_mm']:.1f}mm) | "
                    f"bl_drift={last_val_metrics['bone_len_drift']:.2e} | "
                    f"contact_acc={last_val_metrics['contact_acc']:.3f}"
                )
                if wandb_run is not None:
                    log_dict: dict[str, Any] = {f"val/{k}": v for k, v in last_val_metrics.items()}
                    if preview_path is not None and preview_path.exists():
                        import wandb  # type: ignore[import-not-found]

                        log_dict["val/preview"] = wandb.Video(str(preview_path), fps=15, format="gif")
                    wandb_run.log(log_dict, step=step)

                val_score = last_val_metrics["inbetween_fk_mpjpe"] + last_val_metrics["autopose_fk_mpjpe"]
                if val_score < best_val:
                    best_val = val_score
                    save_train_checkpoint(
                        out_dir, "best_val.pt", step, model, ema, optimizer, scheduler, best_val,
                        {**last_metrics, **last_val_metrics},
                    )
                model.train()

            # Atomic latest.pt checkpoint every 20 minutes (per AGENTS.md Hard Rule #3)
            if (time.monotonic() - last_save_time) >= args.save_interval_min * 60.0:
                save_train_checkpoint(
                    out_dir, "latest.pt", step, model, ema, optimizer, scheduler, best_val, last_metrics
                )
                last_save_time = time.monotonic()

    # Final atomic save
    save_train_checkpoint(
        out_dir, "latest.pt", step, model, ema, optimizer, scheduler, best_val,
        {**last_metrics, **last_val_metrics},
    )
    if wandb_run is not None:
        wandb_run.finish()

    summary = {"step": step, "best_val": best_val, "train": last_metrics, "val": last_val_metrics}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Production trainer for Topology-Invariant RigFlowTransformer.")
    p.add_argument("--data", type=Path, required=True, help="Directory containing packed shard_*.pt files.")
    p.add_argument("--out", type=Path, required=True, help="Output directory for checkpoints and logs.")
    p.add_argument("--config", choices=("pilot_l4", "full_a100"), default="pilot_l4")
    p.add_argument("--steps", type=int, default=100_000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--warmup-steps", type=int, default=1000)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--twin-prob", type=float, default=0.25, help="Probability of paired twin consistency batch.")
    p.add_argument("--biped-cap", type=float, default=0.42, help="Max biped share in morphology-balanced batches.")
    p.add_argument("--max-joints", type=int, default=96)
    p.add_argument("--temporal-min-T", type=int, default=16)
    p.add_argument("--temporal-max-T", type=int, default=64)
    p.add_argument("--val-fraction", type=float, default=0.10)
    p.add_argument("--val-every", type=int, default=2000)
    p.add_argument("--val-heun-steps", type=int, default=30)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--save-interval-min", type=float, default=20.0, help="Checkpoint interval in minutes (default 20).")
    p.add_argument("--resume", type=str, default="auto", help="'auto', 'none', or explicit checkpoint path.")
    p.add_argument("--compile", action="store_true", help="Enable torch.compile on CUDA.")
    p.add_argument("--no-aug", action="store_true", help="Disable online topology augmentations.")
    p.add_argument("--no-wandb", action="store_true", help="Disable W&B logging.")
    p.add_argument("--render-previews", action="store_true", help="Render 3D stick-figure preview GIFs on val.")
    p.add_argument("--wandb-project", type=str, default="neural-anim")
    p.add_argument("--run-name", type=str, default=None)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
