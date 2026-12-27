"""Rectified Flow, differentiable FK, and paired topology-invariance consistency losses.

EXPLICIT JOINT 0 CONVENTION (matching src/model.py and AGENTS.md):
  - Joint 0 (index 0) stores world root delta Delta_p_world (strictly 0 when T == 1)
    in its position slot x[..., 0, 0:3] and world canonical 6D orientation in its
    rotation slot x[..., 0, 3:9].
  - Joints j >= 1 store root-relative 3D positions in x[..., j, 0:3] and root-space
    canonical 6D orientations in x[..., j, 3:9].
  - Differentiable FK anchors Joint 0 at the origin (0, 0, 0) (`root_pos=None`) when
    reconstructing all root-relative child positions j >= 1 from predicted canonical 6D
    orientations. Joint 0's Delta_p_world is supervised directly and never injected
    into FK as a child offset.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .fk import forward_kinematics
from .model import (
    COND_MASK_POS_IDX,
    COND_MASK_ROT_IDX,
    CONTACT_SLICE,
    POS_SLICE,
    ROOT_JOINT_IDX,
    ROT_SLICE,
    VEL_SLICE,
)
from .rig_io import canonical_6d_to_local_rot


@dataclass
class LossConfig:
    """Loss weights for Masked Rectified Flow + differentiable FK + L_pin_exact + paired twin consistency."""

    w_v_pos: float = 1.0
    w_v_rot: float = 1.5
    w_v_vel: float = 0.5
    w_v_contact: float = 0.25
    pin_v_boost: float = 5.0  # 5x velocity-matching emphasis on pinned handles across all tau
    w_root_delta: float = 1.0
    w_fk_pos: float = 10.0  # Balances normalized D_topo coordinates (~0.12 std) vs unit noise
    w_fk_charb: float = 1.5  # Charbonnier L2 keeps FK gradients sharp below 50 mm
    w_pin_fk_pos: float = 60.0  # 6x tau^2-weighted L_pin_exact on FK positions at mask_pos == 1
    w_pin_fk_charb: float = 6.0  # Strong tau^2-weighted Charbonnier L2 on pinned FK handles
    w_pin_rot: float = 8.0  # Strong tau^2-weighted L_pin_exact on R_canon_6d at mask_rot == 1
    w_fk_self_cons: float = 1.5
    w_fk_vel: float = 40.0  # Raw per-frame FK diff MSE (~0.09 at step 100, balanced with w_fk_pos)
    w_fk_accel: float = 5.0  # Raw per-frame 2nd-order FK diff MSE (~0.35x of L_vel, suppresses jitter)
    w_rot_ortho: float = 0.05
    w_twin_chain: float = 0.15
    w_twin_traj: float = 0.50
    fps: float = 30.0
    use_logit_normal_tau: bool = True


def sample_flow_time(batch_size: int, device: torch.device, logit_normal: bool = True) -> Tensor:
    """Sample flow time tau in [0, 1] (80% logit-normal + 20% uniform to cover boundaries)."""
    u_unif = torch.rand((batch_size,), device=device, dtype=torch.float32)
    if logit_normal:
        u_ln = torch.sigmoid(torch.randn((batch_size,), device=device, dtype=torch.float32))
        use_unif = torch.rand((batch_size,), device=device) < 0.20
        tau = torch.where(use_unif, u_unif, u_ln)
    else:
        tau = u_unif
    return tau.clamp(1e-4, 1.0 - 1e-4)


def make_rectified_flow_step(
    x_1: Tensor,
    joint_mask: Tensor,
    tau: Tensor | None = None,
    logit_normal: bool = True,
    eps: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Construct Rectified Flow interpolation x_tau = (1 - tau) * eps + tau * x_1."""
    B, T, J, _ = x_1.shape
    device = x_1.device
    if tau is None:
        tau = sample_flow_time(B, device=device, logit_normal=logit_normal)

    noise = torch.randn_like(x_1) if eps is None else eps
    mask_f = joint_mask.view(B, 1, J, 1).to(dtype=x_1.dtype)
    noise = noise * mask_f
    x_1_m = x_1 * mask_f

    tau_view = tau.view(B, 1, 1, 1).to(dtype=x_1.dtype)
    x_tau = (1.0 - tau_view) * noise + tau_view * x_1_m
    v_target = x_1_m - noise
    return x_tau, v_target, tau


def _masked_mean(err: Tensor, mask: Tensor, eps: float = 1e-8) -> Tensor:
    m = mask.to(dtype=err.dtype)
    m_exp = torch.broadcast_to(m, err.shape)
    denom = m_exp.sum().clamp(min=eps)
    return (err * m_exp).sum() / denom


def paired_twin_consistency_loss(
    x1_hat_s: Tensor,
    x1_hat_twin: Tensor,
    p_fk_s: Tensor,
    p_fk_twin: Tensor,
    chain_latents_s: Tensor,
    chain_latents_twin: Tensor,
    chain_ids_s: Tensor,
    chain_ids_twin: Tensor,
    shared_orig_to_twin: Tensor,
    joint_mask_s: Tensor,
    tau: Tensor,
    w_chain: float = 0.15,
    w_traj: float = 0.50,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Paired Topology-Invariance Consistency Loss between clip S and mutated twin S'.

    Matches at the same flow timestep tau:
      (a) Pooled Kinematic-Chain latents (aligned per shared joint -> its chain ID in S vs S').
      (b) Predicted root-space FK trajectories on all shared child joints + Joint 0 Delta_p_world.

    Args:
        x1_hat_s: (B, T, J_s, 13) one-step clean estimate for S.
        x1_hat_twin: (B, T, J_t, 13) one-step clean estimate for twin S'.
        p_fk_s: (B, T, J_s, 3) differentiable FK positions for S (root at origin).
        p_fk_twin: (B, T, J_t, 3) differentiable FK positions for twin S' (root at origin).
        chain_latents_s: (B, L_even, T, C_s, Dc) pooled chain latents for S.
        chain_latents_twin: (B, L_even, T, C_t, Dc) pooled chain latents for S'.
        chain_ids_s: (B, J_s) int64 chain IDs for S (-1 padded).
        chain_ids_twin: (B, J_t) int64 chain IDs for S' (-1 padded).
        shared_orig_to_twin: (B, J_s) int64 mapping joint j in S -> index in S' (-1 padded).
        joint_mask_s: (B, J_s) bool valid mask for S.
        tau: (B,) shared flow timestep.
    """
    B, T, J_s, _ = p_fk_s.shape
    L_even, _, _, Dc = chain_latents_s.shape[1], chain_latents_s.shape[2], chain_latents_s.shape[3], chain_latents_s.shape[4]

    valid_shared = joint_mask_s & (shared_orig_to_twin >= 0)  # (B, J_s)
    twin_idx = shared_orig_to_twin.clamp(min=0)  # (B, J_s)

    # (a) Kinematic-Chain pooled latent consistency aligned via shared joints
    # Look up each shared joint's chain index in S and its twin joint's chain index in S'
    c_s = chain_ids_s.clamp(min=0)  # (B, J_s)
    c_t_all = chain_ids_twin.clamp(min=0)  # (B, J_t)
    c_t = torch.gather(c_t_all, dim=1, index=twin_idx)  # (B, J_s)

    idx_s = c_s.view(B, 1, 1, J_s, 1).expand(B, L_even, T, J_s, Dc)
    idx_t = c_t.view(B, 1, 1, J_s, 1).expand(B, L_even, T, J_s, Dc)

    lat_s = torch.gather(chain_latents_s.float(), dim=3, index=idx_s)  # (B, L_even, T, J_s, Dc)
    lat_t = torch.gather(chain_latents_twin.float(), dim=3, index=idx_t)

    # Symmetric MSE (both S and S' receive gradients toward a shared topology-invariant manifold)
    chain_mask = valid_shared.view(B, 1, 1, J_s, 1)
    loss_twin_chain = _masked_mean((lat_s - lat_t) ** 2, chain_mask)

    # (b) Root-space trajectory consistency on shared joints (weighted by tau^2)
    tau_w = (tau.float() ** 2).view(B, 1, 1, 1)
    pos_gather = twin_idx.view(B, 1, J_s, 1).expand(B, T, J_s, 3)
    p_fk_twin_aligned = torch.gather(p_fk_twin.float(), dim=2, index=pos_gather)  # (B, T, J_s, 3)

    child_shared = valid_shared.clone()
    child_shared[:, ROOT_JOINT_IDX] = False
    traj_sq = tau_w * ((p_fk_s.float() - p_fk_twin_aligned) ** 2)
    loss_twin_child_traj = _masked_mean(traj_sq, child_shared.view(B, 1, J_s, 1))

    # Also match Joint 0 world root delta Delta_p_world between S and S'
    rd_s = x1_hat_s.float()[:, :, ROOT_JOINT_IDX, POS_SLICE]
    rd_t = x1_hat_twin.float()[:, :, ROOT_JOINT_IDX, POS_SLICE]
    loss_twin_root = (tau_w.squeeze(-2) * ((rd_s - rd_t) ** 2)).mean()
    loss_twin_traj = loss_twin_child_traj + loss_twin_root

    total = w_chain * loss_twin_chain + w_traj * loss_twin_traj
    return total, {
        "loss_twin_total": total.detach(),
        "loss_twin_chain": loss_twin_chain.detach(),
        "loss_twin_traj": loss_twin_traj.detach(),
    }


class RigFlowLoss(nn.Module):
    """Unified Rectified Flow + differentiable PyTorch FK loss with explicit Joint 0 split."""

    def __init__(self, cfg: LossConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or LossConfig()

    def forward(
        self,
        v_pred: Tensor,
        v_target: Tensor,
        x_tau: Tensor,
        x_1: Tensor,
        tau: Tensor,
        p_root_gt: Tensor,
        parents: Tensor,
        offsets_canon: Tensor,
        joint_mask: Tensor,
        c: Tensor | None = None,
        return_aux: bool = False,
    ) -> tuple[Tensor, dict[str, Tensor]] | tuple[Tensor, dict[str, Tensor], dict[str, Tensor]]:
        B, T, J, _ = v_pred.shape
        device = v_pred.device

        vp = v_pred.float()
        vt = v_target.float()
        xt = x_tau.float()
        x1 = x_1.float()
        tau_f = tau.float().view(B, 1, 1, 1)

        valid_mask = joint_mask.view(B, 1, J, 1)
        child_mask = joint_mask.clone()
        child_mask[:, ROOT_JOINT_IDX] = False
        child_mask_4d = child_mask.view(B, 1, J, 1)

        # Optional conditioning pin masks for L_pin_exact
        if c is not None:
            pin_pos_mask = (c[..., COND_MASK_POS_IDX : COND_MASK_POS_IDX + 1] > 0.5) & child_mask_4d
            pin_rot_mask = (c[..., COND_MASK_ROT_IDX : COND_MASK_ROT_IDX + 1] > 0.5) & valid_mask
        else:
            pin_pos_mask = torch.zeros((B, T, J, 1), dtype=torch.bool, device=device)
            pin_rot_mask = torch.zeros((B, T, J, 1), dtype=torch.bool, device=device)

        has_pin_pos = bool(pin_pos_mask.any().item())
        has_pin_rot = bool(pin_rot_mask.any().item())

        # 1. Velocity matching losses (with pin_v_boost on constrained handles across all tau)
        v_sq = (vp - vt) ** 2
        if has_pin_pos:
            pos_w = child_mask_4d.float() * (1.0 + (self.cfg.pin_v_boost - 1.0) * pin_pos_mask.float())
            loss_v_child_pos = (v_sq[..., POS_SLICE] * pos_w).sum() / (pos_w.sum() * 3.0).clamp(min=1e-8)
        else:
            loss_v_child_pos = _masked_mean(v_sq[..., POS_SLICE], child_mask_4d)

        loss_v_root_delta = F.mse_loss(
            vp[:, :, ROOT_JOINT_IDX, POS_SLICE], vt[:, :, ROOT_JOINT_IDX, POS_SLICE]
        )

        if has_pin_rot:
            rot_w = valid_mask.float() * (1.0 + (self.cfg.pin_v_boost - 1.0) * pin_rot_mask.float())
            loss_v_rot = (v_sq[..., ROT_SLICE] * rot_w).sum() / (rot_w.sum() * 6.0).clamp(min=1e-8)
        else:
            loss_v_rot = _masked_mean(v_sq[..., ROT_SLICE], valid_mask)

        loss_v_vel = _masked_mean(v_sq[..., VEL_SLICE], valid_mask)
        loss_v_contact = _masked_mean(v_sq[..., CONTACT_SLICE], valid_mask)

        # 2. One-step clean estimate x_1_hat = x_tau + (1 - tau) * v_pred
        x1_hat = xt + (1.0 - tau_f) * vp

        tau_w = tau_f ** 2
        root_delta_gt = x1[:, :, ROOT_JOINT_IDX, POS_SLICE]
        if T == 1:
            root_delta_gt = torch.zeros_like(root_delta_gt)
        loss_root_delta_x1 = (
            tau_w.squeeze(-2) * ((x1_hat[:, :, ROOT_JOINT_IDX, POS_SLICE] - root_delta_gt) ** 2)
        ).mean()

        # 3. Differentiable PyTorch FK (Joint 0 anchored at origin for all root-relative child positions)
        R_canon_6d_hat = x1_hat[..., ROT_SLICE]
        L_canon_6d_hat = canonical_6d_to_local_rot(
            R_canon_6d_hat, parents, Q_dcc=None, return_6d=True
        )
        p_fk_hat = forward_kinematics(
            local_rot_6d=L_canon_6d_hat,
            rest_offsets=offsets_canon.float().unsqueeze(1),
            parents=parents,
            root_pos=None,
        )

        p_gt = p_root_gt.float()
        fk_diff = p_fk_hat - p_gt
        fk_sq = fk_diff ** 2
        fk_charb = torch.sqrt(fk_sq.sum(dim=-1, keepdim=True) + 1e-6) - 1e-3

        loss_fk_pos = _masked_mean(tau_w * fk_sq, child_mask_4d)
        loss_fk_charb = _masked_mean(tau_w * fk_charb, child_mask_4d)
        loss_fk_self_cons = _masked_mean(
            tau_w * ((x1_hat[..., POS_SLICE] - p_fk_hat.detach()) ** 2), child_mask_4d
        )

        # 3b. Strong tau^2-weighted L_pin_exact directly on FK positions (mask_pos==1) & R_canon (mask_rot==1)
        if has_pin_pos:
            loss_pin_fk_pos = _masked_mean(tau_w * fk_sq, pin_pos_mask)
            loss_pin_fk_charb = _masked_mean(tau_w * fk_charb, pin_pos_mask)
        else:
            loss_pin_fk_pos = torch.zeros((), device=device, dtype=torch.float32)
            loss_pin_fk_charb = torch.zeros((), device=device, dtype=torch.float32)

        if has_pin_rot:
            rot_sq = (R_canon_6d_hat - x1[..., ROT_SLICE]) ** 2
            loss_pin_rot = _masked_mean(tau_w * rot_sq, pin_rot_mask)
        else:
            loss_pin_rot = torch.zeros((), device=device, dtype=torch.float32)

        # 4. Temporal FK velocity (T > 1) and 2nd-order acceleration (T >= 3) on raw per-frame diffs
        #    (no * fps before squaring, avoiding the 900x MSE inflation at 30 FPS)
        if T > 1:
            vel_fk_hat = p_fk_hat[:, 1:] - p_fk_hat[:, :-1]
            vel_fk_gt = p_gt[:, 1:] - p_gt[:, :-1]
            loss_fk_vel = _masked_mean(tau_w * ((vel_fk_hat - vel_fk_gt) ** 2), child_mask_4d)
        else:
            loss_fk_vel = torch.zeros((), device=device, dtype=torch.float32)

        if T >= 3:
            accel_fk_hat = p_fk_hat[:, 2:] - 2.0 * p_fk_hat[:, 1:-1] + p_fk_hat[:, :-2]
            accel_fk_gt = p_gt[:, 2:] - 2.0 * p_gt[:, 1:-1] + p_gt[:, :-2]
            loss_fk_accel = _masked_mean(tau_w * ((accel_fk_hat - accel_fk_gt) ** 2), child_mask_4d)
        else:
            loss_fk_accel = torch.zeros((), device=device, dtype=torch.float32)

        # 5. Soft 6D orthonormality regularization
        a1 = R_canon_6d_hat[..., 0:3]
        a2 = R_canon_6d_hat[..., 3:6]
        n1_err = (torch.linalg.vector_norm(a1, dim=-1, keepdim=True) - 1.0) ** 2
        n2_err = (torch.linalg.vector_norm(a2, dim=-1, keepdim=True) - 1.0) ** 2
        dot_err = ((a1 * a2).sum(dim=-1, keepdim=True)) ** 2
        loss_rot_ortho = _masked_mean(tau_w * (n1_err + n2_err + dot_err), valid_mask)

        # When T == 1, v_root is identically 0; down-weight vel channel so T=1 focuses on pose & FK pins
        w_v_vel_eff = self.cfg.w_v_vel if T > 1 else 0.05

        total = (
            self.cfg.w_v_pos * loss_v_child_pos
            + self.cfg.w_root_delta * (loss_v_root_delta + loss_root_delta_x1)
            + self.cfg.w_v_rot * loss_v_rot
            + w_v_vel_eff * loss_v_vel
            + self.cfg.w_v_contact * loss_v_contact
            + self.cfg.w_fk_pos * loss_fk_pos
            + self.cfg.w_fk_charb * loss_fk_charb
            + self.cfg.w_pin_fk_pos * loss_pin_fk_pos
            + self.cfg.w_pin_fk_charb * loss_pin_fk_charb
            + self.cfg.w_pin_rot * loss_pin_rot
            + self.cfg.w_fk_self_cons * loss_fk_self_cons
            + self.cfg.w_fk_vel * loss_fk_vel
            + self.cfg.w_fk_accel * loss_fk_accel
            + self.cfg.w_rot_ortho * loss_rot_ortho
        )

        with torch.no_grad():
            fk_dist = torch.linalg.vector_norm(fk_diff, dim=-1, keepdim=True)
            fk_mpjpe_norm = _masked_mean(fk_dist, child_mask_4d)
            pin_fk_mpjpe_norm = (
                _masked_mean(fk_dist, pin_pos_mask) if has_pin_pos else fk_mpjpe_norm
            )

        metrics = {
            "loss_total": total.detach(),
            "loss_v_child_pos": loss_v_child_pos.detach(),
            "loss_v_root_delta": loss_v_root_delta.detach(),
            "loss_v_rot": loss_v_rot.detach(),
            "loss_v_vel": loss_v_vel.detach(),
            "loss_v_contact": loss_v_contact.detach(),
            "loss_fk_pos": loss_fk_pos.detach(),
            "loss_pin_fk_pos": loss_pin_fk_pos.detach(),
            "loss_pin_rot": loss_pin_rot.detach(),
            "loss_fk_self_cons": loss_fk_self_cons.detach(),
            "loss_fk_vel": loss_fk_vel.detach(),
            "loss_fk_accel": loss_fk_accel.detach(),
            "loss_root_delta_x1": loss_root_delta_x1.detach(),
            "fk_mpjpe_norm": fk_mpjpe_norm.detach(),
            "pin_fk_mpjpe_norm": pin_fk_mpjpe_norm.detach(),
        }
        if return_aux:
            return total, metrics, {"x1_hat": x1_hat, "p_fk_hat": p_fk_hat}
        return total, metrics
