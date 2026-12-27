"""Real-time Auto-Poser (T=1), offline In-Betweener (T=16..120), DLS IK, and seamless looping.

Components:
  - `damped_least_squares_ik`: Fast 4-iteration analytical Damped Least-Squares IK operating
    strictly in SO(3) local rotations (exact bone-length invariance, <1.0 mm pin snapping).
  - `AutoPoserEngine`: Real-time T=1 inference with cached static rig context, CUDA Graph
    Native BF16 (4-6 cold / 2-3 warm-started steps), and DLS IK pin/contact snapping.
  - `InBetweenerEngine`: Offline 30-50 step Heun solver with replacement bridge hard-clamping,
    optional CFG over rig/anim/root_vel tags, DLS IK contact cleanup, and `generate_seamless_loop()`.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from .fk import (
    accumulate_rotations,
    forward_kinematics,
    forward_kinematics_rotmat,
    rot6d_to_rotmat,
    rotmat_to_quat,
    rotmat_to_rot6d,
)
from .model import (
    COND_DIM,
    CONTACT_SLICE,
    POS_SLICE,
    ROOT_JOINT_IDX,
    ROT_SLICE,
    STATE_DIM,
    VEL_SLICE,
    RigFlowTransformer,
    RigStaticContext,
)
from .rig_io import (
    RigTopology,
    canonical_6d_to_local_rot,
    compute_joint_relations,
    local_rot_to_canonical_6d,
)


# ---------------------------------------------------------------------------
# Fast Analytical SO(3) Damped Least-Squares (DLS) IK
# ---------------------------------------------------------------------------


def _so3_exp(omega: Tensor, eps: float = 1e-8) -> Tensor:
    """Rodrigues exponential map from axis-angle vectors (..., 3) to SO(3) matrices (..., 3, 3)."""
    theta = torch.linalg.vector_norm(omega, dim=-1, keepdim=True)  # (..., 1)
    half_sq = theta * theta
    # Taylor fallback near theta = 0 for exact smoothness
    sin_term = torch.where(theta > 1e-4, torch.sin(theta) / theta.clamp(min=eps), 1.0 - half_sq / 6.0)
    cos_term = torch.where(
        theta > 1e-4, (1.0 - torch.cos(theta)) / half_sq.clamp(min=eps), 0.5 - half_sq / 24.0
    )

    wx, wy, wz = omega.unbind(dim=-1)
    zero = torch.zeros_like(wx)
    K = torch.stack(
        [
            torch.stack([zero, -wz, wy], dim=-1),
            torch.stack([wz, zero, -wx], dim=-1),
            torch.stack([-wy, wx, zero], dim=-1),
        ],
        dim=-2,
    )
    eye = torch.eye(3, dtype=omega.dtype, device=omega.device).expand_as(K)
    return eye + sin_term.unsqueeze(-1) * K + cos_term.unsqueeze(-1) * torch.matmul(K, K)


def _so3_log(R: Tensor, eps: float = 1e-8) -> Tensor:
    """Logarithm map from SO(3) matrices (..., 3, 3) to minimal axis-angle vectors (..., 3).

    Uses Shepperd's quaternion conversion + 2 * atan2(||q_xyz||, q_w) so precision stays
    near float32 machine epsilon everywhere, including theta -> 0 and theta -> pi.
    """
    q = rotmat_to_quat(R, order="wxyz", eps=eps)  # (..., 4) with w >= 0
    w = q[..., 0:1]
    xyz = q[..., 1:4]
    sin_half = torch.linalg.vector_norm(xyz, dim=-1, keepdim=True)
    theta = 2.0 * torch.atan2(sin_half, w)  # (..., 1) in [0, pi]
    scale = torch.where(sin_half > 1e-5, theta / sin_half.clamp(min=eps), 2.0 / w.clamp(min=eps))
    return xyz * scale


def _build_ancestor_mask(parents: list[int], lock_root_rot: bool, device: torch.device) -> Tensor:
    """Build (J, J) float32 ancestor matrix where M[e, a] = 1 iff a is a strict ancestor of e."""
    J = len(parents)
    mat = torch.zeros((J, J), dtype=torch.float32)
    for j in range(J):
        cur = parents[j]
        while cur >= 0:
            if not (lock_root_rot and cur == ROOT_JOINT_IDX):
                mat[j, cur] = 1.0
            cur = parents[cur]
    return mat.to(device=device)


@torch.no_grad()
def damped_least_squares_ik(
    local_rotmats: Tensor,
    offsets_canon: Tensor,
    parents: Tensor | list[int],
    target_positions: Tensor,
    pin_mask: Tensor,
    num_iters: int = 4,
    damping: float = 1e-3,
    max_step_rad: float = 0.5,
    lock_root_rot: bool = False,
) -> tuple[Tensor, Tensor]:
    """Vectorized analytical Damped Least-Squares IK on SO(3) local rotations (exact bone lengths).

    Args:
        local_rotmats: (T, J, 3, 3) or (J, 3, 3) initial canonical parent-local rotations.
        offsets_canon: (J, 3) rest offsets in parent canonical frame.
        parents: (J,) parent indices (-1 for root at index 0).
        target_positions: (T, J, 3) or (J, 3) desired root-relative 3D positions for pinned joints.
        pin_mask: (T, J) or (J,) boolean mask of active position pins (handles & active contacts).
        num_iters: Number of Gauss-Newton / DLS iterations (default 4).
        damping: Tikhonov damping lambda (regularization lambda^2 * I).
        max_step_rad: Per-iteration angular clamp per joint in radians.
        lock_root_rot: If True, do not adjust Joint 0 orientation during IK.

    Returns:
        (updated_local_rotmats, updated_p_root) matching input leading shape.
    """
    orig_device = local_rotmats.device
    orig_dtype = local_rotmats.dtype
    squeeze_t = local_rotmats.ndim == 3

    # Tiny 3P x 3P linear solves and short FK chains run ~10x faster on CPU (zero WDDM launch overhead)
    work_device = torch.device("cpu")
    if squeeze_t:
        L = local_rotmats.unsqueeze(0).to(device=work_device, dtype=torch.float32).clone()
        targets = target_positions.unsqueeze(0).to(device=work_device, dtype=torch.float32)
        pmask = pin_mask.unsqueeze(0).to(device=work_device, dtype=torch.bool)
    else:
        L = local_rotmats.to(device=work_device, dtype=torch.float32).clone()
        targets = target_positions.to(device=work_device, dtype=torch.float32)
        pmask = pin_mask.to(device=work_device, dtype=torch.bool)

    T, J, _, _ = L.shape
    off = offsets_canon.to(device=work_device, dtype=torch.float32)
    p_list = parents.detach().cpu().tolist() if isinstance(parents, Tensor) else [int(x) for x in parents]
    p_tensor = torch.tensor(p_list, dtype=torch.long, device=work_device)
    p_clamped = p_tensor.clamp(min=0)
    is_root = (p_tensor == -1).view(J, 1, 1)
    eye = torch.eye(3, dtype=torch.float32, device=work_device).unsqueeze(0)

    anc_mask = _build_ancestor_mask(p_list, lock_root_rot=lock_root_rot, device=work_device)  # (J, J)
    lam_sq = float(damping) ** 2

    from .fk import compute_fk_levels

    fk_levels = compute_fk_levels(p_tensor, device=work_device)

    for t in range(T):
        pinned = [e for e in pmask[t].nonzero(as_tuple=False).reshape(-1).tolist() if e != ROOT_JOINT_IDX]
        if not pinned:
            continue

        P = len(pinned)
        pin_idx = torch.tensor(pinned, dtype=torch.long, device=work_device)
        anc_p = anc_mask[pin_idx]  # (P, J)
        L_t = L[t]
        tgt_p = targets[t, pin_idx]  # (P, 3)

        for _ in range(num_iters):
            pos, world_rot = forward_kinematics_rotmat(L_t, off, fk_levels, return_rotmats=True)
            res = (tgt_p - pos[pin_idx]).reshape(-1)  # (3P,)
            if float(res.norm().item()) < 1e-6:
                break

            # Vectorized geometric Jacobian: r[e, a] = pos[e] - pos[a] -> (P, J, 3)
            r = pos[pin_idx].unsqueeze(1) - pos.unsqueeze(0)  # (P, J, 3)
            r = r * anc_p.unsqueeze(-1)
            rx, ry, rz = r[..., 0], r[..., 1], r[..., 2]
            zero = torch.zeros_like(rx)
            # -[r]_x of shape (P, J, 3, 3) -> permute to (P, 3, J, 3) -> reshape (3P, 3J)
            skew = torch.stack(
                [
                    torch.stack([zero, rz, -ry], dim=-1),
                    torch.stack([-rz, zero, rx], dim=-1),
                    torch.stack([ry, -rx, zero], dim=-1),
                ],
                dim=-2,
            )  # (P, J, 3, 3)
            J_ik = skew.permute(0, 2, 1, 3).reshape(3 * P, 3 * J)

            JJt = torch.matmul(J_ik, J_ik.T)
            JJt.diagonal().add_(lam_sq)
            y = torch.linalg.solve(JJt, res)
            d_omega = torch.matmul(J_ik.T, y).reshape(J, 3)

            norms = torch.linalg.vector_norm(d_omega, dim=-1, keepdim=True)
            d_omega = d_omega * (max_step_rad / norms.clamp(min=1e-8)).clamp(max=1.0)

            dR_world = _so3_exp(d_omega)
            R_parent = torch.where(is_root, eye, world_rot[p_clamped])
            dR_local = torch.matmul(R_parent.transpose(-1, -2), torch.matmul(dR_world, R_parent))
            L_t = torch.matmul(dR_local, L_t)

        L[t] = L_t

    final_pos = forward_kinematics_rotmat(L, off, fk_levels)
    if squeeze_t:
        return (
            L[0].to(device=orig_device, dtype=orig_dtype),
            final_pos[0].to(device=orig_device, dtype=orig_dtype),
        )
    return (
        L.to(device=orig_device, dtype=orig_dtype),
        final_pos.to(device=orig_device, dtype=orig_dtype),
    )


# ---------------------------------------------------------------------------
# Auto-Poser Engine (T=1, Real-Time <33ms w/ CUDA Graph Native BF16 + DLS IK)
# ---------------------------------------------------------------------------


class AutoPoserEngine:
    """Real-time T=1 Auto-Poser with cached rig context, CUDA Graph BF16, and DLS IK."""

    def __init__(
        self,
        model: RigFlowTransformer,
        topo: RigTopology,
        device: torch.device | str | None = None,
        rig_morphology_id: int = 0,
        rig_build_id: int = 0,
        joint_role_ids: Tensor | None = None,
        use_cuda_graph: bool = True,
    ) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.topo = topo.to(self.device)
        self.J = topo.num_joints
        self.use_bf16 = self.device.type == "cuda"
        self.dtype = torch.bfloat16 if self.use_bf16 else torch.float32

        # Keep an inference copy in native BF16 on CUDA for zero-overhead CUDA Graph capture
        self.model = model.to(device=self.device, dtype=self.dtype).eval()

        self.d_geo = self.topo.dist_geo.unsqueeze(0).to(dtype=self.dtype)
        self.d_euc = torch.cdist(self.topo.rest_pos, self.topo.rest_pos, p=2).unsqueeze(0).to(dtype=self.dtype)
        self.rel_type = compute_joint_relations(self.topo.parents).unsqueeze(0).to(device=self.device)
        self.chain_ids = self.topo.chain_ids.unsqueeze(0).to(device=self.device)
        self.joint_mask = torch.ones((1, self.J), dtype=torch.bool, device=self.device)
        self.max_chains = max(1, int(self.topo.num_chains))

        self.morph_id = torch.tensor([rig_morphology_id], dtype=torch.long, device=self.device)
        self.build_id = torch.tensor([rig_build_id], dtype=torch.long, device=self.device)
        self.role_ids = (
            joint_role_ids.to(device=self.device, dtype=torch.long).unsqueeze(0)
            if joint_role_ids is not None
            else torch.zeros((1, self.J), dtype=torch.long, device=self.device)
        )

        # Static conditioning prefix [rest_pos(3), bone_len(1), is_root(1), is_leaf(1), chain_u(1)]
        self.static_feat = torch.cat(
            [
                self.topo.rest_pos,
                self.topo.bone_lengths.unsqueeze(-1),
                self.topo.is_root.unsqueeze(-1),
                self.topo.is_leaf.unsqueeze(-1),
                self.topo.chain_u.unsqueeze(-1),
            ],
            dim=-1,
        ).to(dtype=self.dtype)  # (J, 7)

        # Precompute static rig embeddings, attention bias, and chain matrices ONCE
        with torch.no_grad():
            self.static_ctx: RigStaticContext = self.model.precompute_static_context(
                rest_feat=self.static_feat.unsqueeze(0),
                d_geo=self.d_geo,
                d_euc=self.d_euc,
                rel_type=self.rel_type,
                chain_ids=self.chain_ids,
                joint_mask=self.joint_mask,
                joint_role_ids=self.role_ids,
                max_chains=self.max_chains,
            )

        self._prev_state: Tensor | None = None
        self._graph: torch.cuda.CUDAGraph | None = None
        self._g_x: Tensor | None = None
        self._g_c: Tensor | None = None
        self._g_tau: Tensor | None = None
        self._g_out: Tensor | None = None

        if use_cuda_graph and self.device.type == "cuda":
            self._capture_cuda_graph()

    def _capture_cuda_graph(self) -> None:
        self._g_x = torch.zeros((1, 1, self.J, STATE_DIM), device=self.device, dtype=self.dtype)
        self._g_c = torch.zeros((1, 1, self.J, COND_DIM), device=self.device, dtype=self.dtype)
        self._g_tau = torch.zeros((1,), device=self.device, dtype=torch.float32)

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s), torch.no_grad():
            for _ in range(5):
                _ = self.model(
                    self._g_x, self._g_c, self._g_tau,
                    self.d_geo, self.d_euc, self.rel_type, self.chain_ids, self.joint_mask,
                    max_chains=self.max_chains,
                    rig_morphology_id=self.morph_id,
                    rig_build_id=self.build_id,
                    joint_role_ids=self.role_ids,
                    static_ctx=self.static_ctx,
                )
        torch.cuda.current_stream().wait_stream(s)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g), torch.no_grad():
            self._g_out = self.model(
                self._g_x, self._g_c, self._g_tau,
                self.d_geo, self.d_euc, self.rel_type, self.chain_ids, self.joint_mask,
                max_chains=self.max_chains,
                rig_morphology_id=self.morph_id,
                rig_build_id=self.build_id,
                joint_role_ids=self.role_ids,
                static_ctx=self.static_ctx,
            )
        torch.cuda.synchronize()
        self._graph = g

    def _step_velocity(self, x: Tensor, c: Tensor, tau_val: float) -> Tensor:
        if self._graph is not None:
            assert self._g_x is not None and self._g_c is not None and self._g_tau is not None and self._g_out is not None
            self._g_x.copy_(x)
            self._g_c.copy_(c)
            self._g_tau.fill_(tau_val)
            self._graph.replay()
            return self._g_out
        tau_t = torch.tensor([tau_val], device=self.device, dtype=torch.float32)
        return self.model(
            x, c, tau_t,
            self.d_geo, self.d_euc, self.rel_type, self.chain_ids, self.joint_mask,
            max_chains=self.max_chains,
            rig_morphology_id=self.morph_id,
            rig_build_id=self.build_id,
            joint_role_ids=self.role_ids,
            static_ctx=self.static_ctx,
        )

    def reset_warm_start(self) -> None:
        self._prev_state = None

    @torch.no_grad()
    def pose(
        self,
        pin_positions: Tensor,
        pin_mask: Tensor,
        pin_rotations_6d: Tensor | None = None,
        pin_rot_mask: Tensor | None = None,
        contact_floor_y: float | None = None,
        warm_start: bool = True,
        cold_steps: int = 4,
        warm_steps: int = 2,
        warm_tau_start: float = 0.65,
        apply_ik: bool = True,
        ik_iters: int = 4,
        ik_damping: float = 1e-3,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Solve a single T=1 Auto-Poser frame in real time (<33ms budget on RTX 3070 Ti)."""
        t0 = time.perf_counter()

        pin_pos = pin_positions.to(device=self.device, dtype=self.dtype).reshape(self.J, 3)
        p_mask = pin_mask.to(device=self.device, dtype=self.dtype).reshape(self.J, 1)
        if pin_rotations_6d is not None and pin_rot_mask is not None:
            pin_rot = pin_rotations_6d.to(device=self.device, dtype=self.dtype).reshape(self.J, 6)
            r_mask = pin_rot_mask.to(device=self.device, dtype=self.dtype).reshape(self.J, 1)
        else:
            pin_rot = torch.zeros((self.J, 6), device=self.device, dtype=self.dtype)
            r_mask = torch.zeros((self.J, 1), device=self.device, dtype=self.dtype)

        kf_mask = torch.zeros((self.J, 1), device=self.device, dtype=self.dtype)
        c = torch.cat(
            [self.static_feat, p_mask, r_mask, kf_mask, pin_pos * p_mask, pin_rot * r_mask], dim=-1
        ).view(1, 1, self.J, COND_DIM)

        gen = torch.Generator(device=self.device).manual_seed(seed) if seed is not None else None
        eps = torch.randn((1, 1, self.J, STATE_DIM), device=self.device, dtype=self.dtype, generator=gen)

        if warm_start and self._prev_state is not None:
            tau_start = float(warm_tau_start)
            num_steps = int(warm_steps)
            x = (1.0 - tau_start) * eps + tau_start * self._prev_state
        else:
            tau_start = 0.0
            num_steps = int(cold_steps)
            x = eps

        dt = (1.0 - tau_start) / float(num_steps)
        for s_idx in range(num_steps):
            tau_val = tau_start + s_idx * dt
            v = self._step_velocity(x, c, tau_val)
            x = x + dt * v

        # Explicit Joint 0 convention: world root delta is strictly 0 when T == 1
        x[:, 0, ROOT_JOINT_IDX, POS_SLICE] = 0.0
        self._prev_state = x.clone()

        x_f = x[0, 0].float()
        R_canon_6d = x_f[:, ROT_SLICE]
        contact = x_f[:, CONTACT_SLICE]

        L_canon = canonical_6d_to_local_rot(R_canon_6d, self.topo.parents, Q_dcc=None, return_6d=False)
        p_root = forward_kinematics_rotmat(L_canon, self.topo.offsets_canon, self.topo.fk_levels)

        # Fast 4-iteration DLS IK snapping for pinned handles & active contacts
        if apply_ik:
            ik_mask = p_mask.squeeze(-1) > 0.5
            ik_targets = pin_pos.float().clone()
            if contact_floor_y is not None:
                active_contact = (contact.squeeze(-1) > 0.5) & (self.topo.is_leaf > 0.5) & (~ik_mask)
                if active_contact.any():
                    contact_tgt = p_root.clone()
                    contact_tgt[:, 1] = float(contact_floor_y)
                    ik_targets = torch.where(active_contact.unsqueeze(-1), contact_tgt, ik_targets)
                    ik_mask = ik_mask | active_contact

            if ik_mask.any():
                L_canon, p_root = damped_least_squares_ik(
                    local_rotmats=L_canon,
                    offsets_canon=self.topo.offsets_canon,
                    parents=self.topo.parents,
                    target_positions=ik_targets,
                    pin_mask=ik_mask,
                    num_iters=ik_iters,
                    damping=ik_damping,
                    lock_root_rot=bool(r_mask[ROOT_JOINT_IDX].item() > 0.5),
                )
                R_canon_6d = local_rot_to_canonical_6d(L_canon, self.topo.fk_levels, Q_dcc=None)

        L_dcc = canonical_6d_to_local_rot(R_canon_6d, self.topo.parents, Q_dcc=self.topo.Q_dcc, return_6d=False)

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "p_root": p_root,
            "R_canon_6d": R_canon_6d,
            "L_canon_rotmat": L_canon,
            "L_dcc_rotmat": L_dcc,
            "contact": contact,
            "latency_ms": latency_ms,
        }


# ---------------------------------------------------------------------------
# In-Betweener Engine (T=16..120, Offline Heun + CFG + DLS Contact Cleanup + Seamless Loop)
# ---------------------------------------------------------------------------


def _cleanup_contacts_with_ik(
    L_canon: Tensor,
    p_root: Tensor,
    root_pos: Tensor,
    contact: Tensor,
    offsets_canon: Tensor,
    parents: Tensor,
    is_leaf: Tensor,
    ik_iters: int = 4,
    contact_thresh: float = 0.5,
) -> tuple[Tensor, Tensor]:
    """Lock planted leaf end-effectors across contiguous contact segments using DLS IK."""
    T, J, _ = p_root.shape
    device = p_root.device
    world_pos = p_root + root_pos.unsqueeze(1)  # (T, J, 3)

    active = (contact.squeeze(-1) > contact_thresh) & (is_leaf.unsqueeze(0) > 0.5)  # (T, J)
    if not active.any():
        return L_canon, p_root

    target_root_pos = p_root.clone()
    ik_mask = torch.zeros((T, J), dtype=torch.bool, device=device)

    for j in range(1, J):
        col = active[:, j].tolist()
        t = 0
        while t < T:
            if not col[t]:
                t += 1
                continue
            start = t
            while t < T and col[t]:
                t += 1
            end = t
            if end - start >= 2:
                # Anchor contact plant point to mean world XZ and min world Y of contact interval
                seg = world_pos[start:end, j]  # (L, 3)
                anchor_w = seg.mean(dim=0)
                anchor_w[1] = seg[:, 1].min()
                target_root_pos[start:end, j] = anchor_w.unsqueeze(0) - root_pos[start:end]
                ik_mask[start:end, j] = True

    if not ik_mask.any():
        return L_canon, p_root

    return damped_least_squares_ik(
        local_rotmats=L_canon,
        offsets_canon=offsets_canon,
        parents=parents,
        target_positions=target_root_pos,
        pin_mask=ik_mask,
        num_iters=ik_iters,
        damping=2e-3,
        lock_root_rot=True,
    )


class InBetweenerEngine:
    """Offline In-Betweener (30-50 step Heun, CFG, DLS IK contact cleanup, seamless loops)."""

    def __init__(
        self,
        model: RigFlowTransformer,
        topo: RigTopology,
        device: torch.device | str | None = None,
        rig_morphology_id: int = 0,
        rig_build_id: int = 0,
        joint_role_ids: Tensor | None = None,
        fps: float = 30.0,
    ) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.fps = float(fps)
        self.topo = topo.to(self.device)
        self.J = topo.num_joints
        self.model = model.to(self.device).eval()

        self.d_geo = self.topo.dist_geo.unsqueeze(0)
        self.d_euc = torch.cdist(self.topo.rest_pos, self.topo.rest_pos, p=2).unsqueeze(0)
        self.rel_type = compute_joint_relations(self.topo.parents).unsqueeze(0).to(device=self.device)
        self.chain_ids = self.topo.chain_ids.unsqueeze(0).to(device=self.device)
        self.joint_mask = torch.ones((1, self.J), dtype=torch.bool, device=self.device)

        self.default_morph = rig_morphology_id
        self.default_build = rig_build_id
        self.role_ids = (
            joint_role_ids.to(device=self.device, dtype=torch.long).unsqueeze(0)
            if joint_role_ids is not None
            else torch.zeros((1, self.J), dtype=torch.long, device=self.device)
        )
        self.static_feat = torch.cat(
            [
                self.topo.rest_pos,
                self.topo.bone_lengths.unsqueeze(-1),
                self.topo.is_root.unsqueeze(-1),
                self.topo.is_leaf.unsqueeze(-1),
                self.topo.chain_u.unsqueeze(-1),
            ],
            dim=-1,
        )  # (J, 7)

    @torch.no_grad()
    def inbetween(
        self,
        num_frames: int,
        keyframe_indices: list[int],
        keyframe_pos: Tensor,
        keyframe_rot_6d: Tensor,
        keyframe_root_deltas: Tensor | None = None,
        sparse_pin_pos: Tensor | None = None,
        sparse_pin_mask: Tensor | None = None,
        anim_tags: Tensor | None = None,
        rig_morphology_id: int | None = None,
        rig_build_id: int | None = None,
        target_root_vel: Tensor | None = None,
        num_steps: int = 30,
        cfg_scale: float = 1.0,
        apply_contact_ik: bool = True,
        x_init: Tensor | None = None,
        seed: int | None = None,
    ) -> dict[str, Tensor]:
        """Generate a T-frame motion sequence between keyframes via 30-50 step Heun ODE.

        By default (`keyframe_root_deltas is None`), Joint 0's position slot (world root delta
        Delta_p_world) is left un-clamped (`mask_pos[f, 0] = 0`) so root velocity flows smoothly
        through keyframes instead of slamming to zero, while Joint 0's world canonical orientation
        (`mask_rot[f, 0] = 1`) and all child joint positions/rotations (`j >= 1`) are constrained.
        """
        T, J = int(num_frames), self.J
        mask_pos = torch.zeros((T, J, 1), device=self.device, dtype=torch.float32)
        mask_rot = torch.zeros((T, J, 1), device=self.device, dtype=torch.float32)
        mask_kf = torch.zeros((T, J, 1), device=self.device, dtype=torch.float32)
        tgt_pos = torch.zeros((T, J, 3), device=self.device, dtype=torch.float32)
        tgt_rot = torch.zeros((T, J, 6), device=self.device, dtype=torch.float32)

        kf_p = keyframe_pos.to(device=self.device, dtype=torch.float32)
        kf_r = keyframe_rot_6d.to(device=self.device, dtype=torch.float32)
        kf_rd = (
            keyframe_root_deltas.to(device=self.device, dtype=torch.float32)
            if keyframe_root_deltas is not None
            else None
        )
        for k_i, f_idx in enumerate(keyframe_indices):
            if 0 <= f_idx < T:
                mask_kf[f_idx] = 1.0
                mask_pos[f_idx, 1:] = 1.0
                mask_rot[f_idx] = 1.0
                tgt_pos[f_idx, 1:] = kf_p[k_i, 1:]
                tgt_rot[f_idx] = kf_r[k_i]
                if kf_rd is not None:
                    mask_pos[f_idx, ROOT_JOINT_IDX] = 1.0
                    tgt_pos[f_idx, ROOT_JOINT_IDX] = kf_rd[k_i]

        if sparse_pin_pos is not None and sparse_pin_mask is not None:
            sp_m = sparse_pin_mask.to(device=self.device, dtype=torch.float32).reshape(T, J, 1)
            sp_p = sparse_pin_pos.to(device=self.device, dtype=torch.float32).reshape(T, J, 3)
            mask_pos = torch.clamp(mask_pos + sp_m, max=1.0)
            tgt_pos = torch.where(sp_m > 0.5, sp_p, tgt_pos)

        static_exp = self.static_feat.unsqueeze(0).expand(T, J, 7)
        c = torch.cat([static_exp, mask_pos, mask_rot, mask_kf, tgt_pos, tgt_rot], dim=-1).unsqueeze(0)

        m_id = torch.tensor(
            [self.default_morph if rig_morphology_id is None else rig_morphology_id],
            dtype=torch.long,
            device=self.device,
        )
        b_id = torch.tensor(
            [self.default_build if rig_build_id is None else rig_build_id],
            dtype=torch.long,
            device=self.device,
        )
        a_tags = anim_tags.to(device=self.device, dtype=torch.float32).reshape(1, -1) if anim_tags is not None else None
        if target_root_vel is not None:
            trv = target_root_vel.to(device=self.device, dtype=torch.float32).reshape(1, T, 3)
            mrv = torch.ones((1, T, 1), device=self.device, dtype=torch.float32)
        else:
            trv, mrv = None, None

        if x_init is not None:
            x0 = x_init.to(device=self.device, dtype=torch.float32)
            if x0.ndim == 3:
                x0 = x0.unsqueeze(0)
        else:
            gen = torch.Generator(device=self.device).manual_seed(seed) if seed is not None else None
            x0 = torch.randn((1, T, J, STATE_DIM), device=self.device, dtype=torch.float32, generator=gen)

        with torch.amp.autocast(
            device_type=self.device.type, dtype=torch.bfloat16, enabled=(self.device.type == "cuda")
        ):
            x_gen = self.model.sample_heun(
                c=c,
                d_geo=self.d_geo,
                d_euc=self.d_euc,
                rel_type=self.rel_type,
                chain_ids=self.chain_ids,
                joint_mask=self.joint_mask,
                num_steps=num_steps,
                x_init=x0,
                clamp_keyframes=True,
                clamp_sparse_pins=(sparse_pin_mask is not None),
                rig_morphology_id=m_id,
                rig_build_id=b_id,
                anim_tags=a_tags,
                joint_role_ids=self.role_ids,
                target_root_vel=trv,
                mask_root_vel=mrv,
                cfg_scale=cfg_scale,
            )

        x_f = x_gen[0].float()
        # Joint 0 VEL_SLICE stores root_vel = Delta_p_world * fps (30x higher Rectified Flow SNR
        # against unit Gaussian noise than raw POS_SLICE Delta_p_world). Use VEL_SLICE / fps by
        # default; if caller explicitly clamped keyframe_root_deltas into POS_SLICE, read POS_SLICE.
        if kf_rd is not None:
            root_delta = x_f[:, ROOT_JOINT_IDX, POS_SLICE].clone()
        else:
            root_delta = x_f[:, ROOT_JOINT_IDX, VEL_SLICE].clone() / self.fps
        root_delta[0] = 0.0
        root_pos = torch.cumsum(root_delta, dim=0)

        R_canon_6d = x_f[:, :, ROT_SLICE]
        contact = x_f[:, :, CONTACT_SLICE]
        L_canon = canonical_6d_to_local_rot(R_canon_6d, self.topo.parents, Q_dcc=None, return_6d=False)
        p_root = forward_kinematics_rotmat(L_canon, self.topo.offsets_canon, self.topo.fk_levels)

        if apply_contact_ik:
            L_canon, p_root = _cleanup_contacts_with_ik(
                L_canon=L_canon,
                p_root=p_root,
                root_pos=root_pos,
                contact=contact,
                offsets_canon=self.topo.offsets_canon,
                parents=self.topo.parents,
                is_leaf=self.topo.is_leaf,
                ik_iters=4,
            )
            R_canon_6d = local_rot_to_canonical_6d(L_canon, self.topo.fk_levels, Q_dcc=None)

        L_dcc = canonical_6d_to_local_rot(R_canon_6d, self.topo.parents, Q_dcc=self.topo.Q_dcc, return_6d=False)

        return {
            "p_root": p_root,
            "root_pos": root_pos,
            "root_delta": root_delta,
            "R_canon_6d": R_canon_6d,
            "L_canon_rotmat": L_canon,
            "L_dcc_rotmat": L_dcc,
            "contact": contact,
        }

    @torch.no_grad()
    def generate_seamless_loop(
        self,
        cycle_frames: int,
        cycle_keyframe_indices: list[int],
        cycle_keyframe_pos: Tensor,
        cycle_keyframe_rot_6d: Tensor,
        in_place: bool = False,
        target_root_vel: Tensor | None = None,
        anim_tags: Tensor | None = None,
        rig_morphology_id: int | None = None,
        rig_build_id: int | None = None,
        num_steps: int = 30,
        cfg_scale: float = 1.0,
        apply_contact_ik: bool = True,
        seed: int | None = None,
    ) -> dict[str, Tensor]:
        """Generate an exclusive L-frame seamless periodic loop where frame[L] == frame[0].

        1. Tiles initial Gaussian noise x_0 periodically with exact period L across `2*L + 1` frames
           so Cycle 1 and Cycle 2 start from identical stochastic noise.
        2. Tiles cycle keyframes across `[0..L]` and `[L..2*L]` (exact equal period L, no duplicate
           endpoint compression).
        3. Runs offline `inbetween()` moving naturally forward in world space.
        4. Crops the interior exclusive L-frame window `[start : start + L]` (`start = L // 2`),
           using `frame[start + L]` as the exact periodic wrap target of `frame[start]`.
        5. Distributes any residual boundary discrepancy smoothly across the ENTIRE L-frame cycle
           in SO(3) tangent space via a C^2 periodic ramp `w(t) = t/L - sin(2*pi*t/L)/(2*pi)`
           (`w(0)=0, w(L)=1, w'(0)=w'(L)=0`) plus mean-zero root Y closure (and optional horizontal
           XZ stripping when `in_place=True`).
        6. Rolls the periodic loop back to cycle phase 0 so `output[0]` aligns with `keyframe 0`
           and `output[L-1]` is strictly one frame before `output[0]`.
        """
        L = int(cycle_frames)
        if L < 4:
            raise ValueError(f"cycle_frames must be >= 4, got {L}")
        T_buf = 2 * L + 1  # Frames 0..2L so both Cycle 1 [0..L] and Cycle 2 [L..2L] have exact period L

        # 1. Periodic initial noise tiled with exact period L: eps_buf[t + L] == eps_buf[t]
        gen = torch.Generator(device=self.device).manual_seed(seed) if seed is not None else None
        eps_cycle = torch.randn((1, L, self.J, STATE_DIM), device=self.device, dtype=torch.float32, generator=gen)
        eps_buf = torch.cat([eps_cycle, eps_cycle, eps_cycle[:, 0:1]], dim=1)  # (1, 2L+1, J, 13)

        # 2. Tile keyframes across Cycle 1 [0..L-1], Cycle 2 [L..2L-1], and wrap anchor 2L
        tiled_idx: list[int] = []
        tiled_pos: list[Tensor] = []
        tiled_rot: list[Tensor] = []
        for rep in (0, 1, 2):
            for k_i, f in enumerate(cycle_keyframe_indices):
                f_tiled = rep * L + (f % L)
                if f_tiled < T_buf and f_tiled not in tiled_idx:
                    tiled_idx.append(f_tiled)
                    tiled_pos.append(cycle_keyframe_pos[k_i])
                    tiled_rot.append(cycle_keyframe_rot_6d[k_i])

        trv_buf: Tensor | None = None
        if target_root_vel is not None:
            trv = target_root_vel.to(device=self.device, dtype=torch.float32)
            if trv.ndim == 1:
                trv_buf = trv.view(1, 3).expand(T_buf, 3)
            elif trv.shape[0] == L:
                trv_buf = torch.cat([trv, trv, trv[0:1]], dim=0)
            else:
                trv_buf = trv[:T_buf]

        out2 = self.inbetween(
            num_frames=T_buf,
            keyframe_indices=tiled_idx,
            keyframe_pos=torch.stack(tiled_pos, dim=0),
            keyframe_rot_6d=torch.stack(tiled_rot, dim=0),
            anim_tags=anim_tags,
            rig_morphology_id=rig_morphology_id,
            rig_build_id=rig_build_id,
            target_root_vel=trv_buf,
            num_steps=num_steps,
            cfg_scale=cfg_scale,
            apply_contact_ik=apply_contact_ik,
            x_init=eps_buf,
            seed=seed,
        )

        # 3. Crop exclusive middle cycle [start : start + L] where frame[end] is the periodic image of frame[start]
        start = L // 2
        end = start + L
        L_crop = out2["L_canon_rotmat"][start:end].clone()  # (L, J, 3, 3)
        L_end = out2["L_canon_rotmat"][end]                 # (J, 3, 3)
        root_delta = out2["root_delta"][start:end].clone()  # (L, 3)
        contact = out2["contact"][start:end].clone()        # (L, J, 1)

        # 4. Full-cycle C^2 SO(3) tangent-space closure (left-multiplication):
        #    dR = L_crop[0] @ L_end^T => dR @ L_end == L_crop[0] exactly.
        #    w(t) = t/L - sin(2*pi*t/L)/(2*pi) satisfies w(0)=0, w(L)=1, w'(0)=w'(L)=0,
        #    so L_closed[L-1]^T @ L_closed[0] = L_crop[L-1]^T @ exp((1 - w(L-1))*omega) @ L_end
        #    matches the true interior transition with zero velocity hitch and exact bone lengths.
        dR = torch.matmul(L_crop[0], L_end.transpose(-1, -2))  # (J, 3, 3)
        omega_err = _so3_log(dR)  # (J, 3)
        t_frac = torch.arange(L, device=self.device, dtype=torch.float32) / float(L)
        w_ramp = t_frac - torch.sin(2.0 * math.pi * t_frac) / (2.0 * math.pi)  # (L,) in [0, 1)
        dR_t = _so3_exp(w_ramp.view(L, 1, 1) * omega_err.unsqueeze(0))  # (L, J, 3, 3)
        L_closed = torch.matmul(dR_t, L_crop)

        # Smoothly close root velocity over the full cycle with C^2 ramp + zero net vertical drift
        # (eliminates ground-height dip and wrap jump at frame L-1 -> 0)
        rd_end = out2["root_delta"][end]
        rd_err = root_delta[0] - rd_end
        root_delta = root_delta + w_ramp.unsqueeze(-1) * rd_err.unsqueeze(0)
        root_delta[:, 1] = root_delta[:, 1] - root_delta[:, 1].mean()

        if in_place:
            # Strip average horizontal (X, Z) root translation velocity for in-place game loops
            root_delta[:, [0, 2]] = root_delta[:, [0, 2]] - root_delta[:, [0, 2]].mean(dim=0, keepdim=True)

        # 5. Roll the closed periodic cycle back to phase 0 (original buffer frame L -> index 0)
        L_canon = torch.roll(L_closed, shifts=start, dims=0)
        root_delta = torch.roll(root_delta, shifts=start, dims=0)
        contact = torch.roll(contact, shifts=start, dims=0)

        # Exact FK from closed SO(3) local rotations (guarantees exact bone lengths)
        p_root = forward_kinematics_rotmat(L_canon, self.topo.offsets_canon, self.topo.fk_levels)
        R_canon_6d = local_rot_to_canonical_6d(L_canon, self.topo.fk_levels, Q_dcc=None)
        L_dcc = canonical_6d_to_local_rot(R_canon_6d, self.topo.parents, Q_dcc=self.topo.Q_dcc, return_6d=False)

        # Integrate periodic root trajectory starting cleanly at (0, 0, 0) on frame 0
        # root_delta[t] is displacement from frame t-1 -> frame t (with wrap frame L-1 -> 0 stored in root_delta[0])
        root_pos = torch.zeros_like(root_delta)
        root_pos[1:] = torch.cumsum(root_delta[1:], dim=0)

        return {
            "p_root": p_root,
            "root_pos": root_pos,
            "root_delta": root_delta,
            "R_canon_6d": R_canon_6d,
            "L_canon_rotmat": L_canon,
            "L_dcc_rotmat": L_dcc,
            "contact": contact,
        }
