"""Zero-PyTorch ONNX Runtime DirectML inference engines (Auto-Poser & In-Betweener).

Runs directly on Windows RTX GPUs via `DmlExecutionProvider` (with automatic CPU fallback
when DirectML is unavailable), using pure NumPy for kinematics, ODE integration, DLS IK,
and seamless loop closure.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .rig_math import (
    NUM_ANIM_TAGS,
    ROOT_JOINT_IDX,
    RigTopologyNP,
    canonical_6d_to_local_rot,
    damped_least_squares_ik,
    dcc_local_to_rest_delta,
    forward_kinematics_rotmat,
    local_rot_to_canonical_6d,
    so3_exp,
    so3_log,
)

STATE_DIM = 13
COND_DIM = 19
POS_SLICE = slice(0, 3)
ROT_SLICE = slice(3, 9)
VEL_SLICE = slice(9, 12)
CONTACT_SLICE = slice(12, 13)


def create_ort_session(
    onnx_path: Path | str,
    prefer_dml: bool = True,
    enable_graph_capture: bool = False,
) -> tuple[Any, str]:
    """Create an ONNX Runtime InferenceSession preferring DirectML GPU on Windows."""
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.enable_mem_pattern = False
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    avail = ort.get_available_providers()
    providers: list[Any] = []
    if prefer_dml and "DmlExecutionProvider" in avail:
        providers.append(
            (
                "DmlExecutionProvider",
                {"device_id": 0, "enable_graph_capture": bool(enable_graph_capture)},
            )
        )
    elif prefer_dml and "CUDAExecutionProvider" in avail:
        providers.append("CUDAExecutionProvider")
    providers.append("CPUExecutionProvider")

    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=providers)
    active = sess.get_providers()
    active_ep = active[0] if active else "CPUExecutionProvider"
    return sess, active_ep


def _cleanup_contacts_with_ik_np(
    L_canon: np.ndarray,
    p_root: np.ndarray,
    root_pos: np.ndarray,
    contact: np.ndarray,
    offsets_canon: np.ndarray,
    parents: np.ndarray,
    is_leaf: np.ndarray,
    ik_iters: int = 4,
    contact_thresh: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Lock planted leaf end-effectors across contiguous contact intervals using DLS IK."""
    T, J, _ = p_root.shape
    world_pos = p_root + root_pos[:, None, :]
    active = (contact[..., 0] > contact_thresh) & (is_leaf[None, :] > 0.5)
    if not np.any(active):
        return L_canon, p_root

    target_root_pos = p_root.copy()
    ik_mask = np.zeros((T, J), dtype=bool)
    for j in range(1, J):
        col = active[:, j]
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
                seg = world_pos[start:end, j]
                anchor_w = seg.mean(axis=0)
                anchor_w[1] = float(seg[:, 1].min())
                target_root_pos[start:end, j] = anchor_w[None, :] - root_pos[start:end]
                ik_mask[start:end, j] = True

    if not np.any(ik_mask):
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


class OnnxAutoPoserEngine:
    """Real-time T=1 Auto-Poser powered by ONNX Runtime DirectML + pure-NumPy DLS IK.

    Uses `autopose_t1_j64_fp16.onnx` (static J=64, 0 CPU fallbacks, ~6.8 ms cold / ~3.2 ms warm)
    for rigs with J <= 64, and seamlessly falls back to dynamic `inbetween_fp16.onnx` at T=1 for
    larger rigs (65 <= J <= 96).
    """

    def __init__(
        self,
        onnx_dir: Path | str,
        topo: RigTopologyNP,
        rig_morphology_id: int = 0,
        rig_build_id: int = 0,
        joint_role_ids: np.ndarray | None = None,
        prefer_dml: bool = True,
        autopose_static_joints: int = 64,
        sessions: dict[str, Any] | None = None,
    ) -> None:
        self.onnx_dir = Path(onnx_dir)
        self.topo = topo
        self.J = topo.num_joints
        self.static_J = int(autopose_static_joints)
        self._use_static_graph = self.J <= self.static_J
        self.J_pad = self.static_J if self._use_static_graph else self.J

        ap_path = self.onnx_dir / f"autopose_t1_j{self.static_J}_fp16.onnx"
        ib_path = self.onnx_dir / "inbetween_fp16.onnx"

        if self._use_static_graph and ap_path.exists():
            key = str(ap_path)
            if sessions is not None and key in sessions:
                self.sess, self.active_ep = sessions[key]
            else:
                self.sess, self.active_ep = create_ort_session(
                    ap_path, prefer_dml=prefer_dml, enable_graph_capture=False
                )
                if sessions is not None:
                    sessions[key] = (self.sess, self.active_ep)
            self._needs_temporal_inputs = False
        else:
            self._use_static_graph = False
            self.J_pad = self.J
            key = str(ib_path)
            if sessions is not None and key in sessions:
                self.sess, self.active_ep = sessions[key]
            else:
                self.sess, self.active_ep = create_ort_session(
                    ib_path, prefer_dml=prefer_dml, enable_graph_capture=False
                )
                if sessions is not None:
                    sessions[key] = (self.sess, self.active_ep)
            self._needs_temporal_inputs = True

        # Build padded static rig tensors once per rig
        Jp = self.J_pad
        J = self.J
        self.d_geo = np.zeros((1, Jp, Jp), dtype=np.float16)
        self.d_euc = np.zeros((1, Jp, Jp), dtype=np.float16)
        self.rel_type = np.full((1, Jp, Jp), 6, dtype=np.int64)
        self.chain_ids = np.zeros((1, Jp), dtype=np.int64)
        self.joint_mask = np.zeros((1, Jp), dtype=np.bool_)
        self.role_ids = np.zeros((1, Jp), dtype=np.int64)

        self.d_geo[0, :J, :J] = topo.dist_geo.astype(np.float16)
        self.d_euc[0, :J, :J] = topo.dist_euc.astype(np.float16)
        self.rel_type[0, :J, :J] = topo.rel_type.astype(np.int64)
        self.chain_ids[0, :J] = topo.chain_ids.astype(np.int64)
        self.joint_mask[0, :J] = True
        if joint_role_ids is not None:
            self.role_ids[0, :J] = np.asarray(joint_role_ids, dtype=np.int64)[:J]

        self.morph_id = np.array([int(rig_morphology_id)], dtype=np.int64)
        self.build_id = np.array([int(rig_build_id)], dtype=np.int64)
        self.anim_tags = np.zeros((1, NUM_ANIM_TAGS), dtype=np.float16)

        self.static_feat = np.zeros((Jp, 7), dtype=np.float32)
        self.static_feat[:J, 0:3] = topo.rest_pos
        self.static_feat[:J, 3] = topo.bone_lengths
        self.static_feat[:J, 4] = topo.is_root
        self.static_feat[:J, 5] = topo.is_leaf
        self.static_feat[:J, 6] = topo.chain_u

        # Pre-allocate reusable IOBinding buffers for zero-alloc real-time dragging
        self._x_buf = np.zeros((1, 1, Jp, STATE_DIM), dtype=np.float16)
        self._c_buf = np.zeros((1, 1, Jp, COND_DIM), dtype=np.float16)
        self._tau_buf = np.zeros((1,), dtype=np.float32)
        self._out_buf = np.empty((1, 1, Jp, STATE_DIM), dtype=np.float16)
        self._trv_buf = np.zeros((1, 1, 3), dtype=np.float16)
        self._mrv_buf = np.zeros((1, 1, 1), dtype=np.float16)

        self._io = self.sess.io_binding()
        self._bind_static_inputs()
        self._prev_state: np.ndarray | None = None

    def _bind_static_inputs(self) -> None:
        self._io.clear_binding_inputs()
        self._io.clear_binding_outputs()
        static_feeds = {
            "d_geo": self.d_geo,
            "d_euc": self.d_euc,
            "rel_type": self.rel_type,
            "chain_ids": self.chain_ids,
            "joint_mask": self.joint_mask,
            "rig_morphology_id": self.morph_id,
            "rig_build_id": self.build_id,
            "anim_tags": self.anim_tags,
            "joint_role_ids": self.role_ids,
        }
        if self._needs_temporal_inputs:
            static_feeds["target_root_vel"] = self._trv_buf
            static_feeds["mask_root_vel"] = self._mrv_buf
        for name, arr in static_feeds.items():
            self._io.bind_cpu_input(name, arr)
        self._io.bind_output("v_pred", "cpu", 0, np.float16, self._out_buf.shape, self._out_buf.ctypes.data)

    def set_tags(
        self,
        rig_morphology_id: int | None = None,
        rig_build_id: int | None = None,
        anim_tags: np.ndarray | None = None,
    ) -> None:
        if rig_morphology_id is not None:
            self.morph_id[0] = int(rig_morphology_id)
        if rig_build_id is not None:
            self.build_id[0] = int(rig_build_id)
        if anim_tags is not None:
            self.anim_tags[0] = np.asarray(anim_tags, dtype=np.float16).reshape(NUM_ANIM_TAGS)
        self._bind_static_inputs()

    def reset_warm_start(self) -> None:
        self._prev_state = None

    def prime_warm_start_from_pose(
        self,
        p_root: np.ndarray,
        R_canon_6d: np.ndarray,
        contact: np.ndarray | None = None,
    ) -> None:
        """Seed warm-start state from an existing rig pose (e.g. current Blender PoseMode frame)."""
        J, Jp = self.J, self.J_pad
        state = np.zeros((1, 1, Jp, STATE_DIM), dtype=np.float32)
        state[0, 0, :J, POS_SLICE] = np.asarray(p_root, dtype=np.float32).reshape(J, 3)
        state[0, 0, ROOT_JOINT_IDX, POS_SLICE] = 0.0
        state[0, 0, :J, ROT_SLICE] = np.asarray(R_canon_6d, dtype=np.float32).reshape(J, 6)
        if contact is not None:
            state[0, 0, :J, CONTACT_SLICE] = np.asarray(contact, dtype=np.float32).reshape(J, 1)
        self._prev_state = state

    def _step_velocity(self, x_fp32: np.ndarray, tau_val: float) -> np.ndarray:
        np.copyto(self._x_buf, x_fp32, casting="unsafe")
        self._tau_buf[0] = float(tau_val)
        self._io.bind_cpu_input("x_tau", self._x_buf)
        self._io.bind_cpu_input("c", self._c_buf)
        self._io.bind_cpu_input("tau", self._tau_buf)
        self.sess.run_with_iobinding(self._io)
        return self._out_buf.astype(np.float32)

    def pose(
        self,
        pin_positions: np.ndarray,
        pin_mask: np.ndarray,
        pin_rotations_6d: np.ndarray | None = None,
        pin_rot_mask: np.ndarray | None = None,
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
        """Solve a single T=1 Auto-Poser frame via ONNX DirectML + pure-NumPy DLS IK."""
        t0 = time.perf_counter()
        J, Jp = self.J, self.J_pad

        pin_pos = np.asarray(pin_positions, dtype=np.float32).reshape(J, 3)
        p_mask = np.asarray(pin_mask, dtype=np.float32).reshape(J, 1)
        if pin_rotations_6d is not None and pin_rot_mask is not None:
            pin_rot = np.asarray(pin_rotations_6d, dtype=np.float32).reshape(J, 6)
            r_mask = np.asarray(pin_rot_mask, dtype=np.float32).reshape(J, 1)
        else:
            pin_rot = np.zeros((J, 6), dtype=np.float32)
            r_mask = np.zeros((J, 1), dtype=np.float32)

        c_fp32 = np.zeros((1, 1, Jp, COND_DIM), dtype=np.float32)
        c_fp32[0, 0, :, 0:7] = self.static_feat
        c_fp32[0, 0, :J, 7:8] = p_mask
        c_fp32[0, 0, :J, 8:9] = r_mask
        # mask_keyframe = 0 for T=1 Auto-Poser
        c_fp32[0, 0, :J, 10:13] = pin_pos * p_mask
        c_fp32[0, 0, :J, 13:19] = pin_rot * r_mask
        np.copyto(self._c_buf, c_fp32, casting="unsafe")

        rng = np.random.default_rng(seed)
        eps = rng.standard_normal((1, 1, Jp, STATE_DIM)).astype(np.float32)
        eps[:, :, J:, :] = 0.0

        if warm_start and self._prev_state is not None:
            tau_start = float(warm_tau_start)
            num_steps = max(1, int(warm_steps))
            x = (1.0 - tau_start) * eps + tau_start * self._prev_state
        else:
            tau_start = 0.0
            num_steps = max(1, int(cold_steps))
            x = eps

        dt = (1.0 - tau_start) / float(num_steps)
        for s_idx in range(num_steps):
            tau_val = tau_start + s_idx * dt
            v = self._step_velocity(x, tau_val)
            x = x + dt * v

        x[:, 0, ROOT_JOINT_IDX, POS_SLICE] = 0.0
        x[:, :, J:, :] = 0.0
        self._prev_state = x.copy()

        x_j = x[0, 0, :J]
        R_canon_6d = x_j[:, ROT_SLICE]
        contact = x_j[:, CONTACT_SLICE]

        L_canon = canonical_6d_to_local_rot(R_canon_6d, self.topo.parents, Q_dcc=None, return_6d=False)
        p_root = forward_kinematics_rotmat(L_canon, self.topo.offsets_canon, self.topo.fk_levels)
        assert isinstance(p_root, np.ndarray)

        if apply_ik:
            ik_mask = p_mask[:, 0] > 0.5
            ik_targets = pin_pos.copy()
            if contact_floor_y is not None:
                active_contact = (contact[:, 0] > 0.5) & (self.topo.is_leaf > 0.5) & (~ik_mask)
                if np.any(active_contact):
                    contact_tgt = p_root.copy()
                    contact_tgt[:, 1] = float(contact_floor_y)
                    ik_targets = np.where(active_contact[:, None], contact_tgt, ik_targets)
                    ik_mask = ik_mask | active_contact

            if np.any(ik_mask):
                L_canon, p_root = damped_least_squares_ik(
                    local_rotmats=L_canon,
                    offsets_canon=self.topo.offsets_canon,
                    parents=self.topo.parents,
                    target_positions=ik_targets,
                    pin_mask=ik_mask,
                    num_iters=ik_iters,
                    damping=ik_damping,
                    lock_root_rot=bool(r_mask[ROOT_JOINT_IDX, 0] > 0.5),
                )
                R_canon_6d = local_rot_to_canonical_6d(L_canon, self.topo.fk_levels, Q_dcc=None)

        L_dcc = canonical_6d_to_local_rot(R_canon_6d, self.topo.parents, Q_dcc=self.topo.Q_dcc, return_6d=False)
        M_dcc = dcc_local_to_rest_delta(L_dcc, self.topo.R_dcc_rest, self.topo.parents)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "p_root": p_root,
            "R_canon_6d": R_canon_6d,
            "L_canon_rotmat": L_canon,
            "L_dcc_rotmat": L_dcc,
            "M_dcc_rotmat": M_dcc,
            "contact": contact,
            "latency_ms": latency_ms,
        }


class OnnxInBetweenerEngine:
    """Offline In-Betweener & Seamless Loop engine powered by ONNX Runtime DirectML + NumPy."""

    def __init__(
        self,
        onnx_dir: Path | str,
        topo: RigTopologyNP,
        rig_morphology_id: int = 0,
        rig_build_id: int = 0,
        joint_role_ids: np.ndarray | None = None,
        fps: float = 30.0,
        prefer_dml: bool = True,
        sessions: dict[str, Any] | None = None,
    ) -> None:
        self.onnx_dir = Path(onnx_dir)
        self.topo = topo
        self.J = topo.num_joints
        self.fps = float(fps)
        self.default_morph = int(rig_morphology_id)
        self.default_build = int(rig_build_id)

        ib_path = self.onnx_dir / "inbetween_fp16.onnx"
        key = str(ib_path)
        if sessions is not None and key in sessions:
            self.sess, self.active_ep = sessions[key]
        else:
            self.sess, self.active_ep = create_ort_session(
                ib_path, prefer_dml=prefer_dml, enable_graph_capture=False
            )
            if sessions is not None:
                sessions[key] = (self.sess, self.active_ep)

        self.d_geo = topo.dist_geo[None].astype(np.float16)
        self.d_euc = topo.dist_euc[None].astype(np.float16)
        self.rel_type = topo.rel_type[None].astype(np.int64)
        self.chain_ids = topo.chain_ids[None].astype(np.int64)
        self.joint_mask = np.ones((1, self.J), dtype=np.bool_)
        self.role_ids = (
            np.asarray(joint_role_ids, dtype=np.int64).reshape(1, self.J)
            if joint_role_ids is not None
            else np.zeros((1, self.J), dtype=np.int64)
        )
        self.static_feat = np.concatenate(
            [
                topo.rest_pos,
                topo.bone_lengths[:, None],
                topo.is_root[:, None],
                topo.is_leaf[:, None],
                topo.chain_u[:, None],
            ],
            axis=-1,
        ).astype(np.float32)  # (J, 7)

    def _sample_heun(
        self,
        c: np.ndarray,
        num_steps: int,
        x_init: np.ndarray,
        clamp_keyframes: bool,
        clamp_sparse_pins: bool,
        morph_id: int,
        build_id: int,
        anim_tags: np.ndarray,
        target_root_vel: np.ndarray,
        mask_root_vel: np.ndarray,
        cfg_scale: float,
    ) -> np.ndarray:
        _, T, J, _ = c.shape
        eps_0 = x_init.astype(np.float32).copy()
        x = eps_0.copy()

        mask_pos = c[..., 7:8]
        mask_rot = c[..., 8:9]
        mask_kf = c[..., 9:10]
        target_pos = c[..., 10:13]
        target_rot = c[..., 13:19]

        if clamp_sparse_pins:
            clamp_p = mask_pos > 0.5
            clamp_r = mask_rot > 0.5
        else:
            clamp_p = (mask_kf * mask_pos) > 0.5
            clamp_r = (mask_kf * mask_rot) > 0.5

        use_cfg = abs(float(cfg_scale) - 1.0) > 1e-6 and T > 1
        c_fp16 = c.astype(np.float16)
        m_arr = np.array([int(morph_id)], dtype=np.int64)
        b_arr = np.array([int(build_id)], dtype=np.int64)
        at_fp16 = anim_tags.astype(np.float16).reshape(1, NUM_ANIM_TAGS)
        trv_fp16 = target_root_vel.astype(np.float16).reshape(1, T, 3)
        mrv_fp16 = mask_root_vel.astype(np.float16).reshape(1, T, 1)

        m_zero = np.zeros((1,), dtype=np.int64)
        b_zero = np.zeros((1,), dtype=np.int64)
        at_zero = np.zeros((1, NUM_ANIM_TAGS), dtype=np.float16)
        trv_zero = np.zeros((1, T, 3), dtype=np.float16)
        mrv_zero = np.zeros((1, T, 1), dtype=np.float16)

        base_feeds = {
            "c": c_fp16,
            "d_geo": self.d_geo,
            "d_euc": self.d_euc,
            "rel_type": self.rel_type,
            "chain_ids": self.chain_ids,
            "joint_mask": self.joint_mask,
            "joint_role_ids": self.role_ids,
        }

        def _predict_v(state_fp32: np.ndarray, tau_val: float) -> np.ndarray:
            x_fp16 = state_fp32.astype(np.float16)
            tau_arr = np.array([float(tau_val)], dtype=np.float32)
            feeds_c = {
                **base_feeds,
                "x_tau": x_fp16,
                "tau": tau_arr,
                "rig_morphology_id": m_arr,
                "rig_build_id": b_arr,
                "anim_tags": at_fp16,
                "target_root_vel": trv_fp16,
                "mask_root_vel": mrv_fp16,
            }
            v_cond = self.sess.run(["v_pred"], feeds_c)[0].astype(np.float32)
            if not use_cfg:
                return v_cond
            feeds_u = {
                **base_feeds,
                "x_tau": x_fp16,
                "tau": tau_arr,
                "rig_morphology_id": m_zero,
                "rig_build_id": b_zero,
                "anim_tags": at_zero,
                "target_root_vel": trv_zero,
                "mask_root_vel": mrv_zero,
            }
            v_uncond = self.sess.run(["v_pred"], feeds_u)[0].astype(np.float32)
            return v_uncond + float(cfg_scale) * (v_cond - v_uncond)

        dt = 1.0 / float(num_steps)
        for s in range(num_steps):
            tau_s = s * dt
            tau_next = min(1.0, (s + 1) * dt)
            v1 = _predict_v(x, tau_s)
            x_euler = x + dt * v1
            if clamp_keyframes and T > 1:
                bp = (1.0 - tau_next) * eps_0[..., POS_SLICE] + tau_next * target_pos
                br = (1.0 - tau_next) * eps_0[..., ROT_SLICE] + tau_next * target_rot
                x_euler[..., POS_SLICE] = np.where(clamp_p, bp, x_euler[..., POS_SLICE])
                x_euler[..., ROT_SLICE] = np.where(clamp_r, br, x_euler[..., ROT_SLICE])
            if s < num_steps - 1:
                v2 = _predict_v(x_euler, tau_next)
                x = x + 0.5 * dt * (v1 + v2)
            else:
                x = x_euler
            if clamp_keyframes and T > 1:
                bp = (1.0 - tau_next) * eps_0[..., POS_SLICE] + tau_next * target_pos
                br = (1.0 - tau_next) * eps_0[..., ROT_SLICE] + tau_next * target_rot
                x[..., POS_SLICE] = np.where(clamp_p, bp, x[..., POS_SLICE])
                x[..., ROT_SLICE] = np.where(clamp_r, br, x[..., ROT_SLICE])

        if T == 1:
            x[:, 0, ROOT_JOINT_IDX, POS_SLICE] = 0.0
        return x

    def inbetween(
        self,
        num_frames: int,
        keyframe_indices: Sequence[int],
        keyframe_pos: np.ndarray,
        keyframe_rot_6d: np.ndarray,
        keyframe_root_deltas: np.ndarray | None = None,
        sparse_pin_pos: np.ndarray | None = None,
        sparse_pin_mask: np.ndarray | None = None,
        anim_tags: np.ndarray | None = None,
        rig_morphology_id: int | None = None,
        rig_build_id: int | None = None,
        target_root_vel: np.ndarray | None = None,
        num_steps: int = 30,
        cfg_scale: float = 1.0,
        apply_contact_ik: bool = True,
        x_init: np.ndarray | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Generate a T-frame sequence between keyframes via Heun ODE + DLS contact cleanup."""
        t0 = time.perf_counter()
        T, J = int(num_frames), self.J

        mask_pos = np.zeros((T, J, 1), dtype=np.float32)
        mask_rot = np.zeros((T, J, 1), dtype=np.float32)
        mask_kf = np.zeros((T, J, 1), dtype=np.float32)
        tgt_pos = np.zeros((T, J, 3), dtype=np.float32)
        tgt_rot = np.zeros((T, J, 6), dtype=np.float32)

        kf_p = np.asarray(keyframe_pos, dtype=np.float32)
        kf_r = np.asarray(keyframe_rot_6d, dtype=np.float32)
        kf_rd = np.asarray(keyframe_root_deltas, dtype=np.float32) if keyframe_root_deltas is not None else None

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
            sp_m = np.asarray(sparse_pin_mask, dtype=np.float32).reshape(T, J, 1)
            sp_p = np.asarray(sparse_pin_pos, dtype=np.float32).reshape(T, J, 3)
            mask_pos = np.minimum(1.0, mask_pos + sp_m)
            tgt_pos = np.where(sp_m > 0.5, sp_p, tgt_pos)

        static_exp = np.broadcast_to(self.static_feat[None, :, :], (T, J, 7))
        c = np.concatenate([static_exp, mask_pos, mask_rot, mask_kf, tgt_pos, tgt_rot], axis=-1)[None]

        m_id = self.default_morph if rig_morphology_id is None else int(rig_morphology_id)
        b_id = self.default_build if rig_build_id is None else int(rig_build_id)
        a_tags = (
            np.asarray(anim_tags, dtype=np.float32).reshape(NUM_ANIM_TAGS)
            if anim_tags is not None
            else np.zeros((NUM_ANIM_TAGS,), dtype=np.float32)
        )
        if target_root_vel is not None:
            trv_arr = np.asarray(target_root_vel, dtype=np.float32)
            if trv_arr.ndim == 1:
                trv = np.broadcast_to(trv_arr[None, :], (T, 3)).copy()
            else:
                trv = trv_arr.reshape(T, 3)
            mrv = np.ones((T, 1), dtype=np.float32)
        else:
            trv = np.zeros((T, 3), dtype=np.float32)
            mrv = np.zeros((T, 1), dtype=np.float32)

        if x_init is not None:
            x0 = np.asarray(x_init, dtype=np.float32)
            if x0.ndim == 3:
                x0 = x0[None]
        else:
            rng = np.random.default_rng(seed)
            x0 = rng.standard_normal((1, T, J, STATE_DIM)).astype(np.float32)

        x_gen = self._sample_heun(
            c=c,
            num_steps=int(num_steps),
            x_init=x0,
            clamp_keyframes=True,
            clamp_sparse_pins=(sparse_pin_mask is not None),
            morph_id=m_id,
            build_id=b_id,
            anim_tags=a_tags,
            target_root_vel=trv,
            mask_root_vel=mrv,
            cfg_scale=float(cfg_scale),
        )

        x_f = x_gen[0]
        if kf_rd is not None:
            root_delta = x_f[:, ROOT_JOINT_IDX, POS_SLICE].copy()
        else:
            root_delta = x_f[:, ROOT_JOINT_IDX, VEL_SLICE].copy() / self.fps
        root_delta[0] = 0.0
        root_pos = np.cumsum(root_delta, axis=0)

        R_canon_6d = x_f[:, :, ROT_SLICE]
        contact = x_f[:, :, CONTACT_SLICE]
        L_canon = canonical_6d_to_local_rot(R_canon_6d, self.topo.parents, Q_dcc=None, return_6d=False)
        p_root = forward_kinematics_rotmat(L_canon, self.topo.offsets_canon, self.topo.fk_levels)
        assert isinstance(p_root, np.ndarray)

        if apply_contact_ik:
            L_canon, p_root = _cleanup_contacts_with_ik_np(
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
        M_dcc = dcc_local_to_rest_delta(L_dcc, self.topo.R_dcc_rest, self.topo.parents)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "p_root": p_root,
            "root_pos": root_pos,
            "root_delta": root_delta,
            "R_canon_6d": R_canon_6d,
            "L_canon_rotmat": L_canon,
            "L_dcc_rotmat": L_dcc,
            "M_dcc_rotmat": M_dcc,
            "contact": contact,
            "latency_ms": latency_ms,
        }

    def generate_seamless_loop(
        self,
        cycle_frames: int,
        cycle_keyframe_indices: Sequence[int],
        cycle_keyframe_pos: np.ndarray,
        cycle_keyframe_rot_6d: np.ndarray,
        in_place: bool = False,
        target_root_vel: np.ndarray | None = None,
        anim_tags: np.ndarray | None = None,
        rig_morphology_id: int | None = None,
        rig_build_id: int | None = None,
        num_steps: int = 30,
        cfg_scale: float = 1.0,
        apply_contact_ik: bool = True,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Generate an exclusive L-frame seamless periodic loop with C^2 SO(3) tangent closure."""
        L = int(cycle_frames)
        if L < 4:
            raise ValueError(f"cycle_frames must be >= 4, got {L}")
        T_buf = 2 * L + 1

        rng = np.random.default_rng(seed)
        eps_cycle = rng.standard_normal((1, L, self.J, STATE_DIM)).astype(np.float32)
        eps_buf = np.concatenate([eps_cycle, eps_cycle, eps_cycle[:, 0:1]], axis=1)

        tiled_idx: list[int] = []
        tiled_pos: list[np.ndarray] = []
        tiled_rot: list[np.ndarray] = []
        kf_p = np.asarray(cycle_keyframe_pos, dtype=np.float32)
        kf_r = np.asarray(cycle_keyframe_rot_6d, dtype=np.float32)
        for rep in (0, 1, 2):
            for k_i, f in enumerate(cycle_keyframe_indices):
                f_tiled = rep * L + (int(f) % L)
                if f_tiled < T_buf and f_tiled not in tiled_idx:
                    tiled_idx.append(f_tiled)
                    tiled_pos.append(kf_p[k_i])
                    tiled_rot.append(kf_r[k_i])

        trv_buf: np.ndarray | None = None
        if target_root_vel is not None:
            trv = np.asarray(target_root_vel, dtype=np.float32)
            if trv.ndim == 1:
                trv_buf = np.broadcast_to(trv[None, :], (T_buf, 3)).copy()
            elif trv.shape[0] == L:
                trv_buf = np.concatenate([trv, trv, trv[0:1]], axis=0)
            else:
                trv_buf = trv[:T_buf]

        out2 = self.inbetween(
            num_frames=T_buf,
            keyframe_indices=tiled_idx,
            keyframe_pos=np.stack(tiled_pos, axis=0),
            keyframe_rot_6d=np.stack(tiled_rot, axis=0),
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

        start = L // 2
        end = start + L
        L_crop = out2["L_canon_rotmat"][start:end].copy()
        L_end = out2["L_canon_rotmat"][end]
        root_delta = out2["root_delta"][start:end].copy()
        contact = out2["contact"][start:end].copy()

        # Full-cycle C^2 SO(3) tangent-space closure (left-multiplication)
        dR = L_crop[0] @ np.swapaxes(L_end, -1, -2)
        omega_err = so3_log(dR)
        t_frac = np.arange(L, dtype=np.float32) / float(L)
        w_ramp = t_frac - np.sin(2.0 * math.pi * t_frac) / (2.0 * math.pi)
        dR_t = so3_exp(w_ramp[:, None, None] * omega_err[None, :, :])
        L_closed = dR_t @ L_crop

        rd_end = out2["root_delta"][end]
        rd_err = root_delta[0] - rd_end
        root_delta = root_delta + w_ramp[:, None] * rd_err[None, :]
        root_delta[:, 1] -= root_delta[:, 1].mean()

        if in_place:
            root_delta[:, [0, 2]] -= root_delta[:, [0, 2]].mean(axis=0, keepdims=True)

        L_canon = np.roll(L_closed, shift=start, axis=0)
        root_delta = np.roll(root_delta, shift=start, axis=0)
        contact = np.roll(contact, shift=start, axis=0)

        p_root = forward_kinematics_rotmat(L_canon, self.topo.offsets_canon, self.topo.fk_levels)
        assert isinstance(p_root, np.ndarray)
        R_canon_6d = local_rot_to_canonical_6d(L_canon, self.topo.fk_levels, Q_dcc=None)
        L_dcc = canonical_6d_to_local_rot(R_canon_6d, self.topo.parents, Q_dcc=self.topo.Q_dcc, return_6d=False)
        M_dcc = dcc_local_to_rest_delta(L_dcc, self.topo.R_dcc_rest, self.topo.parents)

        root_pos = np.zeros_like(root_delta)
        root_pos[1:] = np.cumsum(root_delta[1:], axis=0)

        return {
            "p_root": p_root,
            "root_pos": root_pos,
            "root_delta": root_delta,
            "R_canon_6d": R_canon_6d,
            "L_canon_rotmat": L_canon,
            "L_dcc_rotmat": L_dcc,
            "M_dcc_rotmat": M_dcc,
            "contact": contact,
            "latency_ms": out2["latency_ms"],
        }
