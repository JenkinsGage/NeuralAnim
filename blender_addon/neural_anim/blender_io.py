"""Blender 5.3 Armature, Pin Empty, and Slotted-Action F-Curve I/O helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import bpy
from bpy_extras import anim_utils
from mathutils import Matrix, Quaternion, Vector
import numpy as np

from .runtime_import import runtime_np


FORWARD_AXIS_MAP: dict[str, tuple[float, float, float]] = {
    "NEG_Y": (0.0, -1.0, 0.0),
    "POS_Y": (0.0, 1.0, 0.0),
    "POS_X": (1.0, 0.0, 0.0),
    "NEG_X": (-1.0, 0.0, 0.0),
}

PIN_PROP_ARM = "neural_anim_armature"
PIN_PROP_BONE = "neural_anim_bone"
PIN_PROP_ROT = "neural_anim_pin_rot"
PIN_COLLECTION_NAME = "NeuralAnim_Pins"


def _mat3_to_np(m: Matrix) -> np.ndarray:
    """Convert a Blender 3x3 Matrix to contiguous float32 (3, 3) numpy array."""
    return np.array(
        [
            [m[0][0], m[0][1], m[0][2]],
            [m[1][0], m[1][1], m[1][2]],
            [m[2][0], m[2][1], m[2][2]],
        ],
        dtype=np.float32,
    )


def _np_to_mat3(arr: np.ndarray) -> Matrix:
    a = np.asarray(arr, dtype=np.float32)
    return Matrix(
        (
            (float(a[0, 0]), float(a[0, 1]), float(a[0, 2])),
            (float(a[1, 0]), float(a[1, 1]), float(a[1, 2])),
            (float(a[2, 0]), float(a[2, 1]), float(a[2, 2])),
        )
    )


def _select_primary_bone_tree(
    arm_data: bpy.types.Armature,
    deform_only: bool = True,
    max_joints: int = 96,
) -> tuple[list[str], list[int]]:
    """Extract a single connected rooted skeleton tree from a Blender Armature (root at index 0).

    If `deform_only=True`, keeps deform bones (plus any non-deform bridge ancestors needed to
    keep the deform hierarchy connected) and falls back to all bones if no deform bones exist.
    When an armature has multiple disjoint roots (e.g. control bones + skeleton), selects the
    connected component with the most bones.
    """
    all_bones = list(arm_data.bones)
    if not all_bones:
        raise ValueError(f"Armature '{arm_data.name}' has no bones.")

    if deform_only:
        deform_set = {b.name for b in all_bones if b.use_deform}
        if deform_set:
            keep = set(deform_set)
            # Keep bridge ancestors between kept bones so hierarchy stays connected
            for name in list(deform_set):
                cur = arm_data.bones[name].parent
                anc_chain: list[str] = []
                while cur is not None:
                    anc_chain.append(cur.name)
                    if cur.name in deform_set:
                        keep.update(anc_chain)
                        break
                    cur = cur.parent
            candidates = [b for b in all_bones if b.name in keep]
        else:
            candidates = all_bones
    else:
        candidates = all_bones

    cand_names = {b.name for b in candidates}
    children_map: dict[str, list[str]] = {b.name: [] for b in candidates}
    roots: list[str] = []
    for b in candidates:
        p = b.parent
        while p is not None and p.name not in cand_names:
            p = p.parent
        if p is None:
            roots.append(b.name)
        else:
            children_map[p.name].append(b.name)

    for ch in children_map.values():
        ch.sort()
    roots.sort()

    # Pick the root with the largest connected subtree (BFS)
    best_order: list[str] = []
    for r in roots:
        order: list[str] = [r]
        head = 0
        while head < len(order):
            u = order[head]
            head += 1
            order.extend(children_map[u])
        if len(order) > len(best_order):
            best_order = order

    if len(best_order) > max_joints:
        # Breadth-first truncation preserves torso and major limbs while dropping excess terminal helpers
        best_order = best_order[:max_joints]

    name_to_idx = {n: i for i, n in enumerate(best_order)}
    parents: list[int] = []
    for n in best_order:
        p = arm_data.bones[n].parent
        while p is not None and p.name not in name_to_idx:
            p = p.parent
        parents.append(name_to_idx[p.name] if p is not None else -1)

    assert parents[0] == -1, "Selected primary root must be at index 0"
    return best_order, parents


@dataclass
class BlenderRigAdapter:
    """Maps a Blender 5.3 Armature <-> NeuralAnim canonical RigTopologyNP."""

    armature_name: str
    bone_names: tuple[str, ...]
    bone_to_idx: dict[str, int]
    parents: np.ndarray
    rest_pos_arm: np.ndarray      # (J, 3) float32 in Armature local space
    rest_rot_arm: np.ndarray      # (J, 3, 3) float32 in Armature local space
    topo: Any                     # runtime_np.RigTopologyNP
    joint_role_ids: np.ndarray    # (J,) int64
    auto_morph_id: int
    auto_build_id: int
    forward_axis: str
    deform_only: bool

    @classmethod
    def from_armature(
        cls,
        arm_obj: bpy.types.Object,
        forward_axis: str = "NEG_Y",
        deform_only: bool = True,
        max_joints: int = 96,
    ) -> BlenderRigAdapter:
        if arm_obj is None or arm_obj.type != "ARMATURE":
            raise ValueError("Expected an ARMATURE object.")

        arm_data = arm_obj.data
        bone_names, parents_list = _select_primary_bone_tree(
            arm_data, deform_only=deform_only, max_joints=max_joints
        )
        J = len(bone_names)
        rest_pos_arm = np.zeros((J, 3), dtype=np.float32)
        rest_rot_arm = np.zeros((J, 3, 3), dtype=np.float32)
        for j, name in enumerate(bone_names):
            b = arm_data.bones[name]
            rest_pos_arm[j] = (float(b.head_local.x), float(b.head_local.y), float(b.head_local.z))
            rest_rot_arm[j] = _mat3_to_np(b.matrix_local.to_3x3().normalized())

        fwd = FORWARD_AXIS_MAP.get(forward_axis, (0.0, -1.0, 0.0))
        topo = runtime_np.build_rig_topology(
            rest_pos_world=rest_pos_arm,
            parents=parents_list,
            rest_rot_world=rest_rot_arm,
            up_axis=(0.0, 0.0, 1.0),
            forward_vec=fwd,
            joint_names=bone_names,
        )
        roles = runtime_np.infer_joint_role_ids(bone_names, parents_list)
        morph = runtime_np.infer_rig_morphology_id(bone_names, parents_list, topo.rest_pos)
        build = runtime_np.infer_rig_build_id(morph, text_hints=arm_obj.name, rest_pos=topo.rest_pos)
        return cls(
            armature_name=arm_obj.name,
            bone_names=tuple(bone_names),
            bone_to_idx={n: i for i, n in enumerate(bone_names)},
            parents=np.asarray(parents_list, dtype=np.int64),
            rest_pos_arm=rest_pos_arm,
            rest_rot_arm=rest_rot_arm,
            topo=topo,
            joint_role_ids=roles,
            auto_morph_id=morph,
            auto_build_id=build,
            forward_axis=forward_axis,
            deform_only=deform_only,
        )

    def arm_pos_to_norm_root_rel(self, pos_arm: np.ndarray, root_pos_arm: np.ndarray) -> np.ndarray:
        """Convert Armature-local 3D position(s) to NeuralAnim root-relative D_topo-normalized coords."""
        scale = self.topo.d_topo if self.topo.d_topo > 1e-8 else 1.0
        delta = np.asarray(pos_arm, dtype=np.float32) - np.asarray(root_pos_arm, dtype=np.float32)
        return ((delta @ self.topo.R_align.T) / float(scale)).astype(np.float32)

    def norm_delta_to_arm_delta(self, delta_norm: np.ndarray) -> np.ndarray:
        """Convert NeuralAnim normalized displacement(s) back to Armature-local meters."""
        scale = self.topo.d_topo if self.topo.d_topo > 1e-8 else 1.0
        return ((np.asarray(delta_norm, dtype=np.float32) * float(scale)) @ self.topo.R_align).astype(np.float32)

    def read_current_pose(self, arm_obj: bpy.types.Object) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Read current PoseBone state into (p_root_norm (J,3), R_canon_6d (J,6), root_pos_arm (3,))."""
        J = len(self.bone_names)
        p_arm = np.zeros((J, 3), dtype=np.float32)
        R_arm = np.zeros((J, 3, 3), dtype=np.float32)
        pbones = arm_obj.pose.bones
        for j, name in enumerate(self.bone_names):
            pb = pbones[name]
            t = pb.matrix.translation
            p_arm[j] = (float(t.x), float(t.y), float(t.z))
            R_arm[j] = _mat3_to_np(pb.matrix.to_3x3().normalized())

        root_pos_arm = p_arm[0].copy()
        p_root_norm = self.arm_pos_to_norm_root_rel(p_arm, root_pos_arm)
        R_dcc_norm = self.topo.R_align[None, :, :] @ R_arm
        R_canon_6d = runtime_np.dcc_root_rot_to_canonical_6d(R_dcc_norm, self.topo.Q_dcc)
        return p_root_norm, R_canon_6d, root_pos_arm

    def write_pose_from_deltas(
        self,
        arm_obj: bpy.types.Object,
        M_dcc: np.ndarray,
        root_world_delta_arm: np.ndarray | None = None,
        root_origin_arm: np.ndarray | None = None,
    ) -> None:
        """Apply zero-at-rest pose rotation deltas M_dcc (J, 3, 3) to Blender PoseBones."""
        pbones = arm_obj.pose.bones
        for j, name in enumerate(self.bone_names):
            pb = pbones.get(name)
            if pb is None:
                continue
            mat3 = _np_to_mat3(M_dcc[j])
            quat = mat3.to_quaternion()
            mode = pb.rotation_mode
            if mode == "QUATERNION":
                pb.rotation_quaternion = quat
            elif mode == "AXIS_ANGLE":
                axis, angle = quat.to_axis_angle()
                pb.rotation_axis_angle = (angle, axis.x, axis.y, axis.z)
            else:
                pb.rotation_euler = quat.to_euler(mode)

        if root_world_delta_arm is not None:
            root_pb = pbones.get(self.bone_names[0])
            if root_pb is not None:
                # Total displacement from rest root head in Armature local space
                base_offset = (
                    (np.asarray(root_origin_arm, dtype=np.float32) - self.rest_pos_arm[0])
                    if root_origin_arm is not None
                    else np.zeros((3,), dtype=np.float32)
                )
                total_arm_disp = base_offset + np.asarray(root_world_delta_arm, dtype=np.float32)
                # Express in root bone's rest basis frame (R_arm_rest[0]^T @ disp)
                loc_basis = self.rest_rot_arm[0].T @ total_arm_disp
                root_pb.location = Vector((float(loc_basis[0]), float(loc_basis[1]), float(loc_basis[2])))

    def read_pin_targets(
        self,
        arm_obj: bpy.types.Object,
        scene: bpy.types.Scene,
        lock_root_rot: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
        """Collect all active NA_Pin_* Empties for `arm_obj` in normalized coordinates."""
        J = len(self.bone_names)
        p_cur, r_cur, root_pos_arm = self.read_current_pose(arm_obj)
        pin_pos = p_cur.copy()
        pin_mask = np.zeros((J,), dtype=np.float32)
        pin_rot_6d = r_cur.copy()
        pin_rot_mask = np.zeros((J,), dtype=np.float32)
        if lock_root_rot:
            pin_rot_mask[0] = 1.0

        inv_arm_world = arm_obj.matrix_world.inverted()
        inv_arm_rot = inv_arm_world.to_3x3()
        pin_count = 0

        for obj in scene.objects:
            if obj.get(PIN_PROP_ARM) != arm_obj.name:
                continue
            bname = obj.get(PIN_PROP_BONE)
            if not bname or bname not in self.bone_to_idx:
                continue
            j = self.bone_to_idx[bname]
            pos_arm_vec = inv_arm_world @ obj.matrix_world.translation
            pos_arm = np.array([pos_arm_vec.x, pos_arm_vec.y, pos_arm_vec.z], dtype=np.float32)
            pin_pos[j] = self.arm_pos_to_norm_root_rel(pos_arm, root_pos_arm)
            if j != 0:
                pin_mask[j] = 1.0
            pin_count += 1
            if bool(obj.get(PIN_PROP_ROT, False)):
                R_pin_arm = _mat3_to_np((inv_arm_rot @ obj.matrix_world.to_3x3()).normalized())
                R_pin_dcc = self.topo.R_align @ R_pin_arm
                pin_rot_6d[j] = runtime_np.dcc_root_rot_to_canonical_6d(
                    R_pin_dcc[None], self.topo.Q_dcc[j : j + 1]
                )[0]
                pin_rot_mask[j] = 1.0

        return pin_pos, pin_mask, pin_rot_6d, pin_rot_mask, pin_count


# ---------------------------------------------------------------------------
# Pin Empty Management
# ---------------------------------------------------------------------------


def _get_or_create_pin_collection(scene: bpy.types.Scene) -> bpy.types.Collection:
    coll = bpy.data.collections.get(PIN_COLLECTION_NAME)
    if coll is None:
        coll = bpy.data.collections.new(PIN_COLLECTION_NAME)
        scene.collection.children.link(coll)
    elif coll.name not in scene.collection.children:
        scene.collection.children.link(coll)
    return coll


def find_pin_empty(scene: bpy.types.Scene, arm_name: str, bone_name: str) -> bpy.types.Object | None:
    for obj in scene.objects:
        if obj.get(PIN_PROP_ARM) == arm_name and obj.get(PIN_PROP_BONE) == bone_name:
            return obj
    return None


def create_or_update_pin_empty(
    scene: bpy.types.Scene,
    arm_obj: bpy.types.Object,
    bone_name: str,
    pin_rot: bool = False,
) -> bpy.types.Object:
    pb = arm_obj.pose.bones[bone_name]
    world_mat = arm_obj.matrix_world @ pb.matrix
    emp = find_pin_empty(scene, arm_obj.name, bone_name)
    if emp is None:
        emp = bpy.data.objects.new(f"NA_Pin_{bone_name}", None)
        emp.empty_display_type = "SPHERE"
        emp.empty_display_size = max(0.03, float(pb.bone.length) * 0.35)
        emp.show_in_front = True
        _get_or_create_pin_collection(scene).objects.link(emp)
    emp[PIN_PROP_ARM] = arm_obj.name
    emp[PIN_PROP_BONE] = bone_name
    emp[PIN_PROP_ROT] = bool(pin_rot)
    emp.matrix_world = world_mat.copy()
    return emp


def remove_pins_for_armature(scene: bpy.types.Scene, arm_name: str, bone_names: set[str] | None = None) -> int:
    removed = 0
    for obj in list(scene.objects):
        if obj.get(PIN_PROP_ARM) != arm_name:
            continue
        if bone_names is not None and obj.get(PIN_PROP_BONE) not in bone_names:
            continue
        bpy.data.objects.remove(obj, do_unlink=True)
        removed += 1
    return removed


# ---------------------------------------------------------------------------
# Blender 5.3 Slotted Actions F-Curve I/O (with 4.x fallback)
# ---------------------------------------------------------------------------


def _get_fcurves_for_object(arm_obj: bpy.types.Object) -> Sequence[Any]:
    ad = arm_obj.animation_data
    if ad is None or ad.action is None:
        return ()
    # Blender 5.x Slotted Actions API
    if hasattr(anim_utils, "animdata_get_channelbag_for_assigned_slot"):
        cbag = anim_utils.animdata_get_channelbag_for_assigned_slot(ad)
        if cbag is not None:
            return cbag.fcurves
    if hasattr(ad.action, "fcurves"):
        return ad.action.fcurves
    return ()


def ensure_action_and_slot(arm_obj: bpy.types.Object, action_name: str | None = None) -> tuple[Any, Any]:
    """Ensure `arm_obj` has an assigned Action + Object Slot + Channelbag (Blender 5.3 native)."""
    if arm_obj.animation_data is None:
        arm_obj.animation_data_create()
    ad = arm_obj.animation_data
    if ad.action is None:
        ad.action = bpy.data.actions.new(name=action_name or f"{arm_obj.name}_NeuralAnim")
    action = ad.action

    cbag = None
    if hasattr(action, "slots"):
        slot = ad.action_slot
        if slot is None:
            slot = anim_utils.action_get_first_suitable_slot(action, "OBJECT")
            if slot is None:
                slot = action.slots.new(id_type="OBJECT", name=arm_obj.name)
            ad.action_slot = slot
        cbag = anim_utils.action_ensure_channelbag_for_slot(action, slot)
    return action, cbag


def get_keyframe_frames(
    arm_obj: bpy.types.Object,
    frame_start: int,
    frame_end: int,
) -> list[int]:
    """Return sorted unique integer pose-bone keyframe frames in [frame_start, frame_end]."""
    frames: set[int] = set()
    for fc in _get_fcurves_for_object(arm_obj):
        dp = getattr(fc, "data_path", "")
        if not dp.startswith("pose.bones["):
            continue
        for kp in fc.keyframe_points:
            f = int(round(kp.co.x))
            if frame_start <= f <= frame_end:
                frames.add(f)
    return sorted(frames)


def read_pose_keyframes(
    scene: bpy.types.Scene,
    arm_obj: bpy.types.Object,
    adapter: BlenderRigAdapter,
    frames: Sequence[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate `arm_obj` at each frame in `frames`, restoring original scene frame afterward.

    Returns:
        (kf_pos (K, J, 3), kf_rot_6d (K, J, 6), kf_root_pos_arm (K, 3))
    """
    orig_frame = scene.frame_current
    K = len(frames)
    J = len(adapter.bone_names)
    kf_pos = np.zeros((K, J, 3), dtype=np.float32)
    kf_rot = np.zeros((K, J, 6), dtype=np.float32)
    kf_root_arm = np.zeros((K, 3), dtype=np.float32)
    try:
        for i, f in enumerate(frames):
            scene.frame_set(int(f))
            p_n, r_n, rp_arm = adapter.read_current_pose(arm_obj)
            kf_pos[i] = p_n
            kf_rot[i] = r_n
            kf_root_arm[i] = rp_arm
    finally:
        scene.frame_set(orig_frame)
    return kf_pos, kf_rot, kf_root_arm


def write_sequence_to_action(
    scene: bpy.types.Scene,
    arm_obj: bpy.types.Object,
    adapter: BlenderRigAdapter,
    M_dcc_seq: np.ndarray,
    root_pos_norm_seq: np.ndarray,
    frame_start: int,
    root_origin_arm: np.ndarray,
    write_root_translation: bool = True,
) -> int:
    """Write a T-frame sequence `(M_dcc_seq, root_pos_norm_seq)` into Blender 5.3 Slotted Action F-Curves."""
    ensure_action_and_slot(arm_obj)
    T = int(M_dcc_seq.shape[0])
    orig_frame = scene.frame_current
    root_deltas_arm = adapter.norm_delta_to_arm_delta(root_pos_norm_seq)
    pbones = arm_obj.pose.bones

    try:
        for t in range(T):
            f = int(frame_start + t)
            adapter.write_pose_from_deltas(
                arm_obj,
                M_dcc_seq[t],
                root_world_delta_arm=root_deltas_arm[t] if write_root_translation else None,
                root_origin_arm=root_origin_arm,
            )
            for j, name in enumerate(adapter.bone_names):
                pb = pbones.get(name)
                if pb is None:
                    continue
                mode = pb.rotation_mode
                if mode == "QUATERNION":
                    pb.keyframe_insert(data_path="rotation_quaternion", frame=f)
                elif mode == "AXIS_ANGLE":
                    pb.keyframe_insert(data_path="rotation_axis_angle", frame=f)
                else:
                    pb.keyframe_insert(data_path="rotation_euler", frame=f)
                if j == 0 and write_root_translation:
                    pb.keyframe_insert(data_path="location", frame=f)
    finally:
        scene.frame_set(orig_frame)
    return T
