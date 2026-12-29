"""Blender 5.3 operators for NeuralAnim Auto-Poser, In-Betweener, and Seamless Loops."""

from __future__ import annotations

import bpy
import numpy as np

from .blender_io import (
    PIN_PROP_ARM,
    PIN_PROP_BONE,
    create_or_update_pin_empty,
    ensure_action_and_slot,
    get_keyframe_frames,
    read_pose_keyframes,
    remove_pins_for_armature,
    write_sequence_to_action,
)
from .session_mgr import MANAGER


def resolve_target_armature(context: bpy.types.Context) -> bpy.types.Object | None:
    props = context.scene.neural_anim
    if props.target_armature is not None and props.target_armature.type == "ARMATURE":
        return props.target_armature
    obj = context.active_object
    if obj is not None:
        if obj.type == "ARMATURE":
            return obj
        arm_name = obj.get(PIN_PROP_ARM)
        if arm_name:
            cand = context.scene.objects.get(arm_name)
            if cand is not None and cand.type == "ARMATURE":
                return cand
    return None


def run_autopose_for_armature(
    scene: bpy.types.Scene,
    arm_obj: bpy.types.Object,
    warm_start: bool = True,
) -> tuple[bool, str]:
    """Execute one T=1 Auto-Poser solve for `arm_obj` from its active NA_Pin_* Empties."""
    if MANAGER.is_solving:
        return False, "Busy"
    props = scene.neural_anim
    MANAGER.is_solving = True
    try:
        adapter, eng = MANAGER.get_autoposer(arm_obj, props)
        pin_pos, pin_mask, pin_rot_6d, pin_rot_mask, pin_count = adapter.read_pin_targets(
            arm_obj, scene, lock_root_rot=bool(props.lock_root_rot)
        )
        if pin_count == 0:
            return False, "No NeuralAnim pins found for this armature."

        # If this is the very first warm-start call, prime from current Blender pose
        if warm_start and eng._prev_state is None:
            p_cur, r_cur, _ = adapter.read_current_pose(arm_obj)
            eng.prime_warm_start_from_pose(p_cur, r_cur)

        floor_y = None
        if props.use_contact_floor:
            _, _, root_pos_arm = adapter.read_current_pose(arm_obj)
            floor_arm = np.array([root_pos_arm[0], root_pos_arm[1], float(props.contact_floor_z)], dtype=np.float32)
            floor_norm = adapter.arm_pos_to_norm_root_rel(floor_arm[None], root_pos_arm)[0]
            floor_y = float(floor_norm[1])

        res = eng.pose(
            pin_positions=pin_pos,
            pin_mask=pin_mask,
            pin_rotations_6d=pin_rot_6d,
            pin_rot_mask=pin_rot_mask,
            contact_floor_y=floor_y,
            warm_start=warm_start,
            cold_steps=int(props.cold_steps),
            warm_steps=int(props.warm_steps),
            warm_tau_start=float(props.warm_tau_start),
            apply_ik=bool(props.use_dls_ik),
            ik_iters=int(props.ik_iters),
            seed=int(props.seed) if props.seed >= 0 else None,
        )
        adapter.write_pose_from_deltas(arm_obj, res["M_dcc_rotmat"])
        MANAGER.last_latency_ms = float(res["latency_ms"])
        MANAGER.last_status = f"Auto-Pose OK ({MANAGER.last_latency_ms:.1f} ms, {pin_count} pins)"
        return True, MANAGER.last_status
    finally:
        MANAGER.is_solving = False


class NEURALANIM_OT_load_engine(bpy.types.Operator):
    bl_idname = "neural_anim.load_engine"
    bl_label = "Load ONNX Engine"
    bl_description = "Load FP16 ONNX models onto DirectML GPU (or CPU fallback) for the target armature"

    def execute(self, context: bpy.types.Context) -> set[str]:
        arm_obj = resolve_target_armature(context)
        if arm_obj is None:
            self.report({"ERROR"}, "Select an Armature or set Target Armature first.")
            return {"CANCELLED"}
        try:
            adapter, eng = MANAGER.get_autoposer(arm_obj, context.scene.neural_anim)
            p_cur, r_cur, _ = adapter.read_current_pose(arm_obj)
            eng.prime_warm_start_from_pose(p_cur, r_cur)
            MANAGER.last_status = f"Loaded ({eng.active_ep}, J={len(adapter.bone_names)})"
            self.report({"INFO"}, MANAGER.last_status)
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, f"Failed to load ONNX engine: {exc}")
            return {"CANCELLED"}


class NEURALANIM_OT_unload_engine(bpy.types.Operator):
    bl_idname = "neural_anim.unload_engine"
    bl_label = "Unload Engine"
    bl_description = "Release cached ONNX DirectML sessions and free GPU memory"

    def execute(self, context: bpy.types.Context) -> set[str]:
        MANAGER.clear()
        self.report({"INFO"}, "NeuralAnim engine unloaded.")
        return {"FINISHED"}


def _is_pose_bone_selected(pb: bpy.types.PoseBone) -> bool:
    """Blender 5.0+ stores selection on PoseBone.select; 4.x used Bone.select."""
    if hasattr(pb, "select"):
        return bool(pb.select)
    return bool(getattr(pb.bone, "select", False))


class NEURALANIM_OT_pin_selected(bpy.types.Operator):
    bl_idname = "neural_anim.pin_selected"
    bl_label = "Pin Selected Bones"
    bl_description = "Create draggable NeuralAnim pin handles at the currently selected PoseBones"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        arm_obj = resolve_target_armature(context)
        if arm_obj is None:
            self.report({"ERROR"}, "Select an Armature in Pose Mode first.")
            return {"CANCELLED"}
        context.scene.neural_anim.target_armature = arm_obj
        selected = [pb.name for pb in arm_obj.pose.bones if _is_pose_bone_selected(pb)]
        if not selected:
            self.report({"WARNING"}, "No PoseBones selected.")
            return {"CANCELLED"}
        adapter = MANAGER.get_adapter(arm_obj, context.scene.neural_anim)
        created = 0
        for name in selected:
            if name in adapter.bone_to_idx:
                create_or_update_pin_empty(
                    context.scene, arm_obj, name, pin_rot=bool(context.scene.neural_anim.pin_rotation)
                )
                created += 1
        self.report({"INFO"}, f"Pinned {created} bone(s) on '{arm_obj.name}'.")
        return {"FINISHED"}


class NEURALANIM_OT_unpin_selected(bpy.types.Operator):
    bl_idname = "neural_anim.unpin_selected"
    bl_label = "Unpin Selected"
    bl_description = "Remove NeuralAnim pins for selected PoseBones or selected NA_Pin_* Empties"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        arm_obj = resolve_target_armature(context)
        removed = 0
        # Remove directly selected pin empties
        for obj in list(context.selected_objects):
            if obj.get(PIN_PROP_ARM):
                bpy.data.objects.remove(obj, do_unlink=True)
                removed += 1
        # Remove pins matching selected pose bones
        if arm_obj is not None:
            sel_bones = {pb.name for pb in arm_obj.pose.bones if _is_pose_bone_selected(pb)}
            if sel_bones:
                removed += remove_pins_for_armature(context.scene, arm_obj.name, bone_names=sel_bones)
        self.report({"INFO"}, f"Removed {removed} pin(s).")
        return {"FINISHED"}


class NEURALANIM_OT_clear_pins(bpy.types.Operator):
    bl_idname = "neural_anim.clear_pins"
    bl_label = "Clear All Pins"
    bl_description = "Remove all NeuralAnim pin handles for the target armature"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        arm_obj = resolve_target_armature(context)
        if arm_obj is None:
            self.report({"WARNING"}, "No target armature found.")
            return {"CANCELLED"}
        removed = remove_pins_for_armature(context.scene, arm_obj.name)
        self.report({"INFO"}, f"Cleared {removed} pin(s) for '{arm_obj.name}'.")
        return {"FINISHED"}


class NEURALANIM_OT_snap_pins_to_pose(bpy.types.Operator):
    bl_idname = "neural_anim.snap_pins_to_pose"
    bl_label = "Snap Pins to Current Pose"
    bl_description = "Move existing NA_Pin_* handles back onto the armature's current PoseBone positions"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        arm_obj = resolve_target_armature(context)
        if arm_obj is None:
            return {"CANCELLED"}
        prev_live = context.scene.neural_anim.live_autopose
        context.scene.neural_anim.live_autopose = False
        snapped = 0
        try:
            for obj in context.scene.objects:
                if obj.get(PIN_PROP_ARM) == arm_obj.name:
                    bname = obj.get(PIN_PROP_BONE)
                    if bname and bname in arm_obj.pose.bones:
                        obj.matrix_world = (arm_obj.matrix_world @ arm_obj.pose.bones[bname].matrix).copy()
                        snapped += 1
        finally:
            context.scene.neural_anim.live_autopose = prev_live
        self.report({"INFO"}, f"Snapped {snapped} pin(s) to current pose.")
        return {"FINISHED"}


class NEURALANIM_OT_solve_autopose(bpy.types.Operator):
    bl_idname = "neural_anim.solve_autopose"
    bl_label = "Solve Auto-Pose"
    bl_description = "Run T=1 Auto-Poser + DLS IK to fit the armature to all active pin handles"
    bl_options = {"REGISTER", "UNDO"}

    warm_start: bpy.props.BoolProperty(name="Warm Start", default=False)

    def execute(self, context: bpy.types.Context) -> set[str]:
        arm_obj = resolve_target_armature(context)
        if arm_obj is None:
            self.report({"ERROR"}, "Select an Armature or set Target Armature first.")
            return {"CANCELLED"}
        try:
            ok, msg = run_autopose_for_armature(context.scene, arm_obj, warm_start=bool(self.warm_start))
            if not ok:
                self.report({"WARNING"}, msg)
                return {"CANCELLED"}
            self.report({"INFO"}, msg)
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, f"Auto-Pose failed: {exc}")
            return {"CANCELLED"}


class NEURALANIM_OT_keyframe_pose(bpy.types.Operator):
    bl_idname = "neural_anim.keyframe_pose"
    bl_label = "Keyframe Current Pose"
    bl_description = "Insert rotation (and root location) keyframes for all tracked bones at the current frame"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        arm_obj = resolve_target_armature(context)
        if arm_obj is None:
            self.report({"ERROR"}, "Select an Armature first.")
            return {"CANCELLED"}
        adapter = MANAGER.get_adapter(arm_obj, context.scene.neural_anim)
        ensure_action_and_slot(arm_obj)
        f = context.scene.frame_current
        pbones = arm_obj.pose.bones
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
            if j == 0:
                pb.keyframe_insert(data_path="location", frame=f)
        self.report({"INFO"}, f"Keyframed {len(adapter.bone_names)} bones at frame {f}.")
        return {"FINISHED"}


class NEURALANIM_OT_generate_inbetweens(bpy.types.Operator):
    bl_idname = "neural_anim.generate_inbetweens"
    bl_label = "Generate In-Betweens"
    bl_description = "Fill frames between existing pose keyframes using the offline Heun ODE In-Betweener"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        scene = context.scene
        props = scene.neural_anim
        arm_obj = resolve_target_armature(context)
        if arm_obj is None:
            self.report({"ERROR"}, "Select an Armature or set Target Armature first.")
            return {"CANCELLED"}

        f_start = int(scene.frame_start if props.use_scene_range else props.frame_start)
        f_end = int(scene.frame_end if props.use_scene_range else props.frame_end)
        num_frames = f_end - f_start + 1
        if num_frames < 4 or num_frames > 160:
            self.report({"ERROR"}, f"Frame range length must be between 4 and 160 (got {num_frames}).")
            return {"CANCELLED"}

        kf_frames = get_keyframe_frames(arm_obj, f_start, f_end)
        if len(kf_frames) < 2:
            self.report({"ERROR"}, f"Need at least 2 keyed frames in [{f_start}, {f_end}], found {len(kf_frames)}.")
            return {"CANCELLED"}

        prev_live = props.live_autopose
        props.live_autopose = False
        try:
            adapter, eng = MANAGER.get_inbetweener(arm_obj, props)
            morph, build, anim_tags = MANAGER.resolve_tags(adapter, props)
            kf_pos, kf_rot, kf_root_arm = read_pose_keyframes(scene, arm_obj, adapter, kf_frames)
            kf_rel_idx = [f - f_start for f in kf_frames]

            trv = None
            if abs(float(props.target_forward_speed)) > 1e-4:
                scale = adapter.topo.d_topo if adapter.topo.d_topo > 1e-8 else 1.0
                # Normalized space faces +Z, velocity in D_topo units per second
                trv = np.array([0.0, 0.0, float(props.target_forward_speed) / float(scale)], dtype=np.float32)

            out = eng.inbetween(
                num_frames=num_frames,
                keyframe_indices=kf_rel_idx,
                keyframe_pos=kf_pos,
                keyframe_rot_6d=kf_rot,
                anim_tags=anim_tags,
                rig_morphology_id=morph,
                rig_build_id=build,
                target_root_vel=trv,
                num_steps=int(props.heun_steps),
                cfg_scale=float(props.cfg_scale),
                apply_contact_ik=bool(props.apply_contact_ik),
                seed=int(props.seed) if props.seed >= 0 else None,
            )
            write_sequence_to_action(
                scene=scene,
                arm_obj=arm_obj,
                adapter=adapter,
                M_dcc_seq=out["M_dcc_rotmat"],
                root_pos_norm_seq=out["root_pos"],
                frame_start=f_start,
                root_origin_arm=kf_root_arm[0],
                write_root_translation=bool(props.write_root_translation),
            )
            MANAGER.last_latency_ms = float(out["latency_ms"])
            MANAGER.last_status = (
                f"In-Betweened {num_frames} frames ({len(kf_frames)} KFs) in {MANAGER.last_latency_ms:.0f} ms"
            )
            self.report({"INFO"}, MANAGER.last_status)
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, f"In-Betweener failed: {exc}")
            return {"CANCELLED"}
        finally:
            props.live_autopose = prev_live


class NEURALANIM_OT_generate_seamless_loop(bpy.types.Operator):
    bl_idname = "neural_anim.generate_seamless_loop"
    bl_label = "Generate Seamless Loop"
    bl_description = "Generate an exclusive periodic loop (frame[L]==frame[0]) with C^2 SO(3) wrap closure"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        scene = context.scene
        props = scene.neural_anim
        arm_obj = resolve_target_armature(context)
        if arm_obj is None:
            self.report({"ERROR"}, "Select an Armature or set Target Armature first.")
            return {"CANCELLED"}

        f_start = int(scene.frame_start if props.use_scene_range else props.frame_start)
        f_end = int(scene.frame_end if props.use_scene_range else props.frame_end)
        cycle_frames = f_end - f_start + 1
        if cycle_frames < 8 or cycle_frames > 64:
            self.report({"ERROR"}, f"Seamless loop cycle length must be 8..64 frames (got {cycle_frames}).")
            return {"CANCELLED"}

        kf_frames = get_keyframe_frames(arm_obj, f_start, f_end)
        if len(kf_frames) < 1:
            self.report({"ERROR"}, f"Need at least 1 keyed pose in [{f_start}, {f_end}].")
            return {"CANCELLED"}

        prev_live = props.live_autopose
        props.live_autopose = False
        try:
            adapter, eng = MANAGER.get_inbetweener(arm_obj, props)
            morph, build, anim_tags = MANAGER.resolve_tags(adapter, props)
            kf_pos, kf_rot, kf_root_arm = read_pose_keyframes(scene, arm_obj, adapter, kf_frames)
            kf_rel_idx = [f - f_start for f in kf_frames]

            trv = None
            if abs(float(props.target_forward_speed)) > 1e-4:
                scale = adapter.topo.d_topo if adapter.topo.d_topo > 1e-8 else 1.0
                trv = np.array([0.0, 0.0, float(props.target_forward_speed) / float(scale)], dtype=np.float32)

            out = eng.generate_seamless_loop(
                cycle_frames=cycle_frames,
                cycle_keyframe_indices=kf_rel_idx,
                cycle_keyframe_pos=kf_pos,
                cycle_keyframe_rot_6d=kf_rot,
                in_place=bool(props.in_place_loop),
                target_root_vel=trv,
                anim_tags=anim_tags,
                rig_morphology_id=morph,
                rig_build_id=build,
                num_steps=int(props.heun_steps),
                cfg_scale=float(props.cfg_scale),
                apply_contact_ik=bool(props.apply_contact_ik),
                seed=int(props.seed) if props.seed >= 0 else None,
            )
            write_sequence_to_action(
                scene=scene,
                arm_obj=arm_obj,
                adapter=adapter,
                M_dcc_seq=out["M_dcc_rotmat"],
                root_pos_norm_seq=out["root_pos"],
                frame_start=f_start,
                root_origin_arm=kf_root_arm[0],
                write_root_translation=bool(props.write_root_translation),
            )
            MANAGER.last_latency_ms = float(out["latency_ms"])
            MANAGER.last_status = (
                f"Seamless Loop ({cycle_frames}f, in_place={props.in_place_loop}) in {MANAGER.last_latency_ms:.0f} ms"
            )
            self.report({"INFO"}, MANAGER.last_status)
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, f"Seamless Loop failed: {exc}")
            return {"CANCELLED"}
        finally:
            props.live_autopose = prev_live


CLASSES = (
    NEURALANIM_OT_load_engine,
    NEURALANIM_OT_unload_engine,
    NEURALANIM_OT_pin_selected,
    NEURALANIM_OT_unpin_selected,
    NEURALANIM_OT_clear_pins,
    NEURALANIM_OT_snap_pins_to_pose,
    NEURALANIM_OT_solve_autopose,
    NEURALANIM_OT_keyframe_pose,
    NEURALANIM_OT_generate_inbetweens,
    NEURALANIM_OT_generate_seamless_loop,
)
