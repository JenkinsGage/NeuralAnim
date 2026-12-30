"""Headless Blender 5.3 end-to-end verification of the NeuralAnim addon (Zero PyTorch + DirectML)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import addon_utils
import bpy
from bpy_extras import anim_utils
from mathutils import Vector


def _build_test_humanoid_armature() -> bpy.types.Object:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    arm_data = bpy.data.armatures.new("TestHumanoid")
    arm_obj = bpy.data.objects.new("TestHumanoid", arm_data)
    bpy.context.scene.collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    arm_obj.select_set(True)

    # (name, parent, head, tail) in Blender Z-up, -Y forward
    spec = [
        ("Hips", None, (0.0, 0.0, 1.00), (0.0, 0.0, 1.15)),
        ("Spine", "Hips", (0.0, 0.0, 1.15), (0.0, 0.0, 1.35)),
        ("Chest", "Spine", (0.0, 0.0, 1.35), (0.0, 0.0, 1.52)),
        ("Neck", "Chest", (0.0, 0.0, 1.52), (0.0, 0.0, 1.66)),
        ("Head", "Neck", (0.0, 0.0, 1.66), (0.0, 0.0, 1.84)),
        ("Shoulder_L", "Chest", (0.14, 0.0, 1.44), (0.36, 0.0, 1.42)),
        ("UpperArm_L", "Shoulder_L", (0.36, 0.0, 1.42), (0.60, 0.03, 1.40)),
        ("ForeArm_L", "UpperArm_L", (0.60, 0.03, 1.40), (0.80, 0.03, 1.38)),
        ("Hand_L", "ForeArm_L", (0.80, 0.03, 1.38), (0.92, 0.03, 1.38)),
        ("Shoulder_R", "Chest", (-0.14, 0.0, 1.44), (-0.36, 0.0, 1.42)),
        ("UpperArm_R", "Shoulder_R", (-0.36, 0.0, 1.42), (-0.60, 0.03, 1.40)),
        ("ForeArm_R", "UpperArm_R", (-0.60, 0.03, 1.40), (-0.80, 0.03, 1.38)),
        ("Hand_R", "ForeArm_R", (-0.80, 0.03, 1.38), (-0.92, 0.03, 1.38)),
        ("UpLeg_L", "Hips", (0.10, 0.0, 0.94), (0.11, -0.02, 0.50)),
        ("Leg_L", "UpLeg_L", (0.11, -0.02, 0.50), (0.11, 0.02, 0.08)),
        ("Foot_L", "Leg_L", (0.11, 0.02, 0.08), (0.11, -0.14, 0.02)),
        ("UpLeg_R", "Hips", (-0.10, 0.0, 0.94), (-0.11, -0.02, 0.50)),
        ("Leg_R", "UpLeg_R", (-0.11, -0.02, 0.50), (-0.11, 0.02, 0.08)),
        ("Foot_R", "Leg_R", (-0.11, 0.02, 0.08), (-0.11, -0.14, 0.02)),
    ]

    bpy.ops.object.mode_set(mode="EDIT")
    ebones = arm_data.edit_bones
    created = {}
    for name, parent, head, tail in spec:
        eb = ebones.new(name)
        eb.head = Vector(head)
        eb.tail = Vector(tail)
        eb.use_deform = True
        if parent is not None:
            eb.parent = created[parent]
        created[name] = eb
    bpy.ops.object.mode_set(mode="POSE")
    return arm_obj


def main() -> None:
    assert "torch" not in sys.modules, "PyTorch must NOT be loaded in Blender!"
    arm_obj = _build_test_humanoid_armature()
    addon_utils.enable("neural_anim", default_set=False)
    import neural_anim
    from neural_anim.session_mgr import MANAGER
    scene = bpy.context.scene
    props = scene.neural_anim
    props.onnx_dir = r"J:\Projects\DL\NeuralAnim\outputs\onnx"
    props.target_armature = arm_obj
    props.forward_axis = "NEG_Y"
    props.lock_root_rot = True
    props.cold_steps = 6
    props.use_dls_ik = True
    props.ik_iters = 4
    props.seed = 42

    # 1. Pin 5 body effectors — engine must auto-start on first action with ZERO manual load call!
    assert not MANAGER.sessions
    for pb in arm_obj.pose.bones:
        sel = pb.name in {"Head", "Hand_L", "Hand_R", "Foot_L", "Foot_R"}
        if hasattr(pb, "select"):
            pb.select = sel
        else:
            pb.bone.select = sel
    assert bpy.ops.neural_anim.pin_selected() == {"FINISHED"}
    print(f"AUTO_STARTED_EP={MANAGER.active_ep}")
    assert MANAGER.active_ep == "DmlExecutionProvider", f"Expected DirectML, got {MANAGER.active_ep}"

    hand_pin = bpy.data.objects["NA_Pin_Hand_L"]
    hand_pin.location = hand_pin.location + Vector((-0.18, -0.18, 0.14))
    bpy.context.view_layer.update()

    # Warmup + timed Auto-Poser solve
    assert bpy.ops.neural_anim.solve_autopose(warm_start=False) == {"FINISHED"}
    assert bpy.ops.neural_anim.solve_autopose(warm_start=False) == {"FINISHED"}
    cold_ms = MANAGER.last_latency_ms
    bpy.context.view_layer.update()

    hand_world_after = (arm_obj.matrix_world @ arm_obj.pose.bones["Hand_L"].matrix).translation
    pin_err_mm = (hand_world_after - hand_pin.matrix_world.translation).length * 1000.0
    print(f"BLENDER_AUTOPOSE: cold_ms={cold_ms:.2f} | Hand_L_pin_err_mm={pin_err_mm:.3f}")
    assert pin_err_mm < 2.0, f"Hand_L pin error too large: {pin_err_mm:.3f} mm"
    assert cold_ms < 33.0, f"Auto-Poser cold latency too slow: {cold_ms:.2f} ms"

    # Warm-start solve (interactive drag)
    hand_pin.location = hand_pin.location + Vector((0.02, -0.02, 0.02))
    bpy.context.view_layer.update()
    assert bpy.ops.neural_anim.solve_autopose(warm_start=True) == {"FINISHED"}
    warm_ms = MANAGER.last_latency_ms
    bpy.context.view_layer.update()
    hand_world_warm = (arm_obj.matrix_world @ arm_obj.pose.bones["Hand_L"].matrix).translation
    warm_err_mm = (hand_world_warm - hand_pin.matrix_world.translation).length * 1000.0
    print(f"BLENDER_AUTOPOSE_WARM: warm_ms={warm_ms:.2f} | Hand_L_pin_err_mm={warm_err_mm:.3f}")
    assert warm_err_mm < 2.0 and warm_ms < 20.0

    # 3. Keyframe poses at Frame 1 and Frame 16, then run In-Betweener (Blender 5.3 Slotted Actions!)
    scene.frame_start = 1
    scene.frame_end = 16
    scene.frame_set(1)
    assert bpy.ops.neural_anim.keyframe_pose() == {"FINISHED"}

    hand_pin.location = hand_pin.location + Vector((-0.08, -0.05, -0.10))
    bpy.context.view_layer.update()
    assert bpy.ops.neural_anim.solve_autopose(warm_start=True) == {"FINISHED"}
    scene.frame_set(16)
    assert bpy.ops.neural_anim.keyframe_pose() == {"FINISHED"}

    props.heun_steps = 12
    props.tag_walk = True
    props.cfg_scale = 1.25
    assert bpy.ops.neural_anim.generate_inbetweens() == {"FINISHED"}
    ib_ms = MANAGER.last_latency_ms

    cbag = anim_utils.animdata_get_channelbag_for_assigned_slot(arm_obj.animation_data)
    assert cbag is not None and len(cbag.fcurves) > 0
    kframes = sorted({int(round(kp.co.x)) for fc in cbag.fcurves for kp in fc.keyframe_points})
    print(f"BLENDER_INBETWEEN: ms={ib_ms:.0f} | fcurves={len(cbag.fcurves)} | keyed_frames={len(kframes)} ({kframes[0]}..{kframes[-1]})")
    assert len(kframes) == 16 and kframes[0] == 1 and kframes[-1] == 16

    # 4. Seamless Loop (12 frames, in-place)
    scene.frame_start = 1
    scene.frame_end = 12
    props.in_place_loop = True
    assert bpy.ops.neural_anim.generate_seamless_loop() == {"FINISHED"}
    loop_ms = MANAGER.last_latency_ms
    print(f"BLENDER_SEAMLESS_LOOP: ms={loop_ms:.0f} | status={MANAGER.last_status}")

    # Verify zero PyTorch was imported anywhere and Stop Engine frees all sessions cleanly
    assert "torch" not in sys.modules
    assert bpy.ops.neural_anim.stop_engine() == {"FINISHED"}
    assert not MANAGER.sessions and not props.live_autopose
    print("BLENDER_53_END_TO_END_PASSED!")


if __name__ == "__main__":
    main()
