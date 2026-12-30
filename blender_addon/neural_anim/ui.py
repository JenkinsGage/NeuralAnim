"""Blender 5.3 PropertyGroup and View3D N-Panel UI for NeuralAnim."""

from __future__ import annotations

from pathlib import Path

import bpy

from .blender_io import PIN_PROP_ARM
from .operators import resolve_target_armature
from .runtime_import import runtime_np
from .session_mgr import MANAGER


def _default_onnx_dir() -> str:
    """Resolve bundled `models/` first (portable Extension), then dev repo `outputs/onnx`."""
    here = Path(__file__).resolve().parent
    bundled = here / "models"
    if (bundled / "inbetween_fp16.onnx").exists():
        return str(bundled)
    if len(here.parents) >= 2:
        dev_out = here.parents[1] / "outputs" / "onnx"
        if (dev_out / "inbetween_fp16.onnx").exists():
            return str(dev_out)
    return str(bundled)


def _poll_armature(_self, obj: bpy.types.Object) -> bool:
    return obj.type == "ARMATURE"


def _on_live_autopose_update(self, context: bpy.types.Context) -> None:
    """Auto-start & warm-prime the ONNX engine immediately when Live Viewport Drag is enabled."""
    if not self.live_autopose:
        return
    arm_obj = resolve_target_armature(context)
    if arm_obj is None:
        return
    try:
        adapter, eng = MANAGER.get_autoposer(arm_obj, self)
        p_cur, r_cur, _ = adapter.read_current_pose(arm_obj)
        eng.prime_warm_start_from_pose(p_cur, r_cur)
        MANAGER.last_status = f"Live ready ({eng.active_ep}, J={len(adapter.bone_names)})"
    except Exception as exc:
        MANAGER.last_status = f"Engine start failed: {exc}"


class NeuralAnimSceneProperties(bpy.types.PropertyGroup):
    # Model & Engine
    onnx_dir: bpy.props.StringProperty(
        name="ONNX Folder",
        description="Directory containing autopose_t1_j64_fp16.onnx, inbetween_fp16.onnx, and rigflow_fp16.onnx.data",
        subtype="DIR_PATH",
        default=_default_onnx_dir(),
    )
    prefer_gpu: bpy.props.BoolProperty(
        name="Use DirectML GPU",
        description="Run ONNX inference on RTX GPU via DmlExecutionProvider",
        default=True,
    )
    target_armature: bpy.props.PointerProperty(
        name="Target Armature",
        type=bpy.types.Object,
        poll=_poll_armature,
    )

    # Rig setup
    forward_axis: bpy.props.EnumProperty(
        name="Forward Axis",
        description="Armature rest-pose forward direction in Blender local space",
        items=[
            ("NEG_Y", "-Y (Blender Front)", "Standard Blender rig facing -Y"),
            ("POS_Y", "+Y", "Rig facing +Y"),
            ("POS_X", "+X", "Rig facing +X"),
            ("NEG_X", "-X", "Rig facing -X"),
        ],
        default="NEG_Y",
    )
    deform_only: bpy.props.BoolProperty(
        name="Deform Bones Only",
        description="Ignore non-deforming helper/IK controller bones (matches training sanitizer)",
        default=True,
    )
    morphology: bpy.props.EnumProperty(
        name="Morphology",
        items=[("AUTO", "Auto", "Infer from bone names & skeleton geometry")]
        + [(m, m.replace("_", " ").title(), f"Rig morphology: {m}") for m in runtime_np.MORPHOLOGY_NAMES],
        default="AUTO",
    )
    build: bpy.props.EnumProperty(
        name="Build",
        items=[("AUTO", "Auto", "Infer from silhouette & rig name")]
        + [(b, b.title(), f"Rig build: {b}") for b in runtime_np.BUILD_NAMES],
        default="AUTO",
    )

    # Auto-Poser settings
    live_autopose: bpy.props.BoolProperty(
        name="Live Viewport Drag",
        description="Continuously solve Auto-Poser (~6-12 ms) as you move NA_Pin_* handles in the 3D Viewport",
        default=False,
        update=_on_live_autopose_update,
    )
    lock_root_rot: bpy.props.BoolProperty(
        name="Lock Root Orientation",
        description="Keep root/pelvis orientation anchored during limb pin dragging (prevents 180-deg flips)",
        default=True,
    )
    pin_rotation: bpy.props.BoolProperty(
        name="Also Pin Rotation",
        description="Newly created pins constrain both bone position and orientation",
        default=False,
    )
    cold_steps: bpy.props.IntProperty(name="Cold Steps", default=6, min=2, max=12)
    warm_steps: bpy.props.IntProperty(name="Warm Steps", default=2, min=1, max=8)
    warm_tau_start: bpy.props.FloatProperty(name="Warm Tau", default=0.65, min=0.2, max=0.9)
    use_dls_ik: bpy.props.BoolProperty(name="DLS IK Snap", default=True)
    ik_iters: bpy.props.IntProperty(name="IK Iters", default=4, min=1, max=10)
    use_contact_floor: bpy.props.BoolProperty(name="Clamp Floor Z", default=False)
    contact_floor_z: bpy.props.FloatProperty(name="Floor Z", default=0.0, unit="LENGTH")

    # In-Betweener & Loop settings
    use_scene_range: bpy.props.BoolProperty(name="Use Scene Frame Range", default=True)
    frame_start: bpy.props.IntProperty(name="Start", default=1, min=0)
    frame_end: bpy.props.IntProperty(name="End", default=32, min=4)
    heun_steps: bpy.props.IntProperty(name="Heun Steps", default=30, min=8, max=60)
    cfg_scale: bpy.props.FloatProperty(name="CFG Scale", default=1.0, min=1.0, max=4.0)
    apply_contact_ik: bpy.props.BoolProperty(name="Contact IK Cleanup", default=True)
    write_root_translation: bpy.props.BoolProperty(name="Write Root Motion", default=True)
    in_place_loop: bpy.props.BoolProperty(name="In-Place Game Loop", default=True)
    target_forward_speed: bpy.props.FloatProperty(
        name="Forward Speed (m/s)",
        description="Optional forward root velocity conditioning (0 = disabled)",
        default=0.0,
        min=-10.0,
        max=20.0,
    )
    seed: bpy.props.IntProperty(name="Seed (-1=Random)", default=42, min=-1, max=2**30)
    show_tags: bpy.props.BoolProperty(name="Action & Style Tags", default=False)

    # 12 Action + 4 Style multi-hot tags (exact match to AGENTS.md)
    tag_idle: bpy.props.BoolProperty(name="Idle", default=False)
    tag_walk: bpy.props.BoolProperty(name="Walk", default=False)
    tag_run: bpy.props.BoolProperty(name="Run", default=False)
    tag_sprint: bpy.props.BoolProperty(name="Sprint", default=False)
    tag_jump: bpy.props.BoolProperty(name="Jump", default=False)
    tag_sneak: bpy.props.BoolProperty(name="Sneak", default=False)
    tag_attack: bpy.props.BoolProperty(name="Attack", default=False)
    tag_hit: bpy.props.BoolProperty(name="Hit", default=False)
    tag_fly: bpy.props.BoolProperty(name="Fly", default=False)
    tag_swim: bpy.props.BoolProperty(name="Swim", default=False)
    tag_turn: bpy.props.BoolProperty(name="Turn", default=False)
    tag_crouch: bpy.props.BoolProperty(name="Crouch", default=False)
    tag_realistic: bpy.props.BoolProperty(name="Realistic", default=False)
    tag_stylized: bpy.props.BoolProperty(name="Stylized", default=False)
    tag_heavy: bpy.props.BoolProperty(name="Heavy", default=False)
    tag_injured: bpy.props.BoolProperty(name="Injured", default=False)


class NEURALANIM_PT_main_panel(bpy.types.Panel):
    bl_label = "NeuralAnim"
    bl_idname = "NEURALANIM_PT_main_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "NeuralAnim"

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        scene = context.scene
        props = scene.neural_anim
        arm_obj = resolve_target_armature(context)

        # --- Engine & Rig Status ---
        box = layout.box()
        is_running = bool(MANAGER.sessions)
        box.label(text="Engine (Auto-Starts on Action)", icon="PREFERENCES")
        box.prop(props, "onnx_dir", text="Models")
        row = box.row(align=True)
        row.prop(props, "prefer_gpu", toggle=True)
        stop_col = row.row(align=True)
        stop_col.enabled = is_running
        stop_col.operator("neural_anim.stop_engine", text="Stop Engine", icon="PAUSE")

        ep_icon = "CHECKMARK" if MANAGER.active_ep == "DmlExecutionProvider" else "INFO"
        ep_label = MANAGER.active_ep if is_running else "Standby (starts automatically)"
        box.label(text=f"Backend: {ep_label}", icon=ep_icon)
        box.label(text=f"Status: {MANAGER.last_status}")

        box.separator()
        box.prop(props, "target_armature", text="Rig")
        row = box.row(align=True)
        row.prop(props, "forward_axis", text="Fwd")
        row.prop(props, "deform_only", toggle=True)
        row = box.row(align=True)
        row.prop(props, "morphology", text="")
        row.prop(props, "build", text="")

        # --- Real-Time Auto-Poser ---
        box = layout.box()
        pin_cnt = (
            sum(1 for o in scene.objects if arm_obj is not None and o.get(PIN_PROP_ARM) == arm_obj.name)
            if arm_obj is not None
            else 0
        )
        box.label(text=f"Auto-Poser (T=1, {pin_cnt} pins)", icon="OUTLINER_OB_ARMATURE")
        row = box.row(align=True)
        row.operator("neural_anim.pin_selected", icon="PINNED")
        row.operator("neural_anim.unpin_selected", text="Unpin", icon="UNPINNED")
        row.operator("neural_anim.clear_pins", text="", icon="TRASH")

        row = box.row(align=True)
        row.prop(props, "live_autopose", toggle=True, icon="RADIOBUT_ON" if props.live_autopose else "RADIOBUT_OFF")
        op = row.operator("neural_anim.solve_autopose", text="Solve Once", icon="POSE_HLT")
        op.warm_start = False

        row = box.row(align=True)
        row.operator("neural_anim.snap_pins_to_pose", icon="SNAP_ON")
        row.operator("neural_anim.keyframe_pose", icon="KEY_HLT")

        col = box.column(align=True)
        row = col.row(align=True)
        row.prop(props, "lock_root_rot", toggle=True)
        row.prop(props, "pin_rotation", toggle=True)
        row = col.row(align=True)
        row.prop(props, "cold_steps")
        row.prop(props, "warm_steps")
        row = col.row(align=True)
        row.prop(props, "use_dls_ik", toggle=True)
        if props.use_dls_ik:
            row.prop(props, "ik_iters")
        row = col.row(align=True)
        row.prop(props, "use_contact_floor", toggle=True)
        if props.use_contact_floor:
            row.prop(props, "contact_floor_z")

        # --- Offline In-Betweener & Seamless Loop ---
        box = layout.box()
        box.label(text="In-Betweener & Seamless Loop", icon="ACTION")
        box.prop(props, "use_scene_range")
        if not props.use_scene_range:
            row = box.row(align=True)
            row.prop(props, "frame_start")
            row.prop(props, "frame_end")
        row = box.row(align=True)
        row.prop(props, "heun_steps")
        row.prop(props, "cfg_scale")
        row = box.row(align=True)
        row.prop(props, "apply_contact_ik", toggle=True)
        row.prop(props, "write_root_translation", toggle=True)
        row = box.row(align=True)
        row.prop(props, "in_place_loop", toggle=True)
        row.prop(props, "target_forward_speed")
        box.prop(props, "seed")

        # Collapsible Action & Style Tag Grid
        row = box.row()
        row.prop(
            props,
            "show_tags",
            icon="TRIA_DOWN" if props.show_tags else "TRIA_RIGHT",
            emboss=False,
        )
        if props.show_tags:
            grid = box.grid_flow(columns=3, even_columns=True, align=True)
            for name in runtime_np.ACTION_TAG_NAMES:
                grid.prop(props, f"tag_{name}", toggle=True)
            box.label(text="Style:")
            row = box.row(align=True)
            for name in runtime_np.STYLE_TAG_NAMES:
                row.prop(props, f"tag_{name}", toggle=True)

        box.separator()
        box.operator("neural_anim.generate_inbetweens", icon="RENDER_ANIMATION")
        box.operator("neural_anim.generate_seamless_loop", icon="FILE_REFRESH")


CLASSES = (
    NeuralAnimSceneProperties,
    NEURALANIM_PT_main_panel,
)
