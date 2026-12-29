"""NeuralAnim Blender 5.3 Addon — Topology-Invariant Auto-Poser & In-Betweener (Zero PyTorch)."""

from __future__ import annotations

import bpy
from bpy.app.handlers import persistent

from .blender_io import PIN_PROP_ARM
from .operators import CLASSES as OP_CLASSES, run_autopose_for_armature
from .session_mgr import MANAGER
from .ui import CLASSES as UI_CLASSES, NeuralAnimSceneProperties

bl_info = {
    "name": "NeuralAnim — Topology-Invariant Auto-Poser & In-Betweener",
    "author": "NeuralAnim",
    "version": (1, 0, 0),
    "blender": (5, 0, 0),
    "location": "View3D > Sidebar (N) > NeuralAnim",
    "description": "Real-time DirectML ONNX Auto-Poser (<15ms) and Offline Heun In-Betweener / Seamless Loop Generator",
    "category": "Animation",
}


@persistent
def _on_depsgraph_update_post(scene: bpy.types.Scene, depsgraph: bpy.types.Depsgraph) -> None:
    """Real-time live pin-dragging callback: solves warm-started Auto-Poser when a pin Empty moves."""
    if MANAGER.is_solving or scene is None or not hasattr(scene, "neural_anim"):
        return
    props = scene.neural_anim
    if not props.live_autopose:
        return

    moved_armatures: set[str] = set()
    for upd in depsgraph.updates:
        if not upd.is_updated_transform:
            continue
        ident = upd.id
        if isinstance(ident, bpy.types.Object):
            arm_name = ident.get(PIN_PROP_ARM)
            if arm_name:
                moved_armatures.add(str(arm_name))

    if not moved_armatures:
        return

    for arm_name in moved_armatures:
        arm_obj = scene.objects.get(arm_name)
        if arm_obj is not None and arm_obj.type == "ARMATURE":
            try:
                run_autopose_for_armature(scene, arm_obj, warm_start=True)
            except Exception as exc:
                MANAGER.last_status = f"Live error: {exc}"


_ALL_CLASSES = (*UI_CLASSES, *OP_CLASSES)


def register() -> None:
    for cls in _ALL_CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.neural_anim = bpy.props.PointerProperty(type=NeuralAnimSceneProperties)
    if _on_depsgraph_update_post not in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.append(_on_depsgraph_update_post)


def unregister() -> None:
    if _on_depsgraph_update_post in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.remove(_on_depsgraph_update_post)
    MANAGER.clear()
    if hasattr(bpy.types.Scene, "neural_anim"):
        del bpy.types.Scene.neural_anim
    for cls in reversed(_ALL_CLASSES):
        bpy.utils.unregister_class(cls)
