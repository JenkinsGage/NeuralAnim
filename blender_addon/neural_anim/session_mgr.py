"""Cached ONNX DirectML session & per-Armature engine manager for Blender 5.3."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import bpy
import numpy as np

from .blender_io import BlenderRigAdapter
from .runtime_import import runtime_np


class NeuralAnimManager:
    """Caches shared ONNX Runtime sessions and per-armature AutoPoser/InBetweener engines."""

    def __init__(self) -> None:
        self.onnx_dir: Path | None = None
        self.sessions: dict[str, tuple[Any, str]] = {}
        self.active_ep: str = "unloaded"
        self.adapters: dict[tuple[str, str, bool, int], BlenderRigAdapter] = {}
        self.autoposers: dict[tuple[str, str, bool, int], Any] = {}
        self.inbetweeners: dict[tuple[str, str, bool, int], Any] = {}
        self.last_latency_ms: float = 0.0
        self.last_status: str = "Idle"
        self.is_solving: bool = False

    def clear(self) -> None:
        self.sessions.clear()
        self.adapters.clear()
        self.autoposers.clear()
        self.inbetweeners.clear()
        self.onnx_dir = None
        self.active_ep = "unloaded"
        self.last_status = "Unloaded"

    def ensure_onnx_dir(self, onnx_dir_str: str) -> Path:
        p = Path(bpy.path.abspath(onnx_dir_str)).resolve()
        if not (p / "inbetween_fp16.onnx").exists():
            raise FileNotFoundError(f"inbetween_fp16.onnx not found in: {p}")
        if self.onnx_dir != p:
            self.clear()
            self.onnx_dir = p
        return p

    def _rig_key(self, arm_obj: bpy.types.Object, props: Any) -> tuple[str, str, bool, int]:
        return (
            arm_obj.name,
            str(props.forward_axis),
            bool(props.deform_only),
            len(arm_obj.data.bones),
        )

    def get_adapter(self, arm_obj: bpy.types.Object, props: Any) -> BlenderRigAdapter:
        key = self._rig_key(arm_obj, props)
        if key not in self.adapters:
            self.adapters[key] = BlenderRigAdapter.from_armature(
                arm_obj,
                forward_axis=str(props.forward_axis),
                deform_only=bool(props.deform_only),
            )
        return self.adapters[key]

    def resolve_tags(self, adapter: BlenderRigAdapter, props: Any) -> tuple[int, int, np.ndarray]:
        morph = adapter.auto_morph_id if props.morphology == "AUTO" else runtime_np.MORPHOLOGY_TO_ID[props.morphology]
        build = adapter.auto_build_id if props.build == "AUTO" else runtime_np.BUILD_TO_ID[props.build]
        anim_tags = np.zeros((runtime_np.NUM_ANIM_TAGS,), dtype=np.float32)
        for i, name in enumerate(runtime_np.ANIM_TAG_NAMES):
            if getattr(props, f"tag_{name}", False):
                anim_tags[i] = 1.0
        return morph, build, anim_tags

    def get_autoposer(self, arm_obj: bpy.types.Object, props: Any) -> tuple[BlenderRigAdapter, Any]:
        onnx_dir = self.ensure_onnx_dir(props.onnx_dir)
        adapter = self.get_adapter(arm_obj, props)
        key = self._rig_key(arm_obj, props)
        morph, build, anim_tags = self.resolve_tags(adapter, props)
        if key not in self.autoposers:
            eng = runtime_np.OnnxAutoPoserEngine(
                onnx_dir=onnx_dir,
                topo=adapter.topo,
                rig_morphology_id=morph,
                rig_build_id=build,
                joint_role_ids=adapter.joint_role_ids,
                prefer_dml=bool(props.prefer_gpu),
                sessions=self.sessions,
            )
            self.autoposers[key] = eng
            self.active_ep = eng.active_ep
        eng = self.autoposers[key]
        eng.set_tags(rig_morphology_id=morph, rig_build_id=build, anim_tags=anim_tags)
        return adapter, eng

    def get_inbetweener(self, arm_obj: bpy.types.Object, props: Any) -> tuple[BlenderRigAdapter, Any]:
        onnx_dir = self.ensure_onnx_dir(props.onnx_dir)
        adapter = self.get_adapter(arm_obj, props)
        key = self._rig_key(arm_obj, props)
        morph, build, _ = self.resolve_tags(adapter, props)
        fps = float(bpy.context.scene.render.fps) / max(float(bpy.context.scene.render.fps_base), 1e-6)
        if key not in self.inbetweeners:
            eng = runtime_np.OnnxInBetweenerEngine(
                onnx_dir=onnx_dir,
                topo=adapter.topo,
                rig_morphology_id=morph,
                rig_build_id=build,
                joint_role_ids=adapter.joint_role_ids,
                fps=fps,
                prefer_dml=bool(props.prefer_gpu),
                sessions=self.sessions,
            )
            self.inbetweeners[key] = eng
            self.active_ep = eng.active_ep
        else:
            self.inbetweeners[key].fps = fps
        return adapter, self.inbetweeners[key]


MANAGER = NeuralAnimManager()
