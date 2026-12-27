#!/usr/bin/env python3
"""Export RigFlowTransformer (full_a100 / pilot_l4) to mixed-precision FP16 ONNX (opset 18/20).

Exports two ONNX graphs sharing ONE deduplicated external weights file (`rigflow_fp16.onnx.data`):
  1. `autopose_t1_j64_fp16.onnx`: Static `B=1, T=1, J=64` Auto-Poser graph (Temporal Attention
     and per-frame `target_root_vel` conditioning cleanly omitted).
  2. `inbetween_fp16.onnx`: Dynamic `(T, J)` In-Betweener graph (full Temporal Attention +
     1D temporal RoPE + `target_root_vel` + `mask_root_vel`).

Precision policy:
  - All Linear/MatMul/Embedding weights and activations stored & executed in IEEE FP16.
  - All `LayerNormalization` and `Softmax` ops (plus sinusoidal time & RoPE trig) kept strictly
    in FP32 for numerical stability.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Iterator, Sequence

import onnx
from onnx import TensorProto, numpy_helper
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.model import (
    COND_DIM,
    STATE_DIM,
    ModelConfig,
    RigFlowTransformer,
)
from src.tags import NUM_ANIM_TAGS


# ---------------------------------------------------------------------------
# Export-time FP32 LayerNorm / Softmax context & clean ONNX wrappers
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _fp32_norm_and_softmax_context() -> Iterator[None]:
    """Keep LayerNormalization and Softmax strictly in FP32 during FP16 ONNX tracing."""
    orig_ln_fwd = nn.LayerNorm.forward
    orig_softmax = F.softmax
    orig_sdpa = F.scaled_dot_product_attention

    def _fp32_ln_fwd(self: nn.LayerNorm, x: Tensor) -> Tensor:
        return orig_ln_fwd(self, x.float()).to(dtype=x.dtype)

    def _fp32_softmax(
        input: Tensor,
        dim: int | None = None,
        _stacklevel: int = 3,
        dtype: torch.dtype | None = None,
    ) -> Tensor:
        target_dtype = dtype if dtype is not None else input.dtype
        return orig_softmax(input.float(), dim=dim).to(dtype=target_dtype)

    def _fp32_sdpa(
        query: Tensor,
        key: Tensor,
        value: Tensor,
        attn_mask: Tensor | None = None,
        dropout_p: float = 0.0,
        is_causal: bool = False,
        scale: float | None = None,
        enable_gqa: bool = False,
    ) -> Tensor:
        dh = query.shape[-1]
        sc = (1.0 / (float(dh) ** 0.5)) if scale is None else float(scale)
        scores = torch.matmul(query, key.transpose(-2, -1)) * sc
        if attn_mask is not None:
            scores = scores + attn_mask.to(dtype=scores.dtype)
        attn = orig_softmax(scores.float(), dim=-1).to(dtype=query.dtype)
        return torch.matmul(attn, value)

    nn.LayerNorm.forward = _fp32_ln_fwd  # type: ignore[method-assign]
    F.softmax = _fp32_softmax  # type: ignore[assignment]
    F.scaled_dot_product_attention = _fp32_sdpa  # type: ignore[assignment]
    try:
        yield
    finally:
        nn.LayerNorm.forward = orig_ln_fwd  # type: ignore[method-assign]
        F.softmax = orig_softmax  # type: ignore[assignment]
        F.scaled_dot_product_attention = orig_sdpa  # type: ignore[assignment]


class AutoPoseOnnxWrapper(nn.Module):
    """Static B=1, T=1, J=J_static wrapper (Temporal Attention & target_root_vel omitted)."""

    def __init__(self, model: RigFlowTransformer, max_chains: int = 64) -> None:
        super().__init__()
        self.model = model
        self.max_chains = int(max_chains)

    def forward(
        self,
        x_tau: Tensor,
        c: Tensor,
        tau: Tensor,
        d_geo: Tensor,
        d_euc: Tensor,
        rel_type: Tensor,
        chain_ids: Tensor,
        joint_mask: Tensor,
        rig_morphology_id: Tensor,
        rig_build_id: Tensor,
        anim_tags: Tensor,
        joint_role_ids: Tensor,
    ) -> Tensor:
        return self.model(
            x_tau=x_tau,
            c=c,
            tau=tau,
            d_geo=d_geo,
            d_euc=d_euc,
            rel_type=rel_type,
            chain_ids=chain_ids,
            joint_mask=joint_mask,
            max_chains=self.max_chains,
            rig_morphology_id=rig_morphology_id,
            rig_build_id=rig_build_id,
            anim_tags=anim_tags,
            joint_role_ids=joint_role_ids,
            target_root_vel=None,
            mask_root_vel=None,
            return_chain_latents=False,
        )


class InBetweenOnnxWrapper(nn.Module):
    """Dynamic (T, J) wrapper with full Temporal Attention, 1D RoPE, and target_root_vel."""

    def __init__(self, model: RigFlowTransformer) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        x_tau: Tensor,
        c: Tensor,
        tau: Tensor,
        d_geo: Tensor,
        d_euc: Tensor,
        rel_type: Tensor,
        chain_ids: Tensor,
        joint_mask: Tensor,
        rig_morphology_id: Tensor,
        rig_build_id: Tensor,
        anim_tags: Tensor,
        joint_role_ids: Tensor,
        target_root_vel: Tensor,
        mask_root_vel: Tensor,
    ) -> Tensor:
        # Upper bound c_max = J avoids data-dependent .item() while supporting any J-joint topology
        j_dyn = chain_ids.shape[1]
        return self.model(
            x_tau=x_tau,
            c=c,
            tau=tau,
            d_geo=d_geo,
            d_euc=d_euc,
            rel_type=rel_type,
            chain_ids=chain_ids,
            joint_mask=joint_mask,
            max_chains=j_dyn,
            rig_morphology_id=rig_morphology_id,
            rig_build_id=rig_build_id,
            anim_tags=anim_tags,
            joint_role_ids=joint_role_ids,
            target_root_vel=target_root_vel,
            mask_root_vel=mask_root_vel,
            return_chain_latents=False,
        )


# ---------------------------------------------------------------------------
# Model conversion & shared external weights packer
# ---------------------------------------------------------------------------


def build_mixed_fp16_model(
    cfg: ModelConfig,
    state_dict: dict[str, Tensor],
    device: torch.device,
) -> RigFlowTransformer:
    """Instantiate RigFlowTransformer in FP16 with LayerNorm parameters kept in FP32."""
    model = RigFlowTransformer(cfg).to(device=device, dtype=torch.float16).eval()
    fp16_sd = {k: v.to(device=device, dtype=torch.float16) if v.is_floating_point() else v.to(device=device) for k, v in state_dict.items()}
    model.load_state_dict(fp16_sd)
    for mod in model.modules():
        if isinstance(mod, nn.LayerNorm):
            mod.float()
    return model


def _tensor_raw_bytes(init: TensorProto) -> bytes:
    if init.raw_data:
        return bytes(init.raw_data)
    return numpy_helper.to_array(init).tobytes()


def pack_shared_external_weights(
    models: list[tuple[Path, onnx.ModelProto]],
    data_filename: str = "rigflow_fp16.onnx.data",
    size_threshold_bytes: int = 1024,
    alignment: int = 64,
) -> dict[str, Any]:
    """Deduplicate & pack external initializers across multiple ONNX graphs into one .onnx.data file."""
    out_dir = models[0][0].parent
    out_dir.mkdir(parents=True, exist_ok=True)
    data_path = out_dir / data_filename

    blob = bytearray()
    dedup_table: dict[tuple[int, tuple[int, ...], str], tuple[int, int]] = {}
    total_refs = 0
    unique_tensors = 0

    for _, model_proto in models:
        for init in model_proto.graph.initializer:
            raw = _tensor_raw_bytes(init)
            if len(raw) < size_threshold_bytes:
                continue
            total_refs += 1
            key = (int(init.data_type), tuple(int(d) for d in init.dims), hashlib.sha256(raw).hexdigest())
            if key in dedup_table:
                offset, length = dedup_table[key]
            else:
                pad = (-len(blob)) % alignment
                if pad:
                    blob.extend(b"\x00" * pad)
                offset = len(blob)
                length = len(raw)
                blob.extend(raw)
                dedup_table[key] = (offset, length)
                unique_tensors += 1

            # Clear inline tensor payloads and attach external_data reference
            init.ClearField("raw_data")
            init.ClearField("float_data")
            init.ClearField("int32_data")
            init.ClearField("int64_data")
            init.ClearField("double_data")
            init.ClearField("uint64_data")
            init.ClearField("string_data")
            init.ClearField("external_data")
            init.data_location = TensorProto.EXTERNAL

            for k, v in (
                ("location", data_filename),
                ("offset", str(offset)),
                ("length", str(length)),
            ):
                entry = init.external_data.add()
                entry.key = k
                entry.value = v

    data_path.write_bytes(bytes(blob))
    for out_path, model_proto in models:
        onnx.save_model(model_proto, str(out_path))
        onnx.checker.check_model(str(out_path))

    return {
        "data_file": str(data_path),
        "data_size_mb": round(len(blob) / (1024.0 * 1024.0), 2),
        "total_external_refs": total_refs,
        "unique_external_tensors": unique_tensors,
        "dedup_savings_refs": total_refs - unique_tensors,
    }


def sanitize_for_directml(model_proto: onnx.ModelProto) -> int:
    """Clear `allowzero=1` on Reshape nodes (unsupported by DirectML MLOperatorAuthorImpl).

    PyTorch 2.11's onnxscript MaterializeReshapeShape rewriter sets `allowzero=1` even when no
    dimension can ever be 0. Resetting `allowzero=0` preserves identical semantics while allowing
    full DirectML GPU execution on both static and dynamic (T, J) graphs.
    """
    fixed = 0
    for node in model_proto.graph.node:
        if node.op_type == "Reshape":
            for attr in node.attribute:
                if attr.name == "allowzero" and attr.i != 0:
                    attr.i = 0
                    fixed += 1
    return fixed


def inspect_graph_precision(model_proto: onnx.ModelProto) -> dict[str, Any]:
    """Summarize node ops, initializer dtypes, and verify LayerNorm/Softmax stay FP32."""
    dtype_names = {
        TensorProto.FLOAT: "fp32",
        TensorProto.FLOAT16: "fp16",
        TensorProto.INT64: "int64",
        TensorProto.INT32: "int32",
        TensorProto.BOOL: "bool",
    }
    vi_types: dict[str, int] = {}
    for v in list(model_proto.graph.value_info) + list(model_proto.graph.input) + list(model_proto.graph.output):
        vi_types[v.name] = v.type.tensor_type.elem_type
    for init in model_proto.graph.initializer:
        vi_types[init.name] = init.data_type

    init_dtypes: dict[str, int] = {}
    for init in model_proto.graph.initializer:
        name = dtype_names.get(init.data_type, str(init.data_type))
        init_dtypes[name] = init_dtypes.get(name, 0) + 1

    ln_types = sorted({dtype_names.get(vi_types.get(n.input[0], -1), "?") for n in model_proto.graph.node if n.op_type == "LayerNormalization"})
    sm_types = sorted({dtype_names.get(vi_types.get(n.input[0], -1), "?") for n in model_proto.graph.node if n.op_type == "Softmax"})
    ops = sorted({n.op_type for n in model_proto.graph.node})
    has_rope = any(n.op_type == "Range" for n in model_proto.graph.node)

    return {
        "num_nodes": len(model_proto.graph.node),
        "ops": ops,
        "initializer_dtypes": init_dtypes,
        "layernorm_input_dtypes": ln_types,
        "softmax_input_dtypes": sm_types,
        "has_dynamic_range": has_rope,
    }


def export_rigflow_onnx(
    out_dir: Path,
    ckpt_path: Path | None = None,
    preset: str = "full_a100",
    opset: int = 18,
    autopose_joints: int = 64,
    autopose_max_chains: int = 64,
    data_filename: str = "rigflow_fp16.onnx.data",
    use_ema: bool = True,
) -> dict[str, Any]:
    """Export both Auto-Poser and In-Betweener FP16 ONNX graphs sharing one .onnx.data file."""
    if opset not in (18, 20):
        raise ValueError(f"Expected opset 18 or 20, got {opset}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if ckpt_path is not None:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        cfg = ModelConfig(**ckpt["cfg"]) if "cfg" in ckpt else ModelConfig.from_preset(preset)
        if use_ema and "ema" in ckpt and isinstance(ckpt["ema"], dict) and "state_dict" in ckpt["ema"]:
            sd = ckpt["ema"]["state_dict"]
        else:
            sd = ckpt["model"]
    else:
        cfg = ModelConfig.from_preset(preset)
        tmp_m = RigFlowTransformer(cfg).to(device).eval()
        # Give tiny non-zero values to zero-initialized gates ONLY when exporting an untrained
        # architecture-only smoke model so ONNX constant folding does not prune active subgraphs.
        with torch.no_grad():
            for blk in tmp_m.blocks:
                if blk.chain_sidepath is not None:
                    blk.chain_sidepath.gate.fill_(1e-3)
        sd = tmp_m.state_dict()

    model_fp16 = build_mixed_fp16_model(cfg, sd, device=device)
    num_params = model_fp16.num_parameters(trainable_only=False)

    out_dir.mkdir(parents=True, exist_ok=True)
    ap_path = out_dir / f"autopose_t1_j{autopose_joints}_fp16.onnx"
    ib_path = out_dir / "inbetween_fp16.onnx"

    ap_input_names = [
        "x_tau", "c", "tau", "d_geo", "d_euc", "rel_type", "chain_ids", "joint_mask",
        "rig_morphology_id", "rig_build_id", "anim_tags", "joint_role_ids",
    ]
    ib_input_names = ap_input_names + ["target_root_vel", "mask_root_vel"]

    # Sample inputs for export
    J_ap = int(autopose_joints)
    ap_args = (
        torch.randn(1, 1, J_ap, STATE_DIM, device=device, dtype=torch.float16),
        torch.randn(1, 1, J_ap, COND_DIM, device=device, dtype=torch.float16),
        torch.tensor([0.5], device=device, dtype=torch.float32),
        torch.rand(1, J_ap, J_ap, device=device, dtype=torch.float16),
        torch.rand(1, J_ap, J_ap, device=device, dtype=torch.float16),
        torch.randint(0, cfg.num_relations, (1, J_ap, J_ap), device=device, dtype=torch.int64),
        torch.randint(0, min(16, J_ap), (1, J_ap), device=device, dtype=torch.int64),
        torch.ones(1, J_ap, device=device, dtype=torch.bool),
        torch.tensor([1], device=device, dtype=torch.int64),
        torch.tensor([2], device=device, dtype=torch.int64),
        torch.zeros(1, NUM_ANIM_TAGS, device=device, dtype=torch.float16),
        torch.zeros(1, J_ap, device=device, dtype=torch.int64),
    )

    T_ib, J_ib = 16, 48
    ib_args = (
        torch.randn(1, T_ib, J_ib, STATE_DIM, device=device, dtype=torch.float16),
        torch.randn(1, T_ib, J_ib, COND_DIM, device=device, dtype=torch.float16),
        torch.tensor([0.5], device=device, dtype=torch.float32),
        torch.rand(1, J_ib, J_ib, device=device, dtype=torch.float16),
        torch.rand(1, J_ib, J_ib, device=device, dtype=torch.float16),
        torch.randint(0, cfg.num_relations, (1, J_ib, J_ib), device=device, dtype=torch.int64),
        torch.randint(0, 16, (1, J_ib), device=device, dtype=torch.int64),
        torch.ones(1, J_ib, device=device, dtype=torch.bool),
        torch.tensor([1], device=device, dtype=torch.int64),
        torch.tensor([2], device=device, dtype=torch.int64),
        torch.zeros(1, NUM_ANIM_TAGS, device=device, dtype=torch.float16),
        torch.zeros(1, J_ib, device=device, dtype=torch.int64),
        torch.randn(1, T_ib, 3, device=device, dtype=torch.float16),
        torch.ones(1, T_ib, 1, device=device, dtype=torch.float16),
    )

    T_dim = torch.export.Dim("T", min=2, max=256)
    J_dim = torch.export.Dim("J", min=2, max=256)
    ib_dynamic_shapes = (
        {1: T_dim, 2: J_dim},  # x_tau
        {1: T_dim, 2: J_dim},  # c
        {},                    # tau
        {1: J_dim, 2: J_dim},  # d_geo
        {1: J_dim, 2: J_dim},  # d_euc
        {1: J_dim, 2: J_dim},  # rel_type
        {1: J_dim},            # chain_ids
        {1: J_dim},            # joint_mask
        {},                    # rig_morphology_id
        {},                    # rig_build_id
        {},                    # anim_tags
        {1: J_dim},            # joint_role_ids
        {1: T_dim},            # target_root_vel
        {1: T_dim},            # mask_root_vel
    )

    with tempfile.TemporaryDirectory() as tmpdir_str:
        tmp_dir = Path(tmpdir_str)
        ap_tmp = tmp_dir / "autopose_raw.onnx"
        ib_tmp = tmp_dir / "inbetween_raw.onnx"

        ap_wrapper = AutoPoseOnnxWrapper(model_fp16, max_chains=autopose_max_chains).eval()
        ib_wrapper = InBetweenOnnxWrapper(model_fp16).eval()

        with torch.no_grad(), _fp32_norm_and_softmax_context():
            torch.onnx.export(
                ap_wrapper,
                ap_args,
                str(ap_tmp),
                input_names=ap_input_names,
                output_names=["v_pred"],
                opset_version=opset,
                dynamo=True,
                optimize=True,
            )
            torch.onnx.export(
                ib_wrapper,
                ib_args,
                str(ib_tmp),
                input_names=ib_input_names,
                output_names=["v_pred"],
                dynamic_shapes=ib_dynamic_shapes,
                opset_version=opset,
                dynamo=True,
                optimize=True,
            )

        ap_proto = onnx.load(str(ap_tmp), load_external_data=True)
        ib_proto = onnx.load(str(ib_tmp), load_external_data=True)

        ap_allowzero_fixed = sanitize_for_directml(ap_proto)
        ib_allowzero_fixed = sanitize_for_directml(ib_proto)

        ap_info = inspect_graph_precision(ap_proto)
        ib_info = inspect_graph_precision(ib_proto)
        ap_info["reshape_allowzero_cleared"] = ap_allowzero_fixed
        ib_info["reshape_allowzero_cleared"] = ib_allowzero_fixed

        # Enforce strict FP32 LayerNorm & Softmax invariant before saving
        for label, info in (("autopose", ap_info), ("inbetween", ib_info)):
            assert info["layernorm_input_dtypes"] == ["fp32"], (
                f"{label} LayerNorm not strictly FP32: {info['layernorm_input_dtypes']}"
            )
            assert info["softmax_input_dtypes"] == ["fp32"], (
                f"{label} Softmax not strictly FP32: {info['softmax_input_dtypes']}"
            )

        pack_stats = pack_shared_external_weights(
            [(ap_path, ap_proto), (ib_path, ib_proto)],
            data_filename=data_filename,
        )

    summary = {
        "preset": preset,
        "ckpt": str(ckpt_path) if ckpt_path is not None else None,
        "num_parameters": num_params,
        "opset": opset,
        "autopose_onnx": str(ap_path),
        "autopose_graph_kb": round(ap_path.stat().st_size / 1024.0, 1),
        "inbetween_onnx": str(ib_path),
        "inbetween_graph_kb": round(ib_path.stat().st_size / 1024.0, 1),
        "shared_weights": pack_stats,
        "autopose_precision": ap_info,
        "inbetween_precision": ib_info,
    }
    manifest_path = out_dir / "export_manifest.json"
    manifest_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Export RigFlowTransformer to mixed-precision FP16 ONNX with shared external weights."
    )
    p.add_argument("--ckpt", type=Path, default=None, help="Optional checkpoint .pt path.")
    p.add_argument("--preset", type=str, default="full_a100", choices=["full_a100", "pilot_l4"])
    p.add_argument("--out", type=Path, default=Path("outputs/onnx"), help="Output directory for ONNX models.")
    p.add_argument("--opset", type=int, default=18, choices=[18, 20])
    p.add_argument("--autopose-joints", type=int, default=64)
    p.add_argument("--autopose-max-chains", type=int, default=64)
    p.add_argument("--no-ema", action="store_true", help="Use raw model weights instead of EMA weights if present.")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    export_rigflow_onnx(
        out_dir=args.out,
        ckpt_path=args.ckpt,
        preset=args.preset,
        opset=args.opset,
        autopose_joints=args.autopose_joints,
        autopose_max_chains=args.autopose_max_chains,
        use_ema=(not args.no_ema),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
