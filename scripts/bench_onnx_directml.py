#!/usr/bin/env python3
"""Verify FP16 ONNX Runtime DirectML parity, CPU fallbacks, and pure-NumPy/ORT latency.

Runs on Windows RTX GPU via `DmlExecutionProvider` (asserts DirectML is active, never silent CPU):
  1. Numerical parity check between PyTorch (FP32 & mixed-FP16) and ONNX Runtime DirectML on
     identical random inputs for BOTH `autopose_t1_j64_fp16.onnx` and dynamic `inbetween_fp16.onnx`
     at multiple dynamic `(T, J)` shapes.
  2. Execution-provider node profiling reporting exact DML vs CPU node counts and any fallback ops.
  3. Pure ONNX Runtime + NumPy timing loop (ZERO PyTorch calls inside the loop!) measuring:
     - Single-step median `ms/step` (standard `sess.run` and on-device `IOBinding`, with/without
       DirectML graph capture)
     - Realistic 4-step cold & 2-step warm Euler solve loops (including NumPy state updates,
       host->DML input copies for dynamic `x_tau`/`tau`, and final NumPy readback).
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import onnxruntime as ort

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _make_random_inputs_np(
    T: int,
    J: int,
    include_temporal: bool,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    feeds: dict[str, np.ndarray] = {
        "x_tau": rng.standard_normal((1, T, J, 13)).astype(np.float16),
        "c": rng.standard_normal((1, T, J, 19)).astype(np.float16),
        "tau": np.array([0.45], dtype=np.float32),
        "d_geo": rng.random((1, J, J)).astype(np.float16),
        "d_euc": rng.random((1, J, J)).astype(np.float16),
        "rel_type": rng.integers(0, 7, size=(1, J, J), dtype=np.int64),
        "chain_ids": rng.integers(0, min(16, J), size=(1, J), dtype=np.int64),
        "joint_mask": np.ones((1, J), dtype=np.bool_),
        "rig_morphology_id": np.array([1], dtype=np.int64),
        "rig_build_id": np.array([2], dtype=np.int64),
        "anim_tags": rng.random((1, 16)).astype(np.float16),
        "joint_role_ids": rng.integers(0, 12, size=(1, J), dtype=np.int64),
    }
    if include_temporal:
        feeds["target_root_vel"] = rng.standard_normal((1, T, 3)).astype(np.float16)
        feeds["mask_root_vel"] = np.ones((1, T, 1), dtype=np.float16)
    return feeds


def _create_dml_session(
    onnx_path: Path,
    enable_graph_capture: bool = False,
    enable_profiling: bool = False,
    profile_prefix: str | None = None,
) -> ort.InferenceSession:
    avail = ort.get_available_providers()
    if "DmlExecutionProvider" not in avail:
        raise RuntimeError(f"DmlExecutionProvider is not available! Found: {avail}")

    so = ort.SessionOptions()
    so.enable_mem_pattern = False
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if enable_profiling:
        so.enable_profiling = True
        if profile_prefix is not None:
            so.profile_file_prefix = profile_prefix

    dml_opts: dict[str, Any] = {
        "device_id": 0,
        "enable_graph_capture": bool(enable_graph_capture),
    }
    sess = ort.InferenceSession(
        str(onnx_path),
        sess_options=so,
        providers=[("DmlExecutionProvider", dml_opts), "CPUExecutionProvider"],
    )
    active = sess.get_providers()
    if "DmlExecutionProvider" not in active:
        raise RuntimeError(f"Session failed to activate DmlExecutionProvider! Active: {active}")
    return sess


def profile_ep_fallbacks(onnx_path: Path, feeds: dict[str, np.ndarray]) -> dict[str, Any]:
    """Run one profiled inference on DirectML and report exact provider node counts & CPU fallbacks."""
    with tempfile.TemporaryDirectory() as tmpdir:
        prefix = str(Path(tmpdir) / "ort_prof")
        sess = _create_dml_session(onnx_path, enable_graph_capture=False, enable_profiling=True, profile_prefix=prefix)
        _ = sess.run(None, feeds)
        prof_file = sess.end_profiling()
        events = json.loads(Path(prof_file).read_text(encoding="utf-8"))

    provider_counts: dict[str, int] = {}
    cpu_fallback_ops: dict[str, int] = {}
    for ev in events:
        if ev.get("cat") != "Node":
            continue
        args = ev.get("args", {})
        ep = str(args.get("provider", "unknown"))
        op = str(args.get("op_name", "unknown"))
        provider_counts[ep] = provider_counts.get(ep, 0) + 1
        if ep == "CPUExecutionProvider":
            cpu_fallback_ops[op] = cpu_fallback_ops.get(op, 0) + 1

    return {
        "providers_active": sess.get_providers(),
        "node_provider_counts": provider_counts,
        "cpu_fallback_count": sum(cpu_fallback_ops.values()),
        "cpu_fallback_ops": cpu_fallback_ops,
    }


def verify_pytorch_parity(
    ap_path: Path,
    ib_path: Path,
    ckpt_path: Path | None,
    preset: str = "full_a100",
    autopose_joints: int = 64,
    autopose_max_chains: int = 64,
    use_ema: bool = True,
) -> dict[str, Any]:
    """Compare PyTorch FP32 & mixed-FP16 outputs against ONNX Runtime DirectML on identical inputs."""
    import torch
    from scripts.export_onnx import (
        AutoPoseOnnxWrapper,
        InBetweenOnnxWrapper,
        _fp32_norm_and_softmax_context,
        build_mixed_fp16_model,
    )
    from src.model import ModelConfig, RigFlowTransformer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if ckpt_path is not None:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        cfg = ModelConfig(**ckpt["cfg"]) if "cfg" in ckpt else ModelConfig.from_preset(preset)
        sd = ckpt["ema"]["state_dict"] if (use_ema and "ema" in ckpt and "state_dict" in ckpt["ema"]) else ckpt["model"]
    else:
        cfg = ModelConfig.from_preset(preset)
        tmp = RigFlowTransformer(cfg).to(device).eval()
        with torch.no_grad():
            for blk in tmp.blocks:
                if blk.chain_sidepath is not None:
                    blk.chain_sidepath.gate.fill_(1e-3)
        sd = tmp.state_dict()

    model_fp32 = RigFlowTransformer(cfg).to(device).eval()
    model_fp32.load_state_dict(sd)
    model_fp16 = build_mixed_fp16_model(cfg, sd, device=device)

    results: dict[str, Any] = {}

    # 1. Auto-Poser static T=1, J=64 parity
    ap_feeds = _make_random_inputs_np(T=1, J=autopose_joints, include_temporal=False, seed=101)
    ap_sess = _create_dml_session(ap_path, enable_graph_capture=False)
    out_ap_ort = ap_sess.run(None, ap_feeds)[0].astype(np.float32)

    ap_order = [i.name for i in ap_sess.get_inputs()]
    t_ap_16 = tuple(torch.from_numpy(ap_feeds[k]).to(device) for k in ap_order)
    t_ap_32 = tuple(t.float() if t.dtype == torch.float16 else t for t in t_ap_16)
    with torch.no_grad():
        out_ap_pt32 = AutoPoseOnnxWrapper(model_fp32, max_chains=autopose_max_chains)(*t_ap_32).cpu().numpy()
        with _fp32_norm_and_softmax_context():
            out_ap_pt16 = AutoPoseOnnxWrapper(model_fp16, max_chains=autopose_max_chains)(*t_ap_16).float().cpu().numpy()

    d_ap_16 = np.abs(out_ap_ort - out_ap_pt16)
    d_ap_32 = np.abs(out_ap_ort - out_ap_pt32)
    results["autopose_t1_j64"] = {
        "vs_pt_fp16_max_abs": round(float(d_ap_16.max()), 6),
        "vs_pt_fp16_mean_abs": round(float(d_ap_16.mean()), 6),
        "vs_pt_fp32_max_abs": round(float(d_ap_32.max()), 6),
        "vs_pt_fp32_mean_abs": round(float(d_ap_32.mean()), 6),
        "all_finite": bool(np.isfinite(out_ap_ort).all()),
    }

    # 2. In-Betweener dynamic (T, J) parity on two unseen shapes: (16, 32) and (32, 65)
    ib_sess = _create_dml_session(ib_path, enable_graph_capture=False)
    ib_order = [i.name for i in ib_sess.get_inputs()]
    for T_dyn, J_dyn, sd_i in ((16, 32, 202), (32, 65, 303)):
        ib_feeds = _make_random_inputs_np(T=T_dyn, J=J_dyn, include_temporal=True, seed=sd_i)
        out_ib_ort = ib_sess.run(None, ib_feeds)[0].astype(np.float32)

        t_ib_16 = tuple(torch.from_numpy(ib_feeds[k]).to(device) for k in ib_order)
        t_ib_32 = tuple(t.float() if t.dtype == torch.float16 else t for t in t_ib_16)
        with torch.no_grad():
            out_ib_pt32 = InBetweenOnnxWrapper(model_fp32)(*t_ib_32).cpu().numpy()
            with _fp32_norm_and_softmax_context():
                out_ib_pt16 = InBetweenOnnxWrapper(model_fp16)(*t_ib_16).float().cpu().numpy()

        d_16 = np.abs(out_ib_ort - out_ib_pt16)
        d_32 = np.abs(out_ib_ort - out_ib_pt32)
        results[f"inbetween_t{T_dyn}_j{J_dyn}"] = {
            "vs_pt_fp16_max_abs": round(float(d_16.max()), 6),
            "vs_pt_fp16_mean_abs": round(float(d_16.mean()), 6),
            "vs_pt_fp32_max_abs": round(float(d_32.max()), 6),
            "vs_pt_fp32_mean_abs": round(float(d_32.mean()), 6),
            "all_finite": bool(np.isfinite(out_ib_ort).all()),
        }

    # Free GPU memory cleanly before pure-ORT benchmarking
    del model_fp32, model_fp16
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return results


def benchmark_autoposer_pure_ort_numpy(
    ap_path: Path,
    autopose_joints: int = 64,
    warmup_iters: int = 20,
    bench_iters: int = 100,
) -> dict[str, Any]:
    """Benchmark autopose_t1_j64_fp16.onnx using pure ONNX Runtime + NumPy (zero PyTorch calls)."""
    feeds = _make_random_inputs_np(T=1, J=autopose_joints, include_temporal=False, seed=777)
    out_shape = [1, 1, autopose_joints, 13]
    bench: dict[str, Any] = {}

    for graph_cap in (False, True):
        key = "dml_graph_capture" if graph_cap else "dml_standard"
        sess = _create_dml_session(ap_path, enable_graph_capture=graph_cap, enable_profiling=False)
        out_name = sess.get_outputs()[0].name

        # A. Standard sess.run (NumPy host feeds every step)
        for _ in range(warmup_iters):
            _ = sess.run(None, feeds)
        t_run: list[float] = []
        for _ in range(bench_iters):
            t0 = time.perf_counter()
            _ = sess.run(None, feeds)
            t_run.append((time.perf_counter() - t0) * 1000.0)
        t_run.sort()
        run_med = t_run[len(t_run) // 2]

        # B. On-device IOBinding (static rig tensors pre-bound on DML GPU)
        iob = sess.io_binding()
        dev_inputs = {name: ort.OrtValue.ortvalue_from_numpy(arr, "dml", 0) for name, arr in feeds.items()}
        for name, ov in dev_inputs.items():
            iob.bind_ortvalue_input(name, ov)
        dev_out = ort.OrtValue.ortvalue_from_shape_and_type(out_shape, np.float16, "dml", 0)
        iob.bind_ortvalue_output(out_name, dev_out)

        for _ in range(warmup_iters):
            sess.run_with_iobinding(iob)
        t_iob: list[float] = []
        for _ in range(bench_iters):
            t0 = time.perf_counter()
            sess.run_with_iobinding(iob)
            t_iob.append((time.perf_counter() - t0) * 1000.0)
        t_iob.sort()
        iob_med = t_iob[len(t_iob) // 2]

        # C. Realistic live Auto-Poser Euler solve loop (pure NumPy + ORT IOBinding):
        #    Updates dynamic c (new pin drag), runs K Euler steps (updating x_tau & tau on DML
        #    via update_inplace and performing x = x + dt * v in NumPy), and returns final pose.
        x_buf = feeds["x_tau"].copy()
        c_buf = feeds["c"].copy()
        tau_buf = np.array([0.0], dtype=np.float32)

        def _run_euler_solve(num_steps: int, tau_start: float) -> np.ndarray:
            dt = (1.0 - tau_start) / float(num_steps)
            x_cur = x_buf.copy()
            dev_inputs["c"].update_inplace(c_buf)
            for s in range(num_steps):
                tau_buf[0] = tau_start + s * dt
                dev_inputs["x_tau"].update_inplace(x_cur)
                dev_inputs["tau"].update_inplace(tau_buf)
                sess.run_with_iobinding(iob)
                v = dev_out.numpy()
                x_cur = (x_cur.astype(np.float32) + dt * v.astype(np.float32)).astype(np.float16)
            return x_cur

        for _ in range(10):
            _run_euler_solve(4, 0.0)

        t_cold4: list[float] = []
        t_warm2: list[float] = []
        for _ in range(50):
            t0 = time.perf_counter()
            _ = _run_euler_solve(4, 0.0)
            t_cold4.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            _ = _run_euler_solve(2, 0.65)
            t_warm2.append((time.perf_counter() - t0) * 1000.0)
        t_cold4.sort()
        t_warm2.sort()

        bench[key] = {
            "sess_run_median_ms_per_step": round(run_med, 3),
            "iobinding_kernel_median_ms_per_step": round(iob_med, 3),
            "iobinding_4step_kernel_ms": round(iob_med * 4.0, 2),
            "iobinding_2step_kernel_ms": round(iob_med * 2.0, 2),
            "e2e_euler_4step_cold_ms": round(t_cold4[len(t_cold4) // 2], 2),
            "e2e_euler_2step_warm_ms": round(t_warm2[len(t_warm2) // 2], 2),
        }

    return bench


def run_benchmark(
    onnx_dir: Path,
    ckpt_path: Path | None = None,
    preset: str = "full_a100",
    autopose_joints: int = 64,
    autopose_max_chains: int = 64,
    use_ema: bool = True,
) -> dict[str, Any]:
    ap_path = onnx_dir / f"autopose_t1_j{autopose_joints}_fp16.onnx"
    ib_path = onnx_dir / "inbetween_fp16.onnx"

    # 1. Parity vs PyTorch (runs before timing, then frees PyTorch GPU memory)
    parity = verify_pytorch_parity(
        ap_path=ap_path,
        ib_path=ib_path,
        ckpt_path=ckpt_path,
        preset=preset,
        autopose_joints=autopose_joints,
        autopose_max_chains=autopose_max_chains,
        use_ema=use_ema,
    )

    # 2. Execution provider profiling (CPU fallback check)
    ap_prof = profile_ep_fallbacks(ap_path, _make_random_inputs_np(T=1, J=autopose_joints, include_temporal=False))
    ib_prof = profile_ep_fallbacks(ib_path, _make_random_inputs_np(T=32, J=65, include_temporal=True))

    # 3. Pure ONNX Runtime + NumPy latency benchmark on RTX GPU (DmlExecutionProvider)
    latency = benchmark_autoposer_pure_ort_numpy(ap_path, autopose_joints=autopose_joints)

    report = {
        "ort_version": ort.__version__,
        "available_providers": ort.get_available_providers(),
        "parity": parity,
        "ep_profiling": {
            "autopose_t1_j64": ap_prof,
            "inbetween_t32_j65": ib_prof,
        },
        "autopose_t1_j64_latency": latency,
    }
    print(json.dumps(report, indent=2))
    return report


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Benchmark FP16 ONNX models on DirectML (pure ORT + NumPy).")
    p.add_argument("--onnx-dir", type=Path, default=Path("outputs/onnx"))
    p.add_argument("--ckpt", type=Path, default=None, help="Checkpoint .pt used to export ONNX (for parity check).")
    p.add_argument("--preset", type=str, default="full_a100", choices=["full_a100", "pilot_l4"])
    p.add_argument("--autopose-joints", type=int, default=64)
    p.add_argument("--autopose-max-chains", type=int, default=64)
    p.add_argument("--no-ema", action="store_true")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    run_benchmark(
        onnx_dir=args.onnx_dir,
        ckpt_path=args.ckpt,
        preset=args.preset,
        autopose_joints=args.autopose_joints,
        autopose_max_chains=args.autopose_max_chains,
        use_ema=(not args.no_ema),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
