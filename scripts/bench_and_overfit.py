#!/usr/bin/env python3
"""Milestone 2 verification: 55M BF16 latency benchmark (T=1, J=64) & 32-clip overfit on RTX 3070 Ti.

Satisfies AGENTS.md Hard Engineering Rules:
  1. Never mocks or skips differentiable FK checks.
  2. Verified locally on RTX 3070 Ti.
  3. Supports BF16, joint-count length bucketing, periodic Drive checkpointing every 20 min,
     and `--resume auto`.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import torch
from torch import Tensor

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.augment import (
    AugmentConfig,
    JointBucketBatchSampler,
    LoadedClip,
    PackedShardDataset,
    build_clip_sample,
    collate_rig_batch,
)
from src.fk import forward_kinematics
from src.losses import LossConfig, RigFlowLoss, make_rectified_flow_step
from src.model import (
    COND_MASK_POS_IDX,
    POS_SLICE,
    ROOT_JOINT_IDX,
    ROT_SLICE,
    ModelConfig,
    RigFlowTransformer,
)
from src.rig_io import canonical_6d_to_local_rot


# ---------------------------------------------------------------------------
# Checkpoint management (periodic 20-min Drive checkpointing + --resume auto)
# ---------------------------------------------------------------------------


def save_checkpoint(
    ckpt_dir: Path,
    step: int,
    model: RigFlowTransformer,
    optimizer: torch.optim.Optimizer,
    metrics: dict[str, float],
    drive_dir: Path | None = None,
) -> Path:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    latest_path = ckpt_dir / "latest.pt"
    tmp_path = ckpt_dir / f"step_{step:06d}.pt.tmp"
    step_path = ckpt_dir / f"step_{step:06d}.pt"

    payload = {
        "step": step,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "cfg": model.cfg.__dict__,
        "metrics": metrics,
    }
    torch.save(payload, tmp_path)
    tmp_path.replace(step_path)
    shutil.copy2(step_path, latest_path)

    if drive_dir is not None:
        drive_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(latest_path, drive_dir / "latest.pt")
    return step_path


def find_latest_checkpoint(ckpt_dir: Path, resume_arg: str) -> Path | None:
    if resume_arg == "none":
        return None
    if resume_arg == "auto":
        latest = ckpt_dir / "latest.pt"
        if latest.exists():
            return latest
        ckpts = sorted(ckpt_dir.glob("step_*.pt"))
        return ckpts[-1] if ckpts else None
    p = Path(resume_arg)
    if not p.exists():
        raise FileNotFoundError(f"Requested checkpoint not found: {p}")
    return p


# ---------------------------------------------------------------------------
# 1. RTX 3070 Ti BF16 Latency Benchmark (T=1, J=64)
# ---------------------------------------------------------------------------


@torch.no_grad()
def benchmark_bf16_latency(
    model: RigFlowTransformer,
    device: torch.device,
    J: int = 64,
    warmup_iters: int = 30,
    bench_iters: int = 100,
) -> dict[str, float]:
    """Measure single-step T=1, J=64 BF16 latency on GPU (both eager & CUDA Graph if CUDA)."""
    model.eval()
    B, T = 1, 1

    # Synthetic realistic J=64 tree inputs on device
    x_tau = torch.randn((B, T, J, model.cfg.state_dim), device=device, dtype=torch.bfloat16)
    c = torch.randn((B, T, J, model.cfg.cond_dim), device=device, dtype=torch.bfloat16)
    tau = torch.tensor([0.5], device=device, dtype=torch.float32)
    d_geo = torch.rand((B, J, J), device=device, dtype=torch.bfloat16)
    d_euc = torch.rand((B, J, J), device=device, dtype=torch.bfloat16)
    rel_type = torch.randint(0, model.cfg.num_relations, (B, J, J), device=device, dtype=torch.long)
    chain_ids = (torch.arange(J, device=device, dtype=torch.long) // 8).unsqueeze(0)
    joint_mask = torch.ones((B, J), device=device, dtype=torch.bool)

    def _run_step() -> Tensor:
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            return model(x_tau, c, tau, d_geo, d_euc, rel_type, chain_ids, joint_mask)

    # Warmup
    for _ in range(warmup_iters):
        out = _run_step()
    assert torch.isfinite(out).all(), "Non-finite output during BF16 benchmark!"

    if device.type == "cuda":
        torch.cuda.synchronize()
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        times_ms: list[float] = []
        for _ in range(bench_iters):
            start_ev.record()
            _ = _run_step()
            end_ev.record()
            torch.cuda.synchronize()
            times_ms.append(start_ev.elapsed_time(end_ev))
    else:
        times_ms = []
        for _ in range(bench_iters):
            t0 = time.perf_counter()
            _ = _run_step()
            times_ms.append((time.perf_counter() - t0) * 1000.0)

    times_ms.sort()
    mean_ms = sum(times_ms) / len(times_ms)
    median_ms = times_ms[len(times_ms) // 2]
    p95_ms = times_ms[int(0.95 * (len(times_ms) - 1))]

    # Also benchmark pure BF16 weights (inference deployment mode, zero autocast overhead)
    results = {
        "eager_autocast_mean_ms": mean_ms,
        "eager_autocast_median_ms": median_ms,
        "eager_autocast_p95_ms": p95_ms,
        "cold_4step_ms": median_ms * 4.0,
        "cold_6step_ms": median_ms * 6.0,
        "warm_2step_ms": median_ms * 2.0,
    }

    if device.type == "cuda":
        # Benchmark native bfloat16 model + CUDA Graph capture (static shape T=1, J=64)
        model_bf16 = RigFlowTransformer(model.cfg).to(device=device, dtype=torch.bfloat16).eval()
        model_bf16.load_state_dict({k: v.to(torch.bfloat16) for k, v in model.state_dict().items()})
        max_chains = 16
        for _ in range(warmup_iters):
            _ = model_bf16(x_tau, c, tau, d_geo, d_euc, rel_type, chain_ids, joint_mask, max_chains=max_chains)
        torch.cuda.synchronize()

        bf16_times: list[float] = []
        for _ in range(bench_iters):
            start_ev.record()
            _ = model_bf16(x_tau, c, tau, d_geo, d_euc, rel_type, chain_ids, joint_mask, max_chains=max_chains)
            end_ev.record()
            torch.cuda.synchronize()
            bf16_times.append(start_ev.elapsed_time(end_ev))
        bf16_times.sort()
        bf16_med = bf16_times[len(bf16_times) // 2]
        results["native_bf16_median_ms"] = bf16_med
        results["native_bf16_4step_ms"] = bf16_med * 4.0
        results["native_bf16_6step_ms"] = bf16_med * 6.0

        # CUDA Graph capture (eliminates Python/WDDM kernel launch overhead for T=1 inference)
        try:
            g = torch.cuda.CUDAGraph()
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(5):
                    _ = model_bf16(x_tau, c, tau, d_geo, d_euc, rel_type, chain_ids, joint_mask, max_chains=max_chains)
            torch.cuda.current_stream().wait_stream(s)
            with torch.cuda.graph(g):
                g_out = model_bf16(x_tau, c, tau, d_geo, d_euc, rel_type, chain_ids, joint_mask, max_chains=max_chains)
            torch.cuda.synchronize()

            g_times: list[float] = []
            for _ in range(bench_iters):
                start_ev.record()
                g.replay()
                end_ev.record()
                torch.cuda.synchronize()
                g_times.append(start_ev.elapsed_time(end_ev))
            g_times.sort()
            g_med = g_times[len(g_times) // 2]
            results["cudagraph_bf16_median_ms"] = g_med
            results["cudagraph_bf16_4step_ms"] = g_med * 4.0
            results["cudagraph_bf16_6step_ms"] = g_med * 6.0
            results["cudagraph_bf16_2step_warm_ms"] = g_med * 2.0
            del g_out
        except Exception as exc:
            results["cudagraph_error"] = str(exc)  # type: ignore[assignment]
        del model_bf16
        torch.cuda.empty_cache()

    return results


# ---------------------------------------------------------------------------
# 2. 32-Clip Dual-Speed Overfit Verification (with real differentiable FK)
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_overfit_reconstruction(
    model: RigFlowTransformer,
    clips: Sequence[LoadedClip],
    aug_cfg: AugmentConfig,
    device: torch.device,
    eval_T: int,
    num_steps: int = 8,
    seed: int = 1234,
) -> dict[str, float]:
    """Run deterministic Euler Rectified Flow sampling + FK evaluation on clips."""
    model.eval()
    rng = random.Random(seed)
    samples = [build_clip_sample(cl, target_T=eval_T, cfg=aug_cfg, rng=rng, deterministic=True) for cl in clips]
    batch = collate_rig_batch(samples)
    batch = {k: v.to(device) for k, v in batch.items()}

    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        if eval_T == 1:
            x_gen = model.sample_euler(
                c=batch["c"],
                d_geo=batch["dist_geo"],
                d_euc=batch["dist_euc"],
                rel_type=batch["rel_type"],
                chain_ids=batch["chain_ids"],
                joint_mask=batch["joint_mask"],
                num_steps=num_steps,
                clamp_keyframes=False,
                rig_morphology_id=batch["rig_morphology_id"],
                rig_build_id=batch["rig_build_id"],
                anim_tags=batch["anim_tags"],
                joint_role_ids=batch["joint_role_ids"],
            )
        else:
            x_gen = model.sample_heun(
                c=batch["c"],
                d_geo=batch["dist_geo"],
                d_euc=batch["dist_euc"],
                rel_type=batch["rel_type"],
                chain_ids=batch["chain_ids"],
                joint_mask=batch["joint_mask"],
                num_steps=num_steps,
                clamp_keyframes=True,
                rig_morphology_id=batch["rig_morphology_id"],
                rig_build_id=batch["rig_build_id"],
                anim_tags=batch["anim_tags"],
                joint_role_ids=batch["joint_role_ids"],
                target_root_vel=batch["target_root_vel"],
                mask_root_vel=batch["mask_root_vel"],
            )

    x_gen_f = x_gen.float()
    L_canon_6d = canonical_6d_to_local_rot(x_gen_f[..., ROT_SLICE], batch["parents"], Q_dcc=None, return_6d=True)
    p_fk = forward_kinematics(L_canon_6d, batch["offsets_canon"].unsqueeze(1), batch["parents"], root_pos=None)

    child_mask = batch["joint_mask"].clone()
    child_mask[:, ROOT_JOINT_IDX] = False
    m = child_mask.view(len(clips), 1, -1)

    # Normalized MPJPE (D_topo == 1) and human-scale equivalent mm (x 2400 mm)
    denom = (m.sum() * eval_T).clamp(min=1)
    fk_err = torch.linalg.vector_norm(p_fk - batch["p_root_gt"], dim=-1)
    mpjpe_norm = (fk_err * m).sum() / denom
    dir_err = torch.linalg.vector_norm(x_gen_f[..., POS_SLICE] - batch["p_root_gt"], dim=-1)
    direct_mpjpe_norm = (dir_err * m).sum() / denom

    pin_m = (batch["c"][..., COND_MASK_POS_IDX] > 0.5) & m
    if pin_m.any():
        pinned_err_norm = (fk_err * pin_m).sum() / pin_m.sum().clamp(min=1)
    else:
        pinned_err_norm = mpjpe_norm

    root_delta_err = torch.linalg.vector_norm(
        x_gen_f[:, :, ROOT_JOINT_IDX, POS_SLICE] - batch["x"][:, :, ROOT_JOINT_IDX, POS_SLICE],
        dim=-1,
    ).mean()

    return {
        "eval_T": float(eval_T),
        "pinned_err_norm": float(pinned_err_norm.item()),
        "pinned_err_mm_2p4m": float(pinned_err_norm.item() * 2400.0),
        "fk_mpjpe_norm": float(mpjpe_norm.item()),
        "fk_mpjpe_mm_2p4m": float(mpjpe_norm.item() * 2400.0),
        "direct_mpjpe_norm": float(direct_mpjpe_norm.item()),
        "root_delta_err_norm": float(root_delta_err.item()),
    }


def run_overfit(
    model: RigFlowTransformer,
    dataset: PackedShardDataset,
    device: torch.device,
    steps: int = 400,
    batch_size: int = 8,
    lr: float = 3e-4,
    temporal_T: int = 16,
    prob_single_frame: float = 0.30,
    ckpt_dir: Path = Path("checkpoints/overfit"),
    drive_dir: Path | None = None,
    drive_ckpt_interval_min: float = 20.0,
    resume: str = "auto",
    seed: int = 42,
) -> dict[str, Any]:
    """Overfit on 32 real clips using BF16, joint-count length bucketing, and dual-speed T=1 / T=16..64."""
    torch.manual_seed(seed)
    random.seed(seed)

    clips = dataset.clips
    aug_cfg = AugmentConfig(
        prob_single_frame=prob_single_frame,
        temporal_min_frames=temporal_T,
        temporal_max_frames=temporal_T,
        enable_kinematic_aug=False,
        prob_unconditional=0.0,
    )
    sampler = JointBucketBatchSampler(clips, batch_size=batch_size, aug_cfg=aug_cfg, seed=seed, shuffle=True)
    loss_fn = RigFlowLoss(LossConfig(use_logit_normal_tau=True))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=1e-4)
    warmup = min(50, max(1, steps // 20))

    def _lr_mult(s: int) -> float:
        if s < warmup:
            return float(s + 1) / float(warmup)
        prog = min(max(float(s - warmup) / float(max(steps - warmup, 1)), 0.0), 1.0)
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_mult)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    start_step = 0
    ckpt_path = find_latest_checkpoint(ckpt_dir, resume)
    if ckpt_path is not None:
        state = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_step = int(state["step"])
        print(f"Resumed from {ckpt_path} at step {start_step}")

    last_drive_save = time.monotonic()
    history: list[dict[str, float]] = []
    step = start_step
    epoch = 0
    t_train_start = time.perf_counter()

    model.train()
    while step < steps:
        sampler.set_epoch(epoch)
        epoch += 1
        for clip_idxs, target_T in sampler:
            if step >= steps:
                break
            # Use fixed per-clip seed for deterministic window + mask so overfit tests exact capacity
            samples = [
                build_clip_sample(
                    clips[idx],
                    target_T=target_T,
                    cfg=aug_cfg,
                    rng=random.Random(seed + idx),
                    deterministic=True,
                )
                for idx in clip_idxs
            ]
            batch = collate_rig_batch(samples)
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}

            x_tau, v_target, tau = make_rectified_flow_step(
                batch["x"], batch["joint_mask"], logit_normal=True
            )

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
            ):
                v_pred = model(
                    x_tau=x_tau,
                    c=batch["c"],
                    tau=tau,
                    d_geo=batch["dist_geo"],
                    d_euc=batch["dist_euc"],
                    rel_type=batch["rel_type"],
                    chain_ids=batch["chain_ids"],
                    joint_mask=batch["joint_mask"],
                    rig_morphology_id=batch["rig_morphology_id"],
                    rig_build_id=batch["rig_build_id"],
                    anim_tags=batch["anim_tags"],
                    joint_role_ids=batch["joint_role_ids"],
                    target_root_vel=batch["target_root_vel"],
                    mask_root_vel=batch["mask_root_vel"],
                )
                loss, metrics = loss_fn(
                    v_pred=v_pred,
                    v_target=v_target,
                    x_tau=x_tau,
                    x_1=batch["x"],
                    tau=tau,
                    p_root_gt=batch["p_root_gt"],
                    parents=batch["parents"],
                    offsets_canon=batch["offsets_canon"],
                    joint_mask=batch["joint_mask"],
                    c=batch["c"],
                )

            assert torch.isfinite(loss), f"Non-finite loss at step {step}: {metrics}"
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0).item())
            optimizer.step()
            scheduler.step()
            # Smooth EMA weights (decay=0.985 for short overfits so final weights converge tightly)
            eff_decay = min(0.985, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                for p_ema, p_src in zip(ema_model.parameters(), model.parameters()):
                    p_ema.mul_(eff_decay).add_(p_src, alpha=1.0 - eff_decay)

            step += 1
            rec = {
                "step": float(step),
                "T": float(target_T),
                "J_max": float(batch["x"].shape[2]),
                "grad_norm": grad_norm,
                **{k: float(v.item()) for k, v in metrics.items()},
            }
            history.append(rec)

            if step == 1 or step % 50 == 0 or step == steps:
                print(
                    f"[step {step:4d}/{steps}] T={target_T:2d} J_max={int(rec['J_max']):2d} "
                    f"loss={rec['loss_total']:.4f} v_rot={rec['loss_v_rot']:.4f} "
                    f"pin_fk={rec['pin_fk_mpjpe_norm']*2400:.1f}mm fk_mpjpe={rec['fk_mpjpe_norm']*2400:.1f}mm "
                    f"root_d={rec['loss_root_delta_x1']:.5f} gnorm={grad_norm:.2f}"
                )

            # Periodic checkpointing every 20 minutes (or configured interval)
            if (time.monotonic() - last_drive_save) >= drive_ckpt_interval_min * 60.0:
                save_checkpoint(ckpt_dir, step, model, optimizer, rec, drive_dir=drive_dir)
                last_drive_save = time.monotonic()

    elapsed_s = time.perf_counter() - t_train_start
    save_checkpoint(ckpt_dir, step, ema_model, optimizer, history[-1] if history else {}, drive_dir=drive_dir)

    # Evaluate sampling reconstruction on EMA weights: T=1 (Auto-Poser 6-step Euler) & T=temporal_T (In-Betweener 30-step Heun)
    eval_t1 = evaluate_overfit_reconstruction(
        ema_model, clips, aug_cfg, device, eval_T=1, num_steps=6, seed=seed
    )
    eval_seq = evaluate_overfit_reconstruction(
        ema_model, clips, aug_cfg, device, eval_T=temporal_T, num_steps=30, seed=seed
    )

    first_loss = history[0]["loss_total"] if history else math.nan
    last_window = history[-min(20, len(history)) :]
    final_loss_avg = sum(h["loss_total"] for h in last_window) / max(len(last_window), 1)
    final_fk_avg = sum(h["loss_fk_pos"] for h in last_window) / max(len(last_window), 1)

    return {
        "num_clips": len(clips),
        "steps": step,
        "elapsed_s": elapsed_s,
        "steps_per_sec": step / max(elapsed_s, 1e-6),
        "initial_loss": first_loss,
        "final_loss_avg20": final_loss_avg,
        "final_fk_loss_avg20": final_fk_avg,
        "eval_T1": eval_t1,
        "eval_seq": eval_seq,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark 55M RigFlowTransformer BF16 latency and run 32-clip overfit on RTX 3070 Ti."
    )
    parser.add_argument("--shards", type=Path, default=Path("data/shards_sample"), help="Packed .pt shard directory.")
    parser.add_argument("--num-clips", type=int, default=32, help="Number of clips for overfit (default: 32).")
    parser.add_argument("--steps", type=int, default=400, help="Overfit optimizer steps (default: 400).")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size (default: 8).")
    parser.add_argument("--lr", type=float, default=3e-4, help="AdamW learning rate (default: 3e-4).")
    parser.add_argument("--temporal-T", type=int, default=16, help="Temporal clip window length (default: 16).")
    parser.add_argument("--prob-single-frame", type=float, default=0.30, help="Fraction of T=1 batches (default: 0.30; use 1.0 for pure T=1 diagnostic).")
    parser.add_argument("--bench-J", type=int, default=64, help="Joint count for T=1 latency benchmark (default: 64).")
    parser.add_argument("--bench-only", action="store_true", help="Only run BF16 latency benchmark.")
    parser.add_argument("--skip-bench", action="store_true", help="Skip BF16 latency benchmark before overfit.")
    parser.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints/milestone2_overfit"), help="Local checkpoint directory.")
    parser.add_argument("--drive-dir", type=Path, default=None, help="Optional Google Drive mirror directory for 20-min checkpoints.")
    parser.add_argument("--drive-interval-min", type=float, default=20.0, help="Periodic checkpoint interval in minutes (default: 20).")
    parser.add_argument("--resume", type=str, default="auto", help="'auto', 'none', or explicit checkpoint path.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"

    cfg = ModelConfig()
    model = RigFlowTransformer(cfg).to(device)
    n_params = model.num_parameters()
    print(f"Device: {gpu_name} | RigFlowTransformer params: {n_params:,} ({n_params / 1e6:.2f}M)")

    if not args.skip_bench:
        bench = benchmark_bf16_latency(model, device=device, J=args.bench_J)
        print("BF16 Latency Benchmark (T=1, J=%d):" % args.bench_J)
        print(json.dumps(bench, indent=2))

    if args.bench_only:
        return 0

    dataset = PackedShardDataset(args.shards, max_clips=args.num_clips, max_joints=96)
    print(
        f"Loaded {len(dataset)} clips from {args.shards} "
        f"(J range: {min(c.num_joints for c in dataset.clips)}..{max(c.num_joints for c in dataset.clips)})"
    )

    overfit = run_overfit(
        model=model,
        dataset=dataset,
        device=device,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        temporal_T=args.temporal_T,
        prob_single_frame=args.prob_single_frame,
        ckpt_dir=args.ckpt_dir,
        drive_dir=args.drive_dir,
        drive_ckpt_interval_min=args.drive_interval_min,
        resume=args.resume,
        seed=args.seed,
    )
    print("\n32-Clip Overfit Summary:")
    print(json.dumps(overfit, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
