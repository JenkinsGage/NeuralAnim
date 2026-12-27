#!/usr/bin/env python3
"""Resumable streaming builder for Linzhan/UniML3D -> Drive-ready schema-v2 .pt shards + uniml3d_v2.tar.

Supports two modes:
  1. `--stream-buckets` (recommended on Google Colab CPU runtimes):
       - Downloads `skeletons.csv`, `clips.csv`, and `export/mixamo/motions/*` first, packs into
         schema-v2 `.pt` shards, copies shards + updated `manifest.json` to `--drive-out`, then
         deletes raw downloads and clears the Hugging Face cache.
       - Iterates through the 64 `export/objaverse/motions/{00..3f}` hash buckets in groups of
         `--bucket-batch-size` (default 4), packs each group, syncs completed shards + manifest
         + resumable state to `--drive-out`, and wipes raw files + HF cache after every group so
         peak disk usage stays < 10 GB and interrupted runs resume cleanly.
       - Bundles all completed shards + `manifest.json` into `uniml3d_v2.tar` in `--drive-out`.
  2. Standard mode (for small local samples via `--max-clips`):
       - Downloads & packs up to `--max-clips` across available `export/*` sources.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import shutil
import sys
import tarfile
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Sequence

import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.pack_uniml3d import (
    DEFAULT_FPS,
    SCHEMA_VERSION,
    UniML3DMetadataIndex,
    load_uniml3d_npz,
    pack_raw_clip,
)
from src.tags import MORPHOLOGY_NAMES

HF_REPO_ID = "Linzhan/UniML3D"
HF_API_BASE = f"https://huggingface.co/api/datasets/{HF_REPO_ID}/tree/main"
HF_DL_BASE = f"https://huggingface.co/datasets/{HF_REPO_ID}/resolve/main"
DEFAULT_SOURCES = ("mixamo", "objaverse")
ALL_OBJAVERSE_BUCKETS = tuple(f"{i:02x}" for i in range(64))


# ---------------------------------------------------------------------------
# Hugging Face listing, downloading (hf_transfer if available, urllib fallback), & cache cleanup
# ---------------------------------------------------------------------------


def _hf_list_tree(rel_path: str, timeout: int = 30) -> list[dict[str, Any]]:
    url = f"{HF_API_BASE}/{urllib.parse.quote(rel_path)}" if rel_path else HF_API_BASE
    req = urllib.request.Request(url, headers={"User-Agent": "NeuralAnim/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _download_file(rel_path: str, cache_dir: Path, timeout: int = 60) -> Path:
    dst = cache_dir / rel_path
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        return dst
    tmp = dst.with_suffix(dst.suffix + ".part")
    url = f"{HF_DL_BASE}/{urllib.parse.quote(rel_path)}"
    req = urllib.request.Request(url, headers={"User-Agent": "NeuralAnim/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        tmp.write_bytes(r.read())
    tmp.replace(dst)
    return dst


def _download_patterns(
    patterns: list[str],
    work_dir: Path,
    hf_cache_dir: Path,
    workers: int = 8,
    max_files_per_pattern: int | None = None,
) -> list[Path]:
    """Download matching remote `.npz` files using `huggingface_hub` (hf_transfer) or urllib fallback."""
    work_dir.mkdir(parents=True, exist_ok=True)
    hf_cache_dir.mkdir(parents=True, exist_ok=True)

    # Use fast huggingface_hub snapshot_download when no per-pattern file cap is requested
    if max_files_per_pattern is None:
        try:
            os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
            from huggingface_hub import snapshot_download  # type: ignore[import-not-found]

            snapshot_download(
                repo_id=HF_REPO_ID,
                repo_type="dataset",
                allow_patterns=patterns,
                local_dir=str(work_dir),
                cache_dir=str(hf_cache_dir),
                max_workers=workers,
            )
            return sorted(work_dir.rglob("*.npz"))
        except Exception as exc:
            print(f"[info] huggingface_hub unavailable/fallback ({exc}); using built-in threaded downloader.")

    # Threaded urllib fallback (also used when max_files_per_pattern caps a smoke test)
    rel_files: list[str] = []
    for pat in patterns:
        dir_rel = pat.rsplit("/", 1)[0]
        try:
            entries = _hf_list_tree(dir_rel)
            files = sorted(e["path"] for e in entries if e["type"] == "file" and e["path"].endswith(".npz"))
            if max_files_per_pattern is not None:
                files = files[:max_files_per_pattern]
            rel_files.extend(files)
        except Exception as exc:
            print(f"[warn] Failed listing {dir_rel}: {exc}")

    def _dl_one(rel: str) -> Path | None:
        try:
            return _download_file(rel, work_dir)
        except Exception as exc:
            print(f"[warn] Download failed for {rel}: {exc}")
            return None

    with ThreadPoolExecutor(max_workers=workers) as ex:
        results = [p for p in ex.map(_dl_one, rel_files) if p is not None]
    return sorted(results)


def _clear_raw_and_hf_cache(raw_group_dir: Path, hf_cache_dir: Path, clear_global_hf: bool = False) -> None:
    """Delete ephemeral raw downloads and Hugging Face cache cleanly so peak disk stays < 10 GB."""
    for target in (raw_group_dir, hf_cache_dir):
        if target.exists():
            shutil.rmtree(target, ignore_errors=True)

    if clear_global_hf:
        hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
        for sub in (hf_home / "hub", hf_home / "xet"):
            if sub.exists():
                shutil.rmtree(sub, ignore_errors=True)
    gc.collect()


def _estimate_clip_bytes(clip: dict[str, Any]) -> int:
    total = 0
    for v in clip.values():
        if isinstance(v, torch.Tensor):
            total += v.numel() * v.element_size()
    return total + 512


def _atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    shutil.copy2(src, tmp)
    tmp.replace(dst)


def _build_manifest_and_print(
    clip_records: list[dict[str, Any]],
    shard_entries: list[dict[str, Any]],
    skipped: list[dict[str, str]],
    val_fraction: float,
    seed: int,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    morph_counts = Counter(r["rig_morphology_id"] for r in clip_records)
    source_counts = Counter(r["source"] for r in clip_records)
    joint_hist = Counter(str(r["num_joints"]) for r in clip_records)
    n_total = max(len(clip_records), 1)

    morph_summary = {
        MORPHOLOGY_NAMES[m_id]: {
            "clips": int(morph_counts.get(m_id, 0)),
            "pct": round(100.0 * morph_counts.get(m_id, 0) / n_total, 2),
        }
        for m_id in range(len(MORPHOLOGY_NAMES))
    }

    by_skel: dict[str, list[dict[str, Any]]] = {}
    for r in clip_records:
        by_skel.setdefault(r["skeleton_id"], []).append(r)
    skel_ids = sorted(by_skel.keys())
    rng = random.Random(seed)
    rng.shuffle(skel_ids)
    n_val_skels = (
        min(max(1, int(round(len(skel_ids) * val_fraction))), max(1, len(skel_ids) - 1))
        if len(skel_ids) >= 2
        else 0
    )
    val_skels = set(skel_ids[:n_val_skels])
    val_recs = [r for s in val_skels for r in by_skel[s]]
    train_recs = [r for s in skel_ids[n_val_skels:] for r in by_skel[s]]
    val_morph_counts = Counter(MORPHOLOGY_NAMES[r["rig_morphology_id"]] for r in val_recs)

    val_summary = {
        "train_clips": len(train_recs),
        "train_skeletons": len(skel_ids) - len(val_skels),
        "val_clips": len(val_recs),
        "val_skeletons": len(val_skels),
        "val_morphology_breakdown": dict(val_morph_counts),
        "sample_val_skeleton_ids": sorted(val_skels)[:15],
    }

    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "fps": float(DEFAULT_FPS),
        "dtype": "float16",
        "static_dtype": "float32",
        "num_clips": len(clip_records),
        "num_shards": len(shard_entries),
        "num_skipped": len(skipped),
        "source_counts": dict(source_counts),
        "morphology_breakdown": morph_summary,
        "held_out_val_summary": val_summary,
        "joint_count_histogram": dict(sorted(joint_hist.items(), key=lambda kv: int(kv[0]))),
        "shards": shard_entries,
        "skipped_sample": skipped[:100],
    }
    if extra:
        manifest.update(extra)
    return manifest


def _print_summary(manifest: dict[str, Any]) -> None:
    print("\n=== Full UniML3D Pack Summary ===")
    print(
        f"Clips packed: {manifest['num_clips']:,} | Shards: {manifest['num_shards']} | "
        f"Skipped: {manifest['num_skipped']}"
    )
    print("Sources:", manifest["source_counts"])
    print("Morphology class breakdown:")
    for name, info in manifest["morphology_breakdown"].items():
        if info["clips"] > 0:
            print(f"  {name:12s}: {info['clips']:5d} ({info['pct']:5.1f}%)")
    vs = manifest["held_out_val_summary"]
    print(
        f"Held-out zero-shot val split: train={vs['train_clips']} clips ({vs['train_skeletons']} rigs) | "
        f"val={vs['val_clips']} clips ({vs['val_skeletons']} held-out rigs) | "
        f"val_morph={vs['val_morphology_breakdown']}"
    )
    if "tar_path" in manifest:
        print(f"Drive-ready archive: {manifest['tar_path']} ({manifest.get('tar_size_mb', 0.0)} MB)")


# ---------------------------------------------------------------------------
# Mode 1: Low-Disk Streaming Bucket Mode (--stream-buckets, Colab CPU Ready)
# ---------------------------------------------------------------------------


def build_stream_buckets(
    output_dir: Path,
    drive_out: Path | None,
    work_dir: Path,
    bucket_batch_size: int = 4,
    max_buckets: int | None = None,
    max_files_per_bucket: int | None = None,
    max_shard_mb: float = 950.0,
    max_joints: int = 96,
    min_frames: int = 1,
    workers: int = 8,
    verify_fk: bool = True,
    sanitize_deform: bool = True,
    create_tar: bool = True,
    clear_global_hf_cache: bool = False,
    val_fraction: float = 0.10,
    seed: int = 42,
) -> dict[str, Any]:
    """Stream Mixamo + 64 Objaverse buckets in bounded-disk batches (< 10 GB peak), syncing to Drive."""
    dest_dir = drive_out if drive_out is not None else output_dir
    dest_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    meta_dir = work_dir / "meta"
    raw_dir = work_dir / "raw_stage"
    hf_cache_dir = work_dir / "hf_cache"
    meta_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load or resume state from dest_dir (survives Colab runtime disconnects!)
    state_file = dest_dir / "stream_state.json"
    completed_units: set[str] = set()
    shard_entries: list[dict[str, Any]] = []
    clip_records: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []

    if state_file.exists():
        prev = json.loads(state_file.read_text(encoding="utf-8"))
        completed_units = set(prev.get("completed_units", []))
        shard_entries = list(prev.get("shards", []))
        clip_records = list(prev.get("clip_records", []))
        skipped = list(prev.get("skipped", []))
        print(
            f"[resume] Loaded stream_state.json from {dest_dir}: "
            f"{len(completed_units)} completed unit(s), {len(clip_records)} clips, {len(shard_entries)} shard(s)."
        )

    # 2. Download lightweight metadata CSVs once (~4.8 MB)
    print("Downloading/verifying UniML3D metadata (skeletons.csv, clips.csv)...")
    _download_file("skeletons.csv", meta_dir)
    _download_file("clips.csv", meta_dir)
    meta_index = UniML3DMetadataIndex.load(meta_dir)

    max_shard_bytes = int(max_shard_mb * 1024 * 1024)
    shard_idx = len(shard_entries)

    def _save_state_and_manifest() -> dict[str, Any]:
        manifest = _build_manifest_and_print(
            clip_records=clip_records,
            shard_entries=shard_entries,
            skipped=skipped,
            val_fraction=val_fraction,
            seed=seed,
            extra={"completed_units": sorted(completed_units)},
        )
        m_tmp = (dest_dir / "manifest.json.tmp")
        m_tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        m_tmp.replace(dest_dir / "manifest.json")
        if dest_dir != output_dir:
            _atomic_copy(dest_dir / "manifest.json", output_dir / "manifest.json")

        s_tmp = state_file.with_suffix(".json.tmp")
        s_tmp.write_text(
            json.dumps(
                {
                    "completed_units": sorted(completed_units),
                    "shards": shard_entries,
                    "clip_records": clip_records,
                    "skipped": skipped[-500:],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        s_tmp.replace(state_file)
        return manifest

    def _flush_clips_to_shards(packed_clips: list[dict[str, Any]]) -> None:
        nonlocal shard_idx
        if not packed_clips:
            return
        # Sort by joint count so every shard is naturally length-bucketed
        packed_clips.sort(key=lambda c: (c["num_joints"], c["num_frames"], c["clip_id"]))

        buf: list[dict[str, Any]] = []
        buf_bytes = 0

        def _write_one(batch: list[dict[str, Any]]) -> None:
            nonlocal shard_idx
            shard_name = f"shard_{shard_idx:05d}.pt"
            local_shard = output_dir / shard_name
            local_tmp = output_dir / f"{shard_name}.tmp"
            payload = {
                "schema_version": SCHEMA_VERSION,
                "fps": float(DEFAULT_FPS),
                "dtype": "float16",
                "static_dtype": "float32",
                "clips": batch,
            }
            torch.save(payload, local_tmp)
            local_tmp.replace(local_shard)
            size_bytes = local_shard.stat().st_size

            if dest_dir != output_dir:
                _atomic_copy(local_shard, dest_dir / shard_name)
                # Remove local shard copy once safely synced to Drive to keep Colab NVMe clean
                local_shard.unlink(missing_ok=True)

            shard_entries.append(
                {
                    "file": shard_name,
                    "num_clips": len(batch),
                    "min_joints": min(c["num_joints"] for c in batch),
                    "max_joints": max(c["num_joints"] for c in batch),
                    "total_frames": sum(c["num_frames"] for c in batch),
                    "size_bytes": size_bytes,
                }
            )
            print(f"  Synced {shard_name} -> {dest_dir}: {len(batch)} clips ({size_bytes / 1e6:.2f} MB)")
            shard_idx += 1

        for c in packed_clips:
            cb = _estimate_clip_bytes(c)
            if buf and buf_bytes + cb > max_shard_bytes:
                _write_one(buf)
                buf = []
                buf_bytes = 0
            buf.append(c)
            buf_bytes += cb
        if buf:
            _write_one(buf)

    def _process_unit(unit_name: str, source: str, patterns: list[str]) -> None:
        if unit_name in completed_units:
            print(f"[skip] Unit '{unit_name}' already completed.")
            return

        print(f"\n[stream] Processing unit '{unit_name}' ({len(patterns)} pattern(s))...")
        # Ensure clean stage before downloading
        _clear_raw_and_hf_cache(raw_dir, hf_cache_dir, clear_global_hf=False)

        try:
            npz_files = _download_patterns(
                patterns=patterns,
                work_dir=raw_dir,
                hf_cache_dir=hf_cache_dir,
                workers=workers,
                max_files_per_pattern=max_files_per_bucket,
            )
            print(f"  Downloaded {len(npz_files)} .npz files for '{unit_name}'; packing...")

            packed_unit: list[dict[str, Any]] = []
            for p in npz_files:
                cid = p.stem
                try:
                    rc = load_uniml3d_npz(p, source=source, meta_index=meta_index)
                    if len(rc.parents) > max_joints:
                        skipped.append({"clip_id": cid, "source": source, "reason": f"J={len(rc.parents)}>{max_joints}"})
                        continue
                    packed = pack_raw_clip(
                        rc, target_fps=DEFAULT_FPS, verify_fk=verify_fk, sanitize_deform=sanitize_deform
                    )
                    if packed["num_frames"] < min_frames or packed["num_joints"] > max_joints:
                        skipped.append({"clip_id": cid, "source": source, "reason": f"T={packed['num_frames']},J={packed['num_joints']}"})
                        continue
                    packed_unit.append(packed)
                    clip_records.append(
                        {
                            "clip_id": packed["clip_id"],
                            "source": packed["source"],
                            "skeleton_id": packed["skeleton_id"],
                            "num_joints": packed["num_joints"],
                            "num_frames": packed["num_frames"],
                            "rig_morphology_id": packed["rig_morphology_id"],
                        }
                    )
                except Exception as exc:
                    skipped.append({"clip_id": cid, "source": source, "reason": str(exc)})

            _flush_clips_to_shards(packed_unit)
            del packed_unit
            completed_units.add(unit_name)
            _save_state_and_manifest()
        finally:
            # Always clean raw downloads + HF cache after every unit (zero orphaned temp files!)
            _clear_raw_and_hf_cache(raw_dir, hf_cache_dir, clear_global_hf=clear_global_hf_cache)

    # 3. Unit 0: Mixamo first
    _process_unit("mixamo", "mixamo", ["export/mixamo/motions/*.npz"])

    # 4. Units 1..N: 64 Objaverse hash buckets {00..3f} in groups of `bucket_batch_size` (default 4)
    buckets = list(ALL_OBJAVERSE_BUCKETS[:max_buckets] if max_buckets is not None else ALL_OBJAVERSE_BUCKETS)
    for g_start in range(0, len(buckets), bucket_batch_size):
        group = buckets[g_start : g_start + bucket_batch_size]
        unit_name = f"objaverse_{group[0]}_{group[-1]}"
        patterns = [f"export/objaverse/motions/{b}/*.npz" for b in group]
        _process_unit(unit_name, "objaverse", patterns)

    # Clean up temporary metadata & empty work_dir so zero orphaned temp files remain
    shutil.rmtree(work_dir, ignore_errors=True)

    # 5. Bundle all completed shards + manifest.json into uniml3d_v2.tar inside dest_dir
    manifest = _save_state_and_manifest()
    if create_tar and shard_entries:
        tar_path = dest_dir / "uniml3d_v2.tar"
        tar_tmp = dest_dir / "uniml3d_v2.tar.tmp"
        with tarfile.open(tar_tmp, "w") as tf:
            tf.add(dest_dir / "manifest.json", arcname="manifest.json")
            for se in shard_entries:
                tf.add(dest_dir / se["file"], arcname=se["file"])
        tar_tmp.replace(tar_path)
        manifest["tar_path"] = str(tar_path)
        manifest["tar_size_mb"] = round(tar_path.stat().st_size / 1e6, 2)
        (dest_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    _print_summary(manifest)
    return manifest


# ---------------------------------------------------------------------------
# Mode 2: Standard Local Capped Builder (for quick local `--max-clips` samples)
# ---------------------------------------------------------------------------


def discover_remote_clips_from_csv(
    clips_csv: Path,
    sources: Sequence[str],
    max_clips: int | None = None,
) -> list[tuple[str, str]]:
    want = {s.lower() for s in sources}
    available_export = [
        item["path"].split("/")[-1]
        for item in _hf_list_tree("export")
        if item["type"] == "directory"
    ]
    target_sources = sorted(available_export) if "all" in want else [s for s in sources if s in available_export]

    valid_sources: list[str] = []
    for src in target_sources:
        try:
            src_entries = _hf_list_tree(f"export/{src}")
            if any(e["type"] == "directory" and e["path"].endswith("/motions") for e in src_entries):
                valid_sources.append(src)
            else:
                print(f"[info] Skipping export/{src} (no motions/ directory on Hugging Face).")
        except Exception as exc:
            print(f"[warn] Could not inspect export/{src}: {exc}")

    per_source_files: dict[str, list[str]] = {}
    per_source_cap = (
        max(1, (max_clips + len(valid_sources) - 1) // max(len(valid_sources), 1))
        if max_clips is not None and valid_sources
        else None
    )

    for src in valid_sources:
        motions_rel = f"export/{src}/motions"
        try:
            entries = _hf_list_tree(motions_rel)
        except Exception as exc:
            print(f"[warn] Could not list {motions_rel}: {exc}")
            continue

        npz_paths: list[str] = []
        subdirs = sorted(e["path"] for e in entries if e["type"] == "directory")
        direct_files = sorted(e["path"] for e in entries if e["type"] == "file" and e["path"].endswith(".npz"))
        npz_paths.extend(direct_files)

        if subdirs:
            if per_source_cap is not None:
                buckets_to_scan = subdirs[: min(len(subdirs), max(per_source_cap, 16))]
                per_bucket = max(1, (per_source_cap + len(buckets_to_scan) - 1) // len(buckets_to_scan))
            else:
                buckets_to_scan = subdirs
                per_bucket = None

            for bdir in buckets_to_scan:
                try:
                    b_entries = _hf_list_tree(bdir)
                    b_files = sorted(e["path"] for e in b_entries if e["type"] == "file" and e["path"].endswith(".npz"))
                    if per_bucket is not None:
                        b_files = b_files[:per_bucket]
                    npz_paths.extend(b_files)
                    if per_source_cap is not None and len(npz_paths) >= per_source_cap:
                        break
                except Exception as exc:
                    print(f"[warn] Skipping bucket {bdir}: {exc}")

        if per_source_cap is not None:
            npz_paths = npz_paths[:per_source_cap]
        per_source_files[src] = npz_paths
        print(f"Discovered {len(npz_paths):,} remote clips in export/{src}/motions")

    combined: list[tuple[str, str]] = []
    max_len = max((len(v) for v in per_source_files.values()), default=0)
    for i in range(max_len):
        for src in valid_sources:
            lst = per_source_files.get(src, [])
            if i < len(lst):
                combined.append((src, lst[i]))
                if max_clips is not None and len(combined) >= max_clips:
                    return combined
    return combined


def build_full_uniml3d(
    cache_dir: Path,
    output_dir: Path,
    sources: Sequence[str] = DEFAULT_SOURCES,
    max_clips: int | None = None,
    chunk_size: int = 256,
    max_shard_mb: float = 950.0,
    max_joints: int = 96,
    min_frames: int = 1,
    workers: int = 8,
    verify_fk: bool = True,
    sanitize_deform: bool = True,
    create_tar: bool = True,
    val_fraction: float = 0.10,
    seed: int = 42,
) -> dict[str, Any]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Downloading/verifying UniML3D metadata (skeletons.csv, clips.csv)...")
    _download_file("skeletons.csv", cache_dir)
    clips_csv = _download_file("clips.csv", cache_dir)
    meta_index = UniML3DMetadataIndex.load(cache_dir)

    state_path = output_dir / "build_state.json"
    done_clip_ids: set[str] = set()
    shard_entries: list[dict[str, Any]] = []
    clip_records: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []

    if state_path.exists():
        prev = json.loads(state_path.read_text(encoding="utf-8"))
        done_clip_ids = set(prev.get("done_clip_ids", []))
        shard_entries = list(prev.get("shards", []))
        clip_records = list(prev.get("clip_records", []))
        skipped = list(prev.get("skipped", []))
        print(f"Resuming build: {len(done_clip_ids)} clips across {len(shard_entries)} existing shard(s).")

    remote_items = discover_remote_clips_from_csv(clips_csv, sources=sources, max_clips=max_clips)
    pending = [(src, rel) for src, rel in remote_items if Path(rel).stem not in done_clip_ids]
    print(f"Total target clips: {len(remote_items)} | Pending: {len(pending)}")

    max_shard_bytes = int(max_shard_mb * 1024 * 1024)
    shard_buffer: list[dict[str, Any]] = []
    shard_bytes = 0
    shard_idx = len(shard_entries)

    def _flush_shard() -> None:
        nonlocal shard_buffer, shard_bytes, shard_idx
        if not shard_buffer:
            return
        shard_buffer.sort(key=lambda c: (c["num_joints"], c["num_frames"], c["clip_id"]))
        shard_name = f"shard_{shard_idx:05d}.pt"
        shard_path = output_dir / shard_name
        tmp_path = output_dir / f"{shard_name}.tmp"
        torch.save(
            {
                "schema_version": SCHEMA_VERSION,
                "fps": float(DEFAULT_FPS),
                "dtype": "float16",
                "static_dtype": "float32",
                "clips": shard_buffer,
            },
            tmp_path,
        )
        tmp_path.replace(shard_path)
        shard_entries.append(
            {
                "file": shard_name,
                "num_clips": len(shard_buffer),
                "min_joints": min(c["num_joints"] for c in shard_buffer),
                "max_joints": max(c["num_joints"] for c in shard_buffer),
                "total_frames": sum(c["num_frames"] for c in shard_buffer),
                "size_bytes": shard_path.stat().st_size,
            }
        )
        print(f"  Flushed {shard_name}: {len(shard_buffer)} clips, {shard_path.stat().st_size / 1e6:.2f} MB")
        shard_idx += 1
        shard_buffer = []
        shard_bytes = 0
        gc.collect()

        state_tmp = state_path.with_suffix(".json.tmp")
        state_tmp.write_text(
            json.dumps(
                {
                    "done_clip_ids": sorted(done_clip_ids),
                    "shards": shard_entries,
                    "clip_records": clip_records,
                    "skipped": skipped[-500:],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        state_tmp.replace(state_path)

    for c_start in range(0, len(pending), chunk_size):
        chunk = pending[c_start : c_start + chunk_size]

        def _dl_pair(item: tuple[str, str]) -> tuple[str, str, Path | None, str | None]:
            src, rel = item
            try:
                return src, rel, _download_file(rel, cache_dir), None
            except Exception as exc:
                return src, rel, None, str(exc)

        with ThreadPoolExecutor(max_workers=workers) as ex:
            downloaded = list(ex.map(_dl_pair, chunk))

        for src, rel, local_p, dl_err in downloaded:
            cid = Path(rel).stem
            if dl_err is not None or local_p is None:
                skipped.append({"clip_id": cid, "source": src, "reason": f"download: {dl_err}"})
                continue
            try:
                rc = load_uniml3d_npz(local_p, source=src, meta_index=meta_index)
                if len(rc.parents) > max_joints:
                    skipped.append({"clip_id": cid, "source": src, "reason": f"J={len(rc.parents)}>{max_joints}"})
                    continue
                packed = pack_raw_clip(
                    rc, target_fps=DEFAULT_FPS, verify_fk=verify_fk, sanitize_deform=sanitize_deform
                )
                if packed["num_frames"] < min_frames or packed["num_joints"] > max_joints:
                    skipped.append({"clip_id": cid, "source": src, "reason": f"T={packed['num_frames']},J={packed['num_joints']}"})
                    continue
                shard_buffer.append(packed)
                shard_bytes += _estimate_clip_bytes(packed)
                done_clip_ids.add(packed["clip_id"])
                clip_records.append(
                    {
                        "clip_id": packed["clip_id"],
                        "source": packed["source"],
                        "skeleton_id": packed["skeleton_id"],
                        "num_joints": packed["num_joints"],
                        "num_frames": packed["num_frames"],
                        "rig_morphology_id": packed["rig_morphology_id"],
                    }
                )
                if shard_bytes >= max_shard_bytes:
                    _flush_shard()
            except Exception as exc:
                skipped.append({"clip_id": cid, "source": src, "reason": str(exc)})

    _flush_shard()

    manifest = _build_manifest_and_print(
        clip_records=clip_records,
        shard_entries=shard_entries,
        skipped=skipped,
        val_fraction=val_fraction,
        seed=seed,
    )
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if create_tar and shard_entries:
        tar_path = output_dir.with_suffix(".tar")
        with tarfile.open(tar_path, "w") as tf:
            tf.add(manifest_path, arcname="manifest.json")
            for se in shard_entries:
                tf.add(output_dir / se["file"], arcname=se["file"])
        manifest["tar_path"] = str(tar_path)
        manifest["tar_size_mb"] = round(tar_path.stat().st_size / 1e6, 2)

    _print_summary(manifest)
    return manifest


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Resumably download & pack Linzhan/UniML3D into Drive-ready schema-v2 .pt shards + uniml3d_v2.tar."
    )
    p.add_argument("--stream-buckets", action="store_true", help="Low-disk (<10 GB) streaming mode for Colab CPU runtimes.")
    p.add_argument("--bucket-batch-size", type=int, default=4, help="Objaverse hash buckets per streaming batch (default: 4).")
    p.add_argument("--max-buckets", type=int, default=None, help="Limit Objaverse hash buckets (for local testing).")
    p.add_argument("--max-files-per-bucket", type=int, default=None, help="Optional per-bucket/source file cap for fast local tests.")
    p.add_argument("--drive-out", type=Path, default=None, help="Destination directory (e.g. Google Drive) synced after every batch.")
    p.add_argument("--work-dir", type=Path, default=Path("data/_stream_work"), help="Ephemeral staging & HF cache dir wiped after each batch.")
    p.add_argument("--clear-global-hf-cache", action="store_true", help="Also clear global ~/.cache/huggingface/hub after each batch (for Colab).")

    p.add_argument("--cache-dir", type=Path, default=Path("data/raw_uniml3d"), help="Local resumable raw download cache (non-stream mode).")
    p.add_argument("--output", type=Path, default=Path("data/shards_uniml3d"), help="Local output directory for .pt shards.")
    p.add_argument("--sources", nargs="+", default=list(DEFAULT_SOURCES), help="UniML3D export sources (non-stream mode).")
    p.add_argument("--max-clips", type=int, default=None, help="Optional cap on total clips (non-stream mode).")
    p.add_argument("--chunk-size", type=int, default=256)
    p.add_argument("--max-shard-mb", type=float, default=950.0)
    p.add_argument("--max-joints", type=int, default=96)
    p.add_argument("--min-frames", type=int, default=1)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--no-verify-fk", action="store_true")
    p.add_argument("--no-sanitize-deform", action="store_true")
    p.add_argument("--no-tar", action="store_true")
    p.add_argument("--val-fraction", type=float, default=0.10)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.stream_buckets:
        build_stream_buckets(
            output_dir=args.output,
            drive_out=args.drive_out,
            work_dir=args.work_dir,
            bucket_batch_size=args.bucket_batch_size,
            max_buckets=args.max_buckets,
            max_files_per_bucket=args.max_files_per_bucket,
            max_shard_mb=args.max_shard_mb,
            max_joints=args.max_joints,
            min_frames=args.min_frames,
            workers=args.workers,
            verify_fk=not args.no_verify_fk,
            sanitize_deform=not args.no_sanitize_deform,
            create_tar=not args.no_tar,
            clear_global_hf_cache=args.clear_global_hf_cache,
            val_fraction=args.val_fraction,
            seed=args.seed,
        )
    else:
        build_full_uniml3d(
            cache_dir=args.cache_dir,
            output_dir=args.output,
            sources=args.sources,
            max_clips=args.max_clips,
            chunk_size=args.chunk_size,
            max_shard_mb=args.max_shard_mb,
            max_joints=args.max_joints,
            min_frames=args.min_frames,
            workers=args.workers,
            verify_fk=not args.no_verify_fk,
            sanitize_deform=not args.no_sanitize_deform,
            create_tar=not args.no_tar,
            val_fraction=args.val_fraction,
            seed=args.seed,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
