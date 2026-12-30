#!/usr/bin/env python3
"""Build a self-contained offline Blender 5.x Extension .zip for NeuralAnim (Windows x64).

Bundles into ONE drag-and-drop .zip (~145 MB, zero internet / zero pip / zero PyTorch needed):
  - `blender_addon/neural_anim/` (Blender 5.3 Slotted-Actions UI & operators)
  - `runtime_np/` (pure-NumPy FK, canonicalization, DLS IK, Heun/Euler/Loop solvers)
  - `models/` (`autopose_t1_j64_fp16.onnx`, `inbetween_fp16.onnx`, `rigflow_fp16.onnx.data`)
  - `wheels/` (`onnxruntime_directml` + minimal non-Blender deps for Python 3.13 win_amd64)
  - `blender_manifest.toml` validated and built with `blender --command extension build`
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]

# Packages already shipped by Blender 5.3's embedded Python (do not bundle duplicate copies)
_BLENDER_PREINSTALLED_PREFIXES = ("numpy-", "packaging-")

_MODEL_FILES = (
    "autopose_t1_j64_fp16.onnx",
    "inbetween_fp16.onnx",
    "rigflow_fp16.onnx.data",
    "export_manifest.json",
)


def _download_windows_wheels(
    python_exe: Path,
    wheels_cache: Path,
    py_ver: str = "3.13",
) -> list[Path]:
    """Download win_amd64 cp313 wheels for onnxruntime-directml (cached in outputs/wheel_cache)."""
    wheels_cache.mkdir(parents=True, exist_ok=True)
    existing = sorted(wheels_cache.glob("*.whl"))
    has_ort = any(w.name.lower().startswith("onnxruntime_directml-") for w in existing)
    if not has_ort:
        cmd = [
            str(python_exe),
            "-m",
            "pip",
            "download",
            "onnxruntime-directml",
            "--dest",
            str(wheels_cache),
            "--only-binary=:all:",
            "--platform",
            "win_amd64",
            "--python-version",
            py_ver,
            "--implementation",
            "cp",
        ]
        print("Downloading Windows cp313 wheels for onnxruntime-directml ...")
        subprocess.run(cmd, check=True)
        existing = sorted(wheels_cache.glob("*.whl"))

    kept = [
        w
        for w in existing
        if not any(w.name.lower().startswith(pref) for pref in _BLENDER_PREINSTALLED_PREFIXES)
    ]
    if not any(w.name.lower().startswith("onnxruntime_directml-") for w in kept):
        raise RuntimeError(f"onnxruntime_directml wheel missing in {wheels_cache}")
    return kept


def _render_manifest(version: str, wheel_rel_paths: list[str]) -> str:
    wheels_block = ",\n".join(f'  "{p}"' for p in wheel_rel_paths)
    return f'''schema_version = "1.0.0"

id = "neural_anim"
version = "{version}"
name = "NeuralAnim"
tagline = "Topology-invariant AI Auto-Poser & In-Betweener (DirectML ONNX)"
maintainer = "NeuralAnim"
type = "add-on"

tags = ["Animation", "Rigging"]
blender_version_min = "5.0.0"
license = ["SPDX:MIT"]
platforms = ["windows-x64"]

wheels = [
{wheels_block},
]

[build]
paths_exclude_pattern = [
  "__pycache__/",
  "/*.pyc",
  "/.git/",
]
'''


def build_extension(
    blender_dir: Path,
    onnx_dir: Path,
    out_dir: Path,
    version: str = "1.0.0",
    blender_version: str = "5.3",
    py_ver: str = "3.13",
) -> Path:
    blender_exe = blender_dir / "blender.exe"
    py_exe = blender_dir / blender_version / "python" / "bin" / "python.exe"
    if not blender_exe.exists():
        raise FileNotFoundError(f"Blender executable not found: {blender_exe}")
    if not py_exe.exists():
        py_exe = Path(sys.executable)

    for mf in _MODEL_FILES[:3]:
        if not (onnx_dir / mf).exists():
            raise FileNotFoundError(f"Missing ONNX model file: {onnx_dir / mf}")

    wheels_cache = _REPO_ROOT / "outputs" / "wheel_cache" / f"win_amd64_cp{py_ver.replace('.', '')}"
    wheels = _download_windows_wheels(py_exe, wheels_cache, py_ver=py_ver)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_zip = out_dir / f"neural_anim-{version}-windows_x64.zip"

    with tempfile.TemporaryDirectory(prefix="neural_anim_ext_stage_") as tmp:
        stage = Path(tmp) / "neural_anim"
        shutil.copytree(
            _REPO_ROOT / "blender_addon" / "neural_anim",
            stage,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        # Strip legacy bl_info from extension package? No — Blender 5.x accepts bl_info or manifest;
        # we validate with `blender --command extension validate` right below!
        shutil.copytree(
            _REPO_ROOT / "runtime_np",
            stage / "runtime_np",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )

        models_dst = stage / "models"
        models_dst.mkdir(parents=True, exist_ok=True)
        for mf in _MODEL_FILES:
            src_m = onnx_dir / mf
            if src_m.exists():
                shutil.copy2(src_m, models_dst / mf)

        wheels_dst = stage / "wheels"
        wheels_dst.mkdir(parents=True, exist_ok=True)
        wheel_rels: list[str] = []
        for w in wheels:
            shutil.copy2(w, wheels_dst / w.name)
            wheel_rels.append(f"./wheels/{w.name}")

        (stage / "blender_manifest.toml").write_text(
            _render_manifest(version=version, wheel_rel_paths=wheel_rels),
            encoding="utf-8",
        )

        print("Validating Blender 5.x Extension manifest ...")
        subprocess.run(
            [str(blender_exe), "--factory-startup", "--command", "extension", "validate", str(stage)],
            check=True,
        )

        print(f"Building offline Blender Extension -> {out_zip} ...")
        subprocess.run(
            [
                str(blender_exe),
                "--factory-startup",
                "--command",
                "extension",
                "build",
                "--source-dir",
                str(stage),
                "--output-filepath",
                str(out_zip),
            ],
            check=True,
        )

    size_mb = out_zip.stat().st_size / (1024 * 1024)
    summary = {
        "extension_zip": str(out_zip),
        "size_mb": round(size_mb, 2),
        "version": version,
        "platform": "windows-x64",
        "wheels_bundled": [w.name for w in wheels],
        "models_bundled": [f for f in _MODEL_FILES if (onnx_dir / f).exists()],
    }
    print(json.dumps(summary, indent=2))
    return out_zip


def main() -> int:
    p = argparse.ArgumentParser(description="Build all-in-one offline Blender 5.x Extension .zip for NeuralAnim.")
    p.add_argument("--blender-dir", type=Path, default=Path(r"J:\Programs\Blender\Blender5.3"))
    p.add_argument("--blender-version", type=str, default="5.3")
    p.add_argument("--onnx-dir", type=Path, default=_REPO_ROOT / "outputs" / "onnx")
    p.add_argument("--out-dir", type=Path, default=_REPO_ROOT / "outputs" / "dist")
    p.add_argument("--version", type=str, default="1.0.0")
    args = p.parse_args()
    build_extension(
        blender_dir=args.blender_dir,
        onnx_dir=args.onnx_dir,
        out_dir=args.out_dir,
        version=args.version,
        blender_version=args.blender_version,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
