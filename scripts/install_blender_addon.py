#!/usr/bin/env python3
"""Install the self-contained NeuralAnim addon (with bundled runtime_np) into Blender 5.3."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]


def install_addon(
    blender_dir: Path,
    blender_version: str = "5.3",
    install_ort: bool = True,
    enable_in_prefs: bool = False,
) -> Path:
    addons_dir = Path(os.environ["APPDATA"]) / "Blender Foundation" / "Blender" / blender_version / "scripts" / "addons"
    dst = addons_dir / "neural_anim"
    addons_dir.mkdir(parents=True, exist_ok=True)

    if dst.exists():
        shutil.rmtree(dst)

    src_addon = _REPO_ROOT / "blender_addon" / "neural_anim"
    src_runtime = _REPO_ROOT / "runtime_np"
    shutil.copytree(
        src_addon,
        dst,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    shutil.copytree(
        src_runtime,
        dst / "runtime_np",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    print(f"Installed NeuralAnim addon -> {dst}")

    if install_ort:
        py_exe = blender_dir / blender_version / "python" / "bin" / "python.exe"
        if py_exe.exists():
            check = subprocess.run(
                [str(py_exe), "-c", "import onnxruntime as ort; print(ort.__version__, ort.get_available_providers())"],
                capture_output=True,
                text=True,
            )
            if check.returncode != 0 or "DmlExecutionProvider" not in check.stdout:
                print(f"Installing onnxruntime-directml into {py_exe} ...")
                subprocess.run([str(py_exe), "-m", "pip", "install", "-q", "onnxruntime-directml"], check=True)
            else:
                print(f"Blender Python ORT ready: {check.stdout.strip()}")

    if enable_in_prefs:
        blender_exe = blender_dir / "blender.exe"
        if blender_exe.exists():
            subprocess.run(
                [
                    str(blender_exe),
                    "-b",
                    "--python-expr",
                    "import addon_utils, bpy; addon_utils.enable('neural_anim', default_set=True); bpy.ops.wm.save_userpref()",
                ],
                check=True,
            )
            print("Enabled 'neural_anim' in Blender user preferences.")

    return dst


def main() -> int:
    p = argparse.ArgumentParser(description="Install NeuralAnim addon into Blender 5.3.")
    p.add_argument("--blender-dir", type=Path, default=Path(r"J:\Programs\Blender\Blender5.3"))
    p.add_argument("--blender-version", type=str, default="5.3")
    p.add_argument("--skip-ort", action="store_true")
    p.add_argument("--enable", action="store_true", help="Enable addon and save Blender user preferences.")
    args = p.parse_args()
    install_addon(
        blender_dir=args.blender_dir,
        blender_version=args.blender_version,
        install_ort=not args.skip_ort,
        enable_in_prefs=args.enable,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
