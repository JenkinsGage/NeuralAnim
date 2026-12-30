"""Extension-safe import helper for bundled `runtime_np` (or repo checkout fallback)."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

try:
    # Preferred: relative import inside self-contained Blender 5.x Extension package
    from . import runtime_np  # type: ignore[attr-defined]
except ImportError:
    # Dev checkout fallback when running straight from the repository without bundling
    _repo_root = Path(__file__).resolve().parents[2]
    if str(_repo_root) not in sys.path:
        sys.path.insert(0, str(_repo_root))
    runtime_np = importlib.import_module("runtime_np")

__all__ = ["runtime_np"]
