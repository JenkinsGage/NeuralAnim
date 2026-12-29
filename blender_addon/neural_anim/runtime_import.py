"""Import helper that resolves bundled `runtime_np` or repository-level `runtime_np`."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
_BUNDLED = _THIS_DIR / "runtime_np"
_REPO_ROOT = _THIS_DIR.parents[1]

if _BUNDLED.is_dir():
    if str(_THIS_DIR) not in sys.path:
        sys.path.insert(0, str(_THIS_DIR))
    runtime_np = importlib.import_module("runtime_np")
else:
    if str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))
    runtime_np = importlib.import_module("runtime_np")

__all__ = ["runtime_np"]
