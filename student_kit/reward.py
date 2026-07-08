"""Compatibility wrapper for the root-level reward implementation."""

from __future__ import annotations

import importlib.util
from pathlib import Path


_ROOT_REWARD = Path(__file__).resolve().parents[1] / "reward.py"
_SPEC = importlib.util.spec_from_file_location("_logo_reward_impl", _ROOT_REWARD)
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"Cannot load reward implementation from {_ROOT_REWARD}")
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)

for _name in getattr(_MODULE, "__all__", []):
    globals()[_name] = getattr(_MODULE, _name)

__all__ = list(getattr(_MODULE, "__all__", []))
