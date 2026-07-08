#!/usr/bin/env python3
"""Compatibility entry point for ../eval_self.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_ROOT_EVAL = Path(__file__).resolve().parents[1] / 'eval_self.py'
_SPEC = importlib.util.spec_from_file_location('_logo_eval_self_impl', _ROOT_EVAL)
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f'Cannot load eval_self implementation from {_ROOT_EVAL}')
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)

main = _MODULE.main

if __name__ == '__main__':
    raise SystemExit(main())
