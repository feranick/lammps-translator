"""io_util.py — pure-stdlib leaf helpers: atomic JSON I/O, NaN-safe cleaning, and numeric primitives.

Zero internal imports so every module in lammps_translator can depend on it without cycles.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

_UNSET = object()


def read_json(path: str | Path, default=_UNSET):
    """Read and parse JSON from `path`. If `default` is given, return it on OSError or ValueError."""
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        if default is _UNSET:
            raise
        return default


def write_json(path: str | Path, data, *, indent: int | None = 1, default=None, atomic: bool = True) -> Path:
    """Serialize `data` as JSON to `path`, using a temp file + os.replace when `atomic` is True."""
    p = Path(path)
    text = json.dumps(data, indent=indent, default=default)
    if atomic:
        tmp = p.parent / f".{p.name}.{os.getpid()}.tmp"
        tmp.write_text(text)
        os.replace(tmp, p)
    else:
        p.write_text(text)
    return p


def clean_json(x):
    """Recursively convert numpy/scalar values into JSON-safe Python primitives (non-finite floats -> None)."""
    if isinstance(x, dict):
        return {str(k): clean_json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean_json(v) for v in x]
    if isinstance(x, bool):
        return x
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, int):
        return x
    if hasattr(x, "tolist"):
        return clean_json(x.tolist())
    if hasattr(x, "item"):
        return clean_json(x.item())
    return x


def to_float(v, *, finite: bool = True) -> float | None:
    """Parse `v` as float, returning None on failure (or when non-finite and `finite=True`)."""
    if isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if finite and not math.isfinite(f):
        return None
    return f


def is_num(v) -> bool:
    """True for finite int or float, False for bool and other types."""
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
