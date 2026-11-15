"""Row fingerprints, so that exact duplicate inputs can be used as groups.

Feeding ``label_mixed_groups(labels, row_fingerprint(...))`` counts sets of rows whose
inputs are bit-identical but whose labels differ: label contradictions that no model
can resolve, found without fitting anything.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np

_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)
_P = np.uint64(0x100000001B3)


def _mix(x: np.ndarray) -> np.ndarray:
    # splitmix64 finaliser; uint64 arithmetic wraps, which is intended
    with np.errstate(over="ignore"):
        x = (x ^ (x >> np.uint64(30))) * _M1
        x = (x ^ (x >> np.uint64(27))) * _M2
        return x ^ (x >> np.uint64(31))


def column_bits(col: np.ndarray) -> np.ndarray:
    """Exact bit pattern of a numeric column as uint64 (+0.0 and -0.0 made equal)."""
    a = np.ascontiguousarray(col)
    if a.dtype.kind == "f":
        a = a + 0.0  # turns -0.0 into +0.0
        width = a.dtype.itemsize
        a = a.view({4: np.uint32, 8: np.uint64, 2: np.uint16}[width])
    return a.astype(np.uint64)


def update_fingerprint(h: np.ndarray | None, col: np.ndarray) -> np.ndarray:
    """Fold one column into a running row fingerprint (start with ``h=None``)."""
    v = _mix(column_bits(col))
    if h is None:
        return v
    with np.errstate(over="ignore"):
        # multiply before xor so that swapping two columns changes the fingerprint
        return _mix((h * _P) ^ v)


def row_fingerprint(columns: Iterable[np.ndarray]) -> np.ndarray:
    """64-bit fingerprint per row over the given columns (same order every time)."""
    h = None
    for c in columns:
        h = update_fingerprint(h, np.asarray(c))
    if h is None:
        raise ValueError("no columns given")
    return h
