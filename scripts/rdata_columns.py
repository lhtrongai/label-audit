"""Stream the columns of a data.frame out of a gzip RData file without loading it whole.

The Rieth et al. (2017) Tennessee Eastman files are 2-4 GB once decompressed, which is
more than pyreadr can hold in 8 GB of RAM. This reader walks R's XDR serialisation
(format version 2) column by column and keeps numeric columns as float32/int32 arrays,
so peak memory is about the size of the kept columns.

Only what a plain data.frame of numeric columns needs is implemented: pairlists,
symbols, character vectors, integer/real/logical vectors, generic vectors and back
references.
"""

from __future__ import annotations

import gzip
import struct
from typing import Dict, List

import numpy as np

NILVALUE, SYMSXP, LISTSXP, CHARSXP, LGLSXP, INTSXP, REALSXP, STRSXP, VECSXP = (
    254, 1, 2, 9, 10, 13, 14, 16, 19)
REFSXP, GLOBALENV, EMPTYENV, BASEENV, MISSINGARG = 255, 253, 242, 241, 251
CHUNK = 1 << 22  # elements per read


class _Stream:
    def __init__(self, path: str):
        self.fh = gzip.open(path, "rb")
        self.refs: List[object] = []

    def read(self, n: int) -> bytes:
        b = self.fh.read(n)
        if len(b) != n:
            raise EOFError("truncated RData stream")
        return b

    def int(self) -> int:
        return struct.unpack(">i", self.read(4))[0]

    def length(self) -> int:
        n = self.int()
        if n == -1:  # long vector
            hi, lo = self.int(), self.int()
            n = (hi << 32) + lo
        return n

    def vector(self, n: int, dtype: str, keep: bool, out_dtype) -> np.ndarray | None:
        size = np.dtype(dtype).itemsize
        out = np.empty(n, dtype=out_dtype) if keep else None
        done = 0
        while done < n:
            m = min(CHUNK, n - done)
            buf = self.read(m * size)
            if keep:
                out[done:done + m] = np.frombuffer(buf, dtype=dtype)
            done += m
        return out


def _item(s: _Stream, keep_vectors: bool = True):
    flags = s.int()
    typ = flags & 0xFF
    has_attr = bool(flags & (1 << 9))
    has_tag = bool(flags & (1 << 10))
    if typ in (NILVALUE, GLOBALENV, EMPTYENV, BASEENV, MISSINGARG):
        return None
    if typ == REFSXP:
        idx = flags >> 8
        if idx == 0:
            idx = s.int()
        return s.refs[idx - 1]
    if typ == SYMSXP:
        name = _item(s)
        s.refs.append(("sym", name))
        return ("sym", name)
    if typ == CHARSXP:
        n = s.int()
        return None if n == -1 else s.read(n).decode("utf-8", "replace")
    if typ == LISTSXP:
        attr = _item(s) if has_attr else None
        tag = _item(s) if has_tag else None
        car = _item(s, keep_vectors)
        cdr = _item(s, keep_vectors)
        node = [(tag[1] if tag else None, car)]
        if isinstance(cdr, list):
            node += cdr
        return node
    if typ in (INTSXP, LGLSXP, REALSXP):
        n = s.length()
        if typ == REALSXP:
            v = s.vector(n, ">f8", keep_vectors, np.float64)
        else:
            v = s.vector(n, ">i4", keep_vectors, np.int64)
        attr = _item(s) if has_attr else None
        return v
    if typ == STRSXP:
        n = s.length()
        v = [_item(s) for _ in range(n)]
        if has_attr:
            _item(s)
        return v
    if typ == VECSXP:
        raise ValueError("nested lists are not supported outside the top data.frame")
    raise ValueError(f"unsupported SEXP type {typ}")


def read_dataframe_columns(path: str, keep: Dict[int, str]) -> Dict[str, np.ndarray]:
    """Return {column name: array} for the 0-based column positions in ``keep``.

    ``keep`` maps position -> numpy dtype to store (e.g. {0: "int16", 3: "float32"}).
    Column names are read from the names attribute (stored after the data) and
    returned as keys; positions not in ``keep`` are decompressed and skipped.
    """
    s = _Stream(path)
    if s.read(5) not in (b"RDX2\n", b"RDX3\n") or s.read(2) != b"X\n":
        raise ValueError("not an XDR RData file")
    version = s.int()
    s.int(), s.int()
    if version == 3:
        s.read(s.int())
    flags = s.int()  # top pairlist node
    if flags & 0xFF != LISTSXP:
        raise ValueError("unexpected top-level object")
    if flags & (1 << 10):
        _item(s)  # object name
    vflags = s.int()
    if vflags & 0xFF != VECSXP:
        raise ValueError("first object is not a data.frame")
    ncol = s.length()
    cols: Dict[int, np.ndarray] = {}
    for j in range(ncol):
        f = s.int()
        typ = f & 0xFF
        if typ not in (INTSXP, REALSXP, LGLSXP):
            raise ValueError(f"column {j} has unsupported type {typ}")
        n = s.length()
        dtype = ">f8" if typ == REALSXP else ">i4"
        want = j in keep
        v = s.vector(n, dtype, want, np.dtype(keep[j]) if want else np.float64)
        if f & (1 << 9):
            _item(s)
        if want:
            cols[j] = v
    attrs = _item(s) if vflags & (1 << 9) else []
    names = next((v for t, v in attrs if t == "names"), None)
    if names is None or len(names) != ncol:
        raise ValueError("could not read column names")
    return {names[j]: v for j, v in cols.items()}

