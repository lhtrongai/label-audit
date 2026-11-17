"""CWRU: how much of each spectral feature the class explains, beside how much the recording explains.

Usage: python -I scripts/cwru_eta.py MAT_DIR

Windows and features as in cwru_details.py (2048-sample windows, log power in 64 bands,
normal recordings resampled to 12 kHz). For every band, eta squared by class and by
recording; recordings are nested in classes (each class is one bearing under four loads),
so the recording's share is at least the class's, and the difference is the part that
varies between the loads of the same bearing.

Writes results/cwru_eta.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from audit_cwru import RECORDINGS  # noqa: E402
from cwru_details import signals, windows  # noqa: E402
from label_audit import eta_squared  # noqa: E402


def main(mat_dir: str) -> dict:
    sig = signals(Path(mat_dir))
    normal = [n for n, (c, _) in RECORDINGS.items() if c == "normal"]
    d, spec = windows({n: (resample_poly(x, 1, 4) if n in normal else x) for n, x in sig.items()})
    by_class = np.array([eta_squared(spec[:, j], d["label"]).eta_squared for j in range(spec.shape[1])])
    by_rec = np.array([eta_squared(spec[:, j], d["recording"]).eta_squared for j in range(spec.shape[1])])
    assert (by_rec >= by_class - 1e-12).all()
    out = {"bands": int(spec.shape[1]), "windows": int(len(d)), "classes": int(d["label"].nunique()),
           "recordings": int(d["recording"].nunique()),
           "by_class": {"median": float(np.median(by_class)), "min": float(by_class.min()), "max": float(by_class.max())},
           "by_recording": {"median": float(np.median(by_rec)), "min": float(by_rec.min()), "max": float(by_rec.max())},
           "gap_median": float(np.median(by_rec - by_class)),
           "rms_by_class": eta_squared(d["rms"], d["label"]).eta_squared,
           "rms_by_recording": eta_squared(d["rms"], d["recording"]).eta_squared}
    (ROOT / "results" / "cwru_eta.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    print(json.dumps(main(sys.argv[1]), indent=1))
