"""CWRU bearing data: sampling rate of the normal recordings, the audit at one rate, and
nearest-neighbour distances between windows.

Usage:
    python scripts/cwru_details.py PATH/TO/MAT_DIR     # the 40 files of audit_cwru.py

1. rate: the fault recordings of the 12k drive-end set hold about 10 s at 12 kHz; the
   normal recordings are about four times longer. The script reports the lengths and
   the ratio, and resamples the normal drive-end signals by 1/4 (polyphase filter with
   anti-aliasing) to 12 kHz;
2. the audit of audit_cwru.py at 12 kHz for every class: windows, label purity by
   recording, bearing and load, eta squared of window RMS and kurtosis, the oracle by
   bearing;
3. near-copies: every 2048-sample window is described by its log power in 64 frequency
   bands (standardized); for each window, the nearest other window (Euclidean) is found,
   and the script reports how often it comes from the same recording, from another
   recording of the same bearing, or from another class, and the ratio of the distance
   to the nearest window of the same recording to the distance to the nearest window of
   any other recording.

Writes results/cwru_details.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.signal import resample_poly
from scipy.stats import kurtosis
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from audit_cwru import RECORDINGS, WINDOW  # noqa: E402
from label_audit import eta_squared, label_mixed_groups, oracle_f1_sweep  # noqa: E402

N_BANDS = 64


def signals(mat_dir: Path) -> dict:
    out = {}
    for num in RECORDINGS:
        m = sio.loadmat(mat_dir / f"{num}.mat")
        out[num] = m[f"X{num:03d}_DE_time"].ravel().astype(np.float64)
    return out


def windows(sig: dict) -> tuple[pd.DataFrame, np.ndarray]:
    rows, spec = [], []
    edges = np.linspace(0, WINDOW // 2 + 1, N_BANDS + 1).astype(int)
    for num, x in sig.items():
        cls, load = RECORDINGS[num]
        n = len(x) // WINDOW
        w = x[: n * WINDOW].reshape(n, WINDOW)
        p = np.abs(np.fft.rfft(w - w.mean(1, keepdims=True), axis=1)) ** 2
        bands = np.stack([p[:, a:b].mean(1) for a, b in zip(edges[:-1], edges[1:])], axis=1)
        spec.append(np.log(bands + 1e-12))
        for i in range(n):
            rows.append({"recording": num, "label": cls, "load_hp": load, "bearing": cls,
                         "rms": float(np.sqrt((w[i] ** 2).mean())), "kurtosis": float(kurtosis(w[i]))})
    return pd.DataFrame(rows), np.vstack(spec)


def audit(d: pd.DataFrame) -> dict:
    faulty = (d["label"] != "normal").astype(int)
    return {
        "n_windows": int(len(d)),
        "windows_per_class": d["label"].value_counts().sort_index().to_dict(),
        "label_by_recording_pure": label_mixed_groups(d["label"], d["recording"]).n_pure,
        "classes_backed_by_one_bearing": len(label_mixed_groups(d["label"], d["bearing"]).labels_with_single_group),
        "label_by_load_mixed": label_mixed_groups(d["label"], d["load_hp"]).n_mixed,
        "fault_vs_normal_oracle_by_bearing": oracle_f1_sweep(faulty, d["bearing"]).best_f1,
        "eta_squared": {s: {"by_recording": eta_squared(d[s], d["recording"]).eta_squared,
                            "by_class": eta_squared(d[s], d["label"]).eta_squared,
                            "by_load": eta_squared(d[s], d["load_hp"]).eta_squared}
                        for s in ("rms", "kurtosis")},
    }


def nearest_neighbours(d: pd.DataFrame, spec: np.ndarray) -> dict:
    X = StandardScaler().fit_transform(spec)
    rec = d["recording"].to_numpy()
    lab = d["label"].to_numpy()
    nn = NearestNeighbors(n_neighbors=2).fit(X)
    dist, idx = nn.kneighbors(X)
    j = idx[:, 1]
    same_rec = rec[j] == rec
    same_class_other_rec = (lab[j] == lab) & ~same_rec
    # nearest window of the same recording and nearest of any other recording
    d_same = np.full(len(X), np.inf)
    d_other = np.full(len(X), np.inf)
    for r in np.unique(rec):
        m = rec == r
        a = NearestNeighbors(n_neighbors=2).fit(X[m]).kneighbors(X[m])[0][:, 1]
        b = NearestNeighbors(n_neighbors=1).fit(X[~m]).kneighbors(X[m])[0][:, 0]
        d_same[m], d_other[m] = a, b
    ratio = d_same / d_other
    return {
        "features": f"log power in {N_BANDS} frequency bands, standardized",
        "share_nearest_same_recording": float(same_rec.mean()),
        "share_nearest_other_recording_same_class": float(same_class_other_rec.mean()),
        "share_nearest_other_class": float((lab[j] != lab).mean()),
        "median_ratio_same_to_other_recording": float(np.median(ratio)),
        "share_ratio_below_one": float((ratio < 1).mean()),
        "median_ratio_by_class": pd.Series(ratio).groupby(lab).median().to_dict(),
    }


def main(mat_dir: str) -> dict:
    sig = signals(Path(mat_dir))
    lengths = {num: len(x) for num, x in sig.items()}
    normal = [n for n, (c, _) in RECORDINGS.items() if c == "normal"]
    fault_len = np.median([v for n, v in lengths.items() if n not in normal])
    out = {"lengths": {"normal": {n: lengths[n] for n in normal}, "fault_median": float(fault_len),
                       "normal_to_fault_length_ratio": {n: lengths[n] / fault_len for n in normal}}}
    d_orig, spec_orig = windows(sig)
    out["as_stored"] = {**audit(d_orig), "nearest_neighbours": nearest_neighbours(d_orig, spec_orig)}
    sig12 = {n: (resample_poly(x, 1, 4) if n in normal else x) for n, x in sig.items()}
    d12, spec12 = windows(sig12)
    out["normal_resampled_to_12k"] = {**audit(d12), "nearest_neighbours": nearest_neighbours(d12, spec12)}
    (ROOT / "results" / "cwru_details.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
