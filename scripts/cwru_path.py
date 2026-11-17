"""CWRU: is the 48 kHz acquisition path visible after resampling?

Usage: python -I scripts/cwru_path.py MAT_DIR_12K MAT_DIR_48K

The normal recordings of the drive-end set (97-100) come only at 48 kHz; the fault
recordings of the 12k drive-end set come at 12 kHz. The same faults were also recorded
at 48 kHz (drive-end 48k set). This script resamples every 48 kHz recording to 12 kHz
(polyphase, factor 1/4, as cwru_details.py does for the normal recordings) and asks, in
the style of the event-free-row test, whether the acquisition path can be told apart
when the event is held fixed:

1. fault recordings only, same classes and loads on both paths: label = 48 kHz path,
   groups = recordings, out-of-recording AUC against a null that swaps whole recordings
   (label_audit.event_free_test with every row kept);
2. transfer: a classifier trained on the fault recordings of both paths, which never sees
   a normal recording, scores the resampled normal recordings; a path signature shared by
   every 48 kHz recording places the normal windows on the 48 kHz side.

Features: log power of each 2048-sample window in 64 equal frequency bands up to 6 kHz,
the representation of cwru_details.py. A second run uses the spectral shape only (each
window's band powers minus their mean), which removes the overall energy that the faults
change.

3. native rate: the same two analyses on the stored signals, without resampling; the
   bands then cover each file's own frequency range up to its Nyquist frequency, so a
   classifier trained on 12 kHz against 48 kHz fault recordings learns what a 48 kHz
   spectrum looks like, and the normal recordings are scored by it. This asks at which
   rate the normal recordings were stored.

Writes results/cwru_path.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import scipy.io as sio
from scipy.signal import resample_poly
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from audit_cwru import RECORDINGS, WINDOW  # noqa: E402
from label_audit import event_free_test  # noqa: E402

N_BANDS = 64
N_PERM = 100
# drive-end 48k fault set: first file number of each class, loads 0-3 hp in order
FIRST_48K = {"IR007": 109, "B007": 122, "OR007@6": 135, "IR014": 174, "B014": 189, "OR014@6": 201,
             "IR021": 213, "B021": 226, "OR021@6": 238}
# 174.mat stores a 63,788-sample signal under the name X173; 216.mat is not served
SKIP_48K = {174, 216}


def de_signal(path: Path, num: int) -> np.ndarray:
    m = sio.loadmat(path)
    return m[f"X{num:03d}_DE_time"].ravel().astype(np.float64)


def band_power(x: np.ndarray) -> np.ndarray:
    n = len(x) // WINDOW
    w = x[: n * WINDOW].reshape(n, WINDOW)
    p = np.abs(np.fft.rfft(w - w.mean(1, keepdims=True), axis=1)) ** 2
    edges = np.linspace(0, WINDOW // 2 + 1, N_BANDS + 1).astype(int)
    return np.log(np.stack([p[:, a:b].mean(1) for a, b in zip(edges[:-1], edges[1:])], axis=1) + 1e-12)


def main(dir12: str, dir48: str) -> dict:
    dir12, dir48 = Path(dir12), Path(dir48)
    raw = []  # (number, class, load, path_48k, stored signal)
    for num, (cls, load) in RECORDINGS.items():
        raw.append((num, cls, load, int(cls == "normal"), de_signal(dir12 / f"{num}.mat", num)))
    for cls, first in FIRST_48K.items():
        for load in range(4):
            num = first + load
            if num not in SKIP_48K:
                raw.append((num, cls, load, 1, de_signal(dir48 / f"{num}.mat", num)))
    out = {}
    for rate, recs in (("resampled_to_12k", [(n, c, ld, p, resample_poly(x, 1, 4) if p else x) for n, c, ld, p, x in raw]),
                       ("native_rate", raw)):
        out[rate] = analyse(recs)
    out.update({"recordings_12k_fault": int(sum(1 for r in raw if r[3] == 0)),
                "recordings_48k_fault": int(sum(1 for r in raw if r[3] == 1 and r[1] != "normal")),
                "recordings_normal": int(sum(1 for r in raw if r[1] == "normal")),
                "skipped_48k": sorted(SKIP_48K), "n_permutations": N_PERM})
    (ROOT / "results" / "cwru_path.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


def analyse(recs) -> dict:
    F, meta = [], []
    for num, cls, load, p48, x in recs:
        b = band_power(x)
        F.append(b)
        meta += [(num, cls, load, p48)] * len(b)
    F = np.vstack(F)
    num = np.array([m[0] for m in meta])
    cls = np.array([m[1] for m in meta])
    p48 = np.array([m[3] for m in meta])
    fault = cls != "normal"
    out = {}
    for name, X in (("log_band_power", F), ("spectral_shape", F - F.mean(1, keepdims=True))):
        r = event_free_test(X, p48, num, fault, n_permutations=N_PERM, random_state=0)
        clf = HistGradientBoostingClassifier(max_iter=100, random_state=0).fit(X[fault], p48[fault])
        s = clf.predict_proba(X[~fault])[:, 1]
        per_rec = {int(n): float(s[num[~fault] == n].mean()) for n in np.unique(num[~fault])}
        out[name] = {"path_auc_fault_recordings": r.auc, "null_mean": r.null_mean, "null_q95": r.null_q95,
                     "p": r.p_value, "n_windows": r.n_rows, "recordings_per_path": r.groups_per_class,
                     "normal_windows_scored_48k_share": float((s > 0.5).mean()),
                     "normal_mean_score_by_recording": per_rec}
        print(name, json.dumps(out[name]), flush=True)
    return out


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
