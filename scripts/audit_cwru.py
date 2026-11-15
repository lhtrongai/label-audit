"""Audit of the Case Western Reserve University bearing data, standard 10-class setup.

Source: engineering.case.edu/bearingdatacenter (12k drive-end fault data and normal
baseline; no licence is stated on the site). Usage:
    python scripts/audit_cwru.py PATH/TO/MAT_DIR

The 10 classes are normal plus inner race, ball and outer race (centred at 6:00)
faults of 0.007, 0.014 and 0.021 inch, each recorded at motor loads 0-3 HP: 40
recordings. Rows are non-overlapping 2048-sample windows of the drive-end signal.

Group structure from the data centre's description: each fault was seeded once by
EDM on one bearing, which was then recorded at the four loads. So the physical bearing
is a group above the recording, and every class has exactly one bearing.
eta squared is used here on two window statistics (RMS, kurtosis) as a check of how
strongly windows identify their recording; it is not an R2 ceiling in this case.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.stats import kurtosis

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from label_audit import eta_squared, label_mixed_groups, oracle_f1_sweep  # noqa: E402

WINDOW = 2048
# file number -> (class, load in HP); file numbers from the 12k drive-end and normal pages
RECORDINGS = {}
for cls, first in [("normal", 97), ("IR007", 105), ("B007", 118), ("OR007@6", 130),
                   ("IR014", 169), ("B014", 185), ("OR014@6", 197),
                   ("IR021", 209), ("B021", 222), ("OR021@6", 234)]:
    for load in range(4):
        RECORDINGS[first + load] = (cls, load)


def windows(mat_dir: Path) -> pd.DataFrame:
    rows = []
    for num, (cls, load) in RECORDINGS.items():
        m = sio.loadmat(mat_dir / f"{num}.mat")
        key = f"X{num:03d}_DE_time"
        if key not in m:
            raise KeyError(f"{num}.mat has no {key}; variables: {sorted(m)}")
        x = m[key].ravel().astype(np.float64)
        n = len(x) // WINDOW
        w = x[: n * WINDOW].reshape(n, WINDOW)
        for i in range(n):
            rows.append({"recording": num, "label": cls, "load_hp": load,
                         "bearing": cls,  # one seeded bearing per class (see docstring)
                         "rms": float(np.sqrt((w[i] ** 2).mean())),
                         "kurtosis": float(kurtosis(w[i]))})
    return pd.DataFrame(rows)


def main(mat_dir: str) -> dict:
    d = windows(Path(mat_dir))
    by_rec = label_mixed_groups(d["label"], d["recording"])
    by_bearing = label_mixed_groups(d["label"], d["bearing"])
    by_load = label_mixed_groups(d["label"], d["load_hp"])
    faulty = (d["label"] != "normal").astype(int)
    oracle_bearing = oracle_f1_sweep(faulty, d["bearing"])
    fp = {s: {"by_recording": eta_squared(d[s], d["recording"]).eta_squared,
              "by_class": eta_squared(d[s], d["label"]).eta_squared,
              "by_load": eta_squared(d[s], d["load_hp"]).eta_squared}
          for s in ("rms", "kurtosis")}
    out = {
        "dataset": "CWRU bearing data, 12k drive end, 10-class setup",
        "window": WINDOW,
        "n_windows": int(len(d)),
        "n_recordings": int(d["recording"].nunique()),
        "windows_per_class": d["label"].value_counts().sort_index().to_dict(),
        "label_by_recording": by_rec.to_dict(include_tables=False),
        "label_by_bearing": by_bearing.to_dict(include_tables=False),
        "label_by_load": by_load.to_dict(include_tables=False),
        "fault_vs_normal_oracle_by_bearing": oracle_bearing.to_dict(include_tables=False),
        "eta_squared_window_statistics": fp,
    }
    res = ROOT / "results"
    res.mkdir(exist_ok=True)
    (res / "cwru.json").write_text(json.dumps(out, indent=2))

    print(f"{len(d)} windows of {WINDOW} samples from {out['n_recordings']} recordings")
    print(f"label by recording: {by_rec.n_pure} pure / {by_rec.n_mixed} mixed")
    print(f"label by bearing: {by_bearing.n_pure} pure / {by_bearing.n_mixed} mixed; "
          f"classes backed by a single bearing: {len(by_bearing.labels_with_single_group)} "
          f"of {d['label'].nunique()}")
    print(f"label by load: {by_load.n_pure} pure / {by_load.n_mixed} mixed")
    print(f"fault-vs-normal oracle F1 by bearing: {oracle_bearing.best_f1:.4f}; "
          f"10-class accuracy by bearing majority: {by_bearing.group_majority_accuracy:.4f}")
    for s, v in fp.items():
        print(f"eta squared of window {s}: by recording {v['by_recording']:.4f}, "
              f"by class {v['by_class']:.4f}, by load {v['by_load']:.4f}")
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
