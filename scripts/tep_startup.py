"""Tennessee Eastman: is there anything to tell apart once the start-up transient is over?

Usage: python -I scripts/tep_startup.py PARQUET_DIR

tep_details.py compares every sample before onset with the samples after it, so its
early-versus-late AUC mixes the first samples of a run, which differ sharply, with the
rest of the pre-onset stretch. Here the first TRANSIENT_FIRST samples are left out: a
per-sample LightGBM classifier, five folds grouped by simulationRun, separates samples
TRANSIENT_FIRST+1 .. onset from the samples after onset on the fault-free runs of each
partition. The null moves the same-length block to a random position of each run
(circular shift of the block label, one offset per run), so it asks whether the
pre-onset stretch differs more than any other stretch of that length.

The transient detector of tep_details.py is restated by its cells. A cell is a set of
rows every per-sample detector must treat alike. With the fault state known, they are:
  - one cell per fault-free row (simulationRun, sample) with sample <= onset: that row
    (normal) and its bit-identical pre-onset copies in the faulty runs (one per fault,
    labelled faulty by the run-level convention); the cell is flagged when the row's
    early score is at least tau;
  - one cell per fault-free row after onset: that row alone (normal), flagged when its
    early score is at least tau;
  - one cell holding every faulty row after onset: always flagged.
The detector's F1 is computed with the scores of both classifiers.

Writes results/tep_startup.json.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from audit_tep import DESIGN, SPLITS, design_frame  # noqa: E402
from tep_details import TRANSIENT_FIRST, load_cube, transient_detector  # noqa: E402

N_NULL = 20
SEED = 0


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def oof_auc(X, y, run, keep):
    """Out-of-fold AUC on the rows in keep, folds grouped by run; also returns scores for every row."""
    score = np.empty(len(y))
    for a, b in GroupKFold(n_splits=5).split(X, y, run):
        a = a[keep[a]]
        m = LGBMClassifier(n_estimators=100, random_state=42, verbose=-1, n_jobs=-1).fit(X[a], y[a])
        score[b] = m.predict_proba(X[b])[:, 1]
    return float(roc_auc_score(y[keep], score[keep])), score


def main(dirpath: str) -> dict:
    dirpath = Path(dirpath)
    rng = np.random.default_rng(SEED)
    out = {"first_samples_left_out": TRANSIENT_FIRST, "null_draws": N_NULL}
    for split, cfg in SPLITS.items():
        free, fault = cfg["files"]
        onset = cfg["onset"]
        d1 = design_frame(dirpath / f"{fault}.parquet")
        n_fault = d1["faultNumber"].nunique()
        n_run, n_t = d1["simulationRun"].nunique(), int(d1["sample"].max())
        variables = [c for c in pq.read_schema(dirpath / f"{free}.parquet").names if c not in DESIGN]
        x0 = load_cube(dirpath / f"{free}.parquet", 1, n_run, n_t, variables)[0]
        X = x0.reshape(n_run * n_t, -1)
        sample = np.tile(np.arange(1, n_t + 1), n_run)
        run = np.repeat(np.arange(n_run), n_t)
        keep = sample > TRANSIENT_FIRST
        y = ((sample > TRANSIENT_FIRST) & (sample <= onset)).astype(int)
        auc, score = oof_auc(X, y, run, keep)
        log(f"{split}: samples {TRANSIENT_FIRST + 1}-{onset} vs {onset + 1}-{n_t}: AUC {auc:.4f}")
        # null: the block of samples TRANSIENT_FIRST+1..onset moved to a random offset inside
        # samples TRANSIENT_FIRST+1..n_t of each run, circularly
        length, span = onset - TRANSIENT_FIRST, n_t - TRANSIENT_FIRST
        pos = (sample - TRANSIENT_FIRST - 1)  # 0..span-1 on kept rows
        null = []
        for i in range(N_NULL):
            off = rng.integers(0, span, n_run)[run]
            yn = (keep & (((pos - off) % span) < length)).astype(int)
            null.append(oof_auc(X, yn, run, keep)[0])
            log(f"  null {i + 1}/{N_NULL}: {null[-1]:.4f}")
        null = np.array(null)
        det_new = transient_detector(score.reshape(n_run, n_t), onset, n_fault)
        out[split] = {
            "onset": onset, "n_samples": n_t, "n_runs": n_run, "n_faults": n_fault,
            "auc_after_startup_vs_after_onset": auc,
            "null_auc": {"mean": float(null.mean()), "max": float(null.max()), "min": float(null.min()),
                         "p": float((1 + (null >= auc).sum()) / (1 + len(null)))},
            "detector_with_this_score": det_new,
            "cells": {"pre_onset_cells": n_run * onset, "rows_per_pre_onset_cell": 1 + n_fault,
                      "post_onset_normal_cells": n_run * (n_t - onset),
                      "faulty_post_onset_rows_in_one_cell": n_fault * n_run * (n_t - onset)},
        }
    (ROOT / "results" / "tep_startup.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    print(json.dumps(main(sys.argv[1]), indent=1))
