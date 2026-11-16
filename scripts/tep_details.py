"""Tennessee Eastman (Rieth et al. 2017): details behind the audit's bounds.

Usage:
    python scripts/tep_details.py PARQUET_DIR      # files written by tep_to_parquet.py

Three additions to scripts/audit_tep.py, per partition (training: onset after sample
20 of 500; testing: after sample 160 of 960):

1. post-onset conflicts: faulty rows after onset that are still bit-identical to the
   fault-free row with the same simulationRun and sample, broken down by fault and by
   samples since onset, with the length of the identical stretch that follows onset in
   each run;
2. the exact binary F1 bound for any function of a single sample: the sorted sweep with
   row fingerprints as cells (every deterministic per-sample detector is constant on a
   set of identical inputs);
3. the start-up transient: a per-sample LightGBM classifier, five folds grouped by
   simulationRun, separates early from late samples of the fault-free runs (AUC); a
   detector that flags every faulty state, and a row in normal state only when it looks
   early, is scored in binary F1 against the two-state value of audit_tep.py.

Writes results/tep_details.json and results/tep_post_onset_conflicts.csv.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from audit_tep import DESIGN, SPLITS, cube_index, design_frame  # noqa: E402
from label_audit import oracle_f1_sweep, update_fingerprint  # noqa: E402


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_cube(path: Path, n_fault: int, n_run: int, n_t: int, variables):
    """(fault, run, sample, variable) float32 array in design order."""
    d = design_frame(path)
    order = cube_index(d, n_fault, n_run, n_t)
    f = pq.ParquetFile(path)
    out = np.empty((n_fault, n_run, n_t, len(variables)), dtype=np.float32)
    for j, v in enumerate(variables):
        out[..., j] = f.read(columns=[v]).column(0).to_numpy()[order].reshape(n_fault, n_run, n_t)
    return out


def post_onset_conflicts(x0, x1, faults, onset):
    """Identical post-onset rows by fault and by samples since onset."""
    same = (x1 == x0[None]).all(axis=3)            # (fault, run, sample)
    post = same[:, :, onset:]
    n_post = post.shape[2]
    # length of the identical stretch that starts right after onset, per (fault, run)
    first_diff = np.where(post.all(axis=2), n_post, np.argmin(post, axis=2))
    in_stretch = np.arange(n_post)[None, None, :] < first_diff[:, :, None]
    per_fault = []
    for i, f in enumerate(faults):
        per_fault.append({"fault": int(f), "post_onset_rows": int(post[i].size),
                          "identical_rows": int(post[i].sum()), "identical_share": float(post[i].mean()),
                          "stretch_median": float(np.median(first_diff[i])), "stretch_max": int(first_diff[i].max()),
                          "runs_with_stretch": int((first_diff[i] > 0).sum())})
    by_k = post.mean(axis=(0, 1))
    k_rows = [{"samples_since_onset": k + 1, "identical_share": float(by_k[k])}
              for k in range(n_post) if by_k[k] > 0]
    return {
        "share_post_onset_identical": float(post.mean()),
        "share_identical_rows_in_stretch_after_onset": float((post & in_stretch).sum() / max(post.sum(), 1)),
        "max_samples_since_onset_identical": int(max(r["samples_since_onset"] for r in k_rows)) if k_rows else 0,
        "per_fault": per_fault, "by_samples_since_onset": k_rows,
        "faults_with_identical_rows": int(sum(r["identical_rows"] > 0 for r in per_fault)),
    }


def fingerprint_binary_bound(dirpath: Path, free: str, fault: str) -> dict:
    """Sorted sweep over sets of identical inputs: the exact binary F1 bound for any
    deterministic function of one sample."""
    f0, f1 = pq.ParquetFile(dirpath / f"{free}.parquet"), pq.ParquetFile(dirpath / f"{fault}.parquet")
    variables = [c for c in f1.schema_arrow.names if c not in DESIGN]
    h = None
    for v in variables:
        col = np.concatenate([f0.read(columns=[v]).column(0).to_numpy(), f1.read(columns=[v]).column(0).to_numpy()])
        h = update_fingerprint(h, col)
    y = np.concatenate([f0.read(columns=["faultNumber"]).column(0).to_numpy(),
                        f1.read(columns=["faultNumber"]).column(0).to_numpy()]) > 0
    s = oracle_f1_sweep(y.astype(int), h)
    pos = y.mean()
    return {"binary_f1_bound_any_per_sample_function": s.best_f1, "precision": s.best_precision,
            "recall": s.best_recall, "flag_all_f1": float(2 * pos / (1 + pos)), "n_cells": s.n_levels}


def transient(x0, onset, n_t):
    """Early-versus-late classifier on the fault-free runs, out of fold by simulationRun."""
    n_run = x0.shape[0]
    X = x0.reshape(n_run * n_t, -1)
    sample = np.tile(np.arange(1, n_t + 1), n_run)
    run = np.repeat(np.arange(n_run), n_t)
    early = (sample <= onset).astype(int)
    score = np.empty(len(early))
    for a, b in GroupKFold(n_splits=5).split(X, early, run):
        m = LGBMClassifier(n_estimators=100, random_state=42, verbose=-1, n_jobs=-1).fit(X[a], early[a])
        score[b] = m.predict_proba(X[b])[:, 1]
    late = sample > onset
    first10 = sample <= 10
    return score.reshape(n_run, n_t), {
        "auc_early_vs_late": float(roc_auc_score(early, score)),
        "auc_first_10_vs_late": float(roc_auc_score(np.r_[np.ones(first10.sum()), np.zeros(late.sum())],
                                                     np.r_[score[first10], score[late]])),
    }


def transient_detector(score, onset, n_fault):
    """Flag every row in a faulty state (post onset) and a normal-state row when its
    early score is at least tau; tau is swept exactly. Normal-state rows are the
    fault-free rows and the pre-onset rows of the faulty runs, which are copies of
    fault-free rows and so carry the same score."""
    n_run, n_t = score.shape
    active = n_fault * n_run * (n_t - onset)
    copies_per_early_row = n_fault
    P = active + n_fault * n_run * onset
    s = score.ravel()
    is_early = np.tile(np.arange(1, n_t + 1) <= onset, n_run)
    order = np.argsort(-s, kind="mergesort")
    tp = active + copies_per_early_row * np.cumsum(is_early[order])
    flagged = active + np.cumsum(np.where(is_early[order], copies_per_early_row + 1, 1))
    f1 = 2 * tp / (flagged + P)
    best = int(np.argmax(f1))
    two_state = max(2 * active / (active + P), 2 * P / (n_fault * n_run * n_t + n_run * n_t + P))
    return {"binary_f1": float(max(f1[best], two_state)), "two_state_value": float(two_state),
            "normal_rows_flagged_share": float((best + 1) / len(s))}


def main(dirpath: str) -> dict:
    dirpath = Path(dirpath)
    out = {}
    conflict_rows = []
    for split, cfg in SPLITS.items():
        free, fault = cfg["files"]
        onset = cfg["onset"]
        d1 = design_frame(dirpath / f"{fault}.parquet")
        faults = np.sort(d1["faultNumber"].unique())
        n_run, n_t = d1["simulationRun"].nunique(), int(d1["sample"].max())
        variables = [c for c in pq.read_schema(dirpath / f"{fault}.parquet").names if c not in DESIGN]
        x0 = load_cube(dirpath / f"{free}.parquet", 1, n_run, n_t, variables)[0]
        x1 = load_cube(dirpath / f"{fault}.parquet", len(faults), n_run, n_t, variables)
        log(f"{split}: loaded")
        conf = post_onset_conflicts(x0, x1, faults, onset)
        for r in conf["per_fault"]:
            conflict_rows.append({"partition": split, **r})
        del x1
        fb = fingerprint_binary_bound(dirpath, free, fault)
        log(f"{split}: fingerprint bound {fb['binary_f1_bound_any_per_sample_function']:.4f}")
        score, auc = transient(x0, onset, n_t)
        det = transient_detector(score, onset, len(faults))
        log(f"{split}: transient AUC {auc['auc_early_vs_late']:.4f}, detector F1 {det['binary_f1']:.5f}")
        out[split] = {"onset": onset, "n_samples": n_t, "post_onset_conflicts": conf,
                      "fingerprint_binary_bound": fb, "transient": auc, "transient_detector": det}
    (ROOT / "results" / "tep_details.json").write_text(json.dumps(out, indent=1))
    pd.DataFrame(conflict_rows).to_csv(ROOT / "results" / "tep_post_onset_conflicts.csv", index=False)
    for split, r in out.items():
        c = r["post_onset_conflicts"]
        print(f"== {split}: post-onset identical {c['share_post_onset_identical']:.5f}, in the stretch after onset "
              f"{c['share_identical_rows_in_stretch_after_onset']:.4f}, latest {c['max_samples_since_onset_identical']} "
              f"samples after onset, faults with identical rows {c['faults_with_identical_rows']}")
        print(f"   fingerprint binary bound {r['fingerprint_binary_bound']}")
        print(f"   transient {r['transient']}, detector {r['transient_detector']}")
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
