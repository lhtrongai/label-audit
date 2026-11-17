"""Tennessee Eastman: the constructed detector, written out and reproduced from its description.

Usage: python -I scripts/tep_detector_spec.py PARQUET_DIR

Description (each partition separately):
  score   a LightGBM classifier (100 trees, random_state 42, other parameters default) is
          trained on the fault-free runs of the partition to tell samples
          TRANSIENT_FIRST+1 .. onset from samples onset+1 .. n; five folds grouped by
          simulationRun (GroupKFold, no shuffling); every fault-free row, including the first
          TRANSIENT_FIRST samples, gets the out-of-fold probability of its own run's fold.
  rows    a row in a normal state is a fault-free row or a pre-onset row of a faulty run;
          a pre-onset faulty row is a bit-identical copy of the fault-free row with the same
          run and sample, so it carries that row's score.
  rule    flag every faulty row after onset; flag a normal-state row when its score is at
          least tau. One tau for all normal-state rows, before or after onset: the rule does
          not read the sample index.
  tau     chosen by an exact sweep on the scored partition itself (in sample), or, as a
          check, on half of the runs and applied to the other half.

Counting: a fault-free row at sample <= onset with score >= tau adds n_fault true
positives (its copies) and one false positive (itself); one after onset adds one false
positive. This script recomputes the score, applies the rule by direct counting (not
through tep_details.transient_detector), and compares with the committed value. It also
gives the value of the cell oracle that reads the sample index (flag every normal-state
row before onset and none after), which is what the cell description gives when the
cells, rather than the score, decide.

Writes results/tep_detector_spec.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from audit_tep import DESIGN, SPLITS, design_frame  # noqa: E402
from tep_details import TRANSIENT_FIRST, load_cube  # noqa: E402
from tep_startup import oof_auc  # noqa: E402


def f1_at(score, early, tau, n_fault, n_run, n_t, onset):
    flag = score >= tau
    active = n_fault * n_run * (n_t - onset)          # faulty rows after onset, all flagged
    P = n_fault * n_run * n_t                         # every faulty row is labelled faulty
    tp = active + n_fault * int((flag & early).sum())
    fp = int(flag.sum())
    fn = P - tp
    return 2 * tp / (2 * tp + fp + fn)


def best_tau(score, early, n_fault, n_run, n_t, onset):
    """Exact sweep: sort by score, flag the top j normal-state rows, ties kept together."""
    order = np.argsort(-score, kind="mergesort")
    s, e = score[order], early[order]
    last = np.r_[s[1:] != s[:-1], True]            # positions where a tie block ends
    active = n_fault * n_run * (n_t - onset)
    P = n_fault * n_run * n_t
    tp = active + n_fault * np.cumsum(e)
    fp = np.arange(1, len(s) + 1)
    f1 = np.where(last, 2 * tp / (2 * tp + fp + (P - tp)), -1)
    k = int(np.argmax(f1))
    none = 2 * active / (2 * active + (P - active))
    if none >= f1[k]:
        return float(np.inf), float(none)
    return float(s[k]), float(f1[k])


def main(dirpath: str) -> dict:
    dirpath = Path(dirpath)
    committed = json.loads((ROOT / "results" / "tep_startup.json").read_text())
    out = {"first_samples_left_out": TRANSIENT_FIRST}
    for split, cfg in SPLITS.items():
        free, fault = cfg["files"]
        onset = cfg["onset"]
        d1 = design_frame(dirpath / f"{fault}.parquet")
        n_fault = d1["faultNumber"].nunique()
        n_run, n_t = d1["simulationRun"].nunique(), int(d1["sample"].max())
        variables = [c for c in pq.read_schema(dirpath / f"{free}.parquet").names if c not in DESIGN]
        X = load_cube(dirpath / f"{free}.parquet", 1, n_run, n_t, variables)[0].reshape(n_run * n_t, -1)
        sample = np.tile(np.arange(1, n_t + 1), n_run)
        run = np.repeat(np.arange(n_run), n_t)
        keep = sample > TRANSIENT_FIRST
        y = ((sample > TRANSIENT_FIRST) & (sample <= onset)).astype(int)
        auc, score = oof_auc(X, y, run, keep)
        early = sample <= onset
        tau, f1_in = best_tau(score, early, n_fault, n_run, n_t, onset)
        flag_all = f1_at(score, early, -np.inf, n_fault, n_run, n_t, onset)
        # tau chosen on half the runs, applied to the other half (both ways), pooled counts
        rng = np.random.default_rng(0)
        half = rng.permutation(n_run) < n_run // 2
        tp = fp = 0
        for side in (half, ~half):
            pick = np.isin(run, np.flatnonzero(side))
            t_other, _ = best_tau(score[~pick], early[~pick], n_fault, n_run - side.sum(), n_t, onset)
            flag = (score >= t_other) & pick
            tp += n_fault * int((flag & early).sum())
            fp += int(flag.sum())
        active = n_fault * n_run * (n_t - onset)
        P = n_fault * n_run * n_t
        tp += active
        f1_half = 2 * tp / (2 * tp + fp + (P - tp))
        oracle = f1_at(early.astype(float), early, 1.0, n_fault, n_run, n_t, onset)
        out[split] = {"auc": auc, "tau": tau, "f1_tau_in_sample": f1_in, "f1_flag_every_row": flag_all,
                      "f1_tau_from_other_half": f1_half, "f1_cell_oracle_with_sample_index": oracle,
                      "normal_rows_flagged_share": float((score >= tau).mean()),
                      "committed_f1": committed[split]["detector_with_this_score"]["binary_f1"],
                      "committed_auc": committed[split]["auc_after_startup_vs_after_onset"]}
        assert abs(f1_in - out[split]["committed_f1"]) < 1e-9 and abs(auc - out[split]["committed_auc"]) < 1e-9
        print(split, out[split], flush=True)
    (ROOT / "results" / "tep_detector_spec.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
