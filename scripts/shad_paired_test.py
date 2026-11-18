"""SHAD: paired tests of the cue rules against flagging every row.

Usage: python -I scripts/shad_paired_test.py SHAD_REPOSITORY_FOLDER

scripts/audit_shad.py scores three rules out of group on the failure series (elapsed time
in 10-minute bins, scenario, and both together): each rule flags the cells chosen by the
sorted sweep on the other series and is scored on the held-out ones. Section 3 of the
paper counts a cue as confirmed only when a paired test over held-out groups against
flagging every row rejects at level 0.05. This script runs that test.

- Folds: five-fold cross-validation grouped by series, as in audit_shad.py (repetition 0
  uses its seed, so its pooled F1 values are the ones the paper reports), repeated with
  ten seeds: 50 resamples.
- Test: corrected resampled t-test (Nadeau and Bengio 2003) on the per-fold difference
  of pooled F1 (rule minus flag-all on the same held-out rows), n_test / n_train from
  the row counts; Holm's correction over the three rules.
- Effect: the pooled F1 gain of repetition 0 with a 95 % bootstrap interval that resamples
  whole series (10,000 draws). Per-series F1 is not tested: a rule that flags whole
  series ties with flagging every row on each flagged series and scores 0 on the others,
  so per-series differences do not decompose the pooled score.
- Where the gain comes from (repetition 0): the number of series on which the rule's F1
  is above, equal to or below that of flagging every row on the same series. A rule that
  flags whole series can only tie or lose there, so a pooled gain without per-series
  gains comes from which series are flagged, not from when failures start.

Writes results/shad_paired_test.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from audit_shad import BIN_MIN, read_series  # noqa: E402
from label_audit import oracle_f1_sweep  # noqa: E402
from robotic_iot.paired_tests import corrected_t, holm  # noqa: E402

N_SPLITS = 5
N_REPEATS = 10
N_BOOT = 10_000
ALPHA = 0.05


def f1(y, p) -> float:
    tp = int((y & p).sum())
    d = int(y.sum() + p.sum())
    return 2 * tp / d if d else 0.0


def load_failure_series(repo: Path) -> pd.DataFrame:
    frames = []
    for f in sorted((repo / "Dataset").glob("*/*.csv")):
        if f.parent.name == "Nominal":
            continue
        d = read_series(f)[["elapsed_min", "label"]]
        d["series"], d["scenario"] = f.stem, f.parent.name
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def cells(test: pd.DataFrame) -> dict[str, pd.Series]:
    t = (test["elapsed_min"] // BIN_MIN).astype(str)
    return {"elapsed_time": t, "scenario": test["scenario"], "scenario_x_elapsed_time": test["scenario"] + "|" + t}


def out_of_group(y: np.ndarray, cell: pd.Series, groups: np.ndarray, seed: int):
    """Same folds as label_audit.oracle_f1_out_of_group; returns the predictions and the score of each fold."""
    kf = GroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    pred = np.zeros(len(y), dtype=int)
    folds = []
    for k, (tr, te) in enumerate(kf.split(np.zeros(len(y)), y, groups)):
        flagged = oracle_f1_sweep(y[tr], cell.iloc[tr]).flagged_levels
        p = cell.iloc[te].isin(flagged).to_numpy().astype(int)
        pred[te] = p
        folds.append({"repeat": seed, "fold": k, "n_train": int(len(tr)), "n_test": int(len(te)),
                      "f1_rule": f1(y[te], p), "f1_flag_all": f1(y[te], np.ones(len(te), dtype=int))})
    return pred, folds


def main(repo: str) -> dict:
    test = load_failure_series(Path(repo))
    y = test["label"].to_numpy().astype(int)
    g = test["series"].to_numpy()
    series = np.unique(g)
    idx = {s: np.flatnonzero(g == s) for s in series}
    out = {"series": int(len(series)), "rows": int(len(test)), "n_splits": N_SPLITS, "n_repeats": N_REPEATS,
           "n_boot": N_BOOT, "alpha": ALPHA, "flag_all_f1": f1(y, np.ones_like(y)), "rules": {}}
    rng = np.random.default_rng(0)
    boot = rng.integers(0, len(series), size=(N_BOOT, len(series)))
    # per-series counts for flag-all, shared by every rule
    pos = np.array([y[idx[s]].sum() for s in series])
    n = np.array([len(idx[s]) for s in series])
    for name, cell in cells(test).items():
        folds, pred0 = [], None
        for r in range(N_REPEATS):
            pred, f = out_of_group(y, cell, g, r)
            folds += f
            if r == 0:
                pred0 = pred
        fd = pd.DataFrame(folds)
        t = corrected_t(fd["f1_rule"] - fd["f1_flag_all"], fd["n_train"], fd["n_test"])
        # effect on the reported folds (repetition 0), bootstrap by series
        tp = np.array([(pred0[idx[s]] & y[idx[s]]).sum() for s in series])
        fl = np.array([pred0[idx[s]].sum() for s in series])
        pooled_rule = 2 * tp.sum() / (fl.sum() + pos.sum())
        pooled_all = 2 * pos.sum() / (n.sum() + pos.sum())
        b_rule = 2 * tp[boot].sum(1) / (fl[boot].sum(1) + pos[boot].sum(1))
        b_all = 2 * pos[boot].sum(1) / (n[boot].sum(1) + pos[boot].sum(1))
        gain = b_rule - b_all
        # F1 of each series, the rule against flag-all on the same series (repetition 0)
        f_rule_s = np.array([f1(y[idx[s]], pred0[idx[s]]) for s in series])
        f_all_s = np.array([f1(y[idx[s]], np.ones(len(idx[s]), dtype=int)) for s in series])
        out["rules"][name] = {
            "series_rule_better": int((f_rule_s > f_all_s).sum()), "series_rule_tied": int((f_rule_s == f_all_s).sum()),
            "series_rule_worse": int((f_rule_s < f_all_s).sum()),
            "pooled_f1_rule_repeat0": float(pooled_rule), "pooled_f1_flag_all": float(pooled_all),
            "gain_repeat0": float(pooled_rule - pooled_all),
            "gain_boot_low": float(np.quantile(gain, 0.025)), "gain_boot_high": float(np.quantile(gain, 0.975)),
            "gain_boot_share_le_0": float((gain <= 0).mean()),
            "corrected_t": {k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v)
                            for k, v in t.items()},
            "mean_fold_f1_rule": float(fd["f1_rule"].mean()), "mean_fold_f1_flag_all": float(fd["f1_flag_all"].mean()),
        }
    p_holm = holm(pd.Series({k: v["corrected_t"]["p"] for k, v in out["rules"].items()}))
    for k in out["rules"]:
        out["rules"][k]["p_holm"] = float(p_holm[k])
        out["rules"][k]["confirmed"] = bool(p_holm[k] < ALPHA and out["rules"][k]["corrected_t"]["mean_diff"] > 0)
    (ROOT / "results" / "shad_paired_test.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    print(json.dumps(main(sys.argv[1]), indent=1))
