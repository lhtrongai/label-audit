"""SKAB: a rule read off the documented schedule, and paired intervals for the rules.

Usage: python -I scripts/skab_schedule_rule.py SKAB_DIR

1. Documented-schedule rule. The schedule of every fault experiment is documented as
   10 minutes of normal operation, a 1-minute transition into the anomaly, 5 minutes of
   steady anomaly, a 1-minute recovery and about 3 minutes of normal operation, with the
   transitions labelled anomalous (Zhevnenko et al. 2026). Read off that text alone, the
   anomalous span runs from minute 10 to minute 17 of every recording. The rule flags the
   rows with 600 s <= elapsed time < 1020 s: it uses no label and no sensor, and nothing
   is fitted. It is scored with the leaderboard's protocol (test rows, pooled point-wise
   F1) and on the common rows that every published prediction set covers.
2. The headline elapsed-time rule (bin width chosen inside each fold): its predictions
   are rebuilt from the widths recorded in results/skab_nested_controls.json, and its
   paired comparison with flagging every row is computed as in skab_paired_test.py
   (per-experiment F1, corrected resampled t-test over the 34 leave-one-experiment-out
   resamples, Wilcoxon signed-rank, bootstrap of the pooled F1 over experiments).
3. Rule minus the best tuned sensor classifier: the difference of pooled F1 on the same
   test rows, with a 95 % bootstrap interval that resamples whole experiments (10,000
   draws). The classifier's predictions come from scripts/skab_supervised_tuned.py
   (results/skab_supervised_tuned_pred_sensors_windowed_RandomForest.csv).

Writes results/skab_schedule_rule.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from audit_skab import load  # noqa: E402
from skab_published_predictions import LEADERBOARD_FILES, clock_rule, f1, read_predictions  # noqa: E402
from robotic_iot.paired_tests import corrected_t  # noqa: E402

SCHEDULE_S = (600.0, 1020.0)   # minute 10 to minute 17 of the documented schedule
N_BOOT = 10_000
TUNED = "skab_supervised_tuned_pred_sensors_windowed_RandomForest.csv"


def pooled_boot(y, preds: dict, exp, rng_seed=0):
    """Bootstrap of the pooled F1 by experiment; returns an array (N_BOOT,) for each prediction set."""
    exps = np.unique(exp)
    idx = {e: np.flatnonzero(exp == e) for e in exps}
    stats_ = {k: (np.array([(p[idx[e]] & y[idx[e]]).sum() for e in exps]),
                  np.array([p[idx[e]].sum() for e in exps])) for k, p in preds.items()}
    pos = np.array([y[idx[e]].sum() for e in exps])
    draw = np.random.default_rng(rng_seed).integers(0, len(exps), size=(N_BOOT, len(exps)))
    return {k: 2 * tp[draw].sum(1) / (fl[draw].sum(1) + pos[draw].sum(1)) for k, (tp, fl) in stats_.items()}


def main(skab: str) -> dict:
    skab = Path(skab)
    d = load(skab / "data")
    sub = d[d["test_part"]].reset_index(drop=True)
    y = sub["anomaly"].to_numpy().astype(int)
    exp = sub["experiment"].to_numpy()
    el = sub["elapsed_s"].to_numpy()
    out = {"schedule_window_s": list(SCHEDULE_S), "test_rows": int(len(sub)), "experiments": int(len(np.unique(exp)))}

    # 1. rule read off the documented schedule
    sched = ((el >= SCHEDULE_S[0]) & (el < SCHEDULE_S[1])).astype(int)
    out["schedule_rule_pooled_f1"] = f1(y, sched)
    out["flag_every_row_pooled_f1"] = f1(y, np.ones_like(y))
    stamps = {e: pd.Index(sub.loc[exp == e, "datetime"]) for e in np.unique(exp)}
    cols = []
    for name in (v for v in LEADERBOARD_FILES.values() if v):
        col = pd.Series(np.nan, index=sub.index)
        for s in read_predictions(skab / "results" / f"results-{name}.pkl"):
            e = [k for k, ix in stamps.items() if s.index.isin(ix).all()][0]
            rows = sub.index[(exp == e) & sub["datetime"].isin(s.index).to_numpy()]
            col.loc[rows] = s.reindex(sub.loc[rows, "datetime"]).to_numpy()
        cols.append(col.notna().to_numpy())
    common = np.logical_and.reduce(cols)
    out["common_rows"] = int(common.sum())
    out["schedule_rule_common_rows_f1"] = f1(y[common], sched[common])

    # 2. main elapsed-time rule (width chosen inside each fold), reusing the recorded widths
    widths = {k: v["width_s"] for k, v in
              json.loads((ROOT / "results" / "skab_nested_controls.json").read_text())["nested"]["per_experiment"].items()}
    nested = np.zeros_like(y)
    for w in sorted(set(widths.values())):
        p = clock_rule(sub, w)
        for e, we in widths.items():
            if we == w:
                nested[exp == e] = p[exp == e]
    out["nested_rule_pooled_f1"] = f1(y, nested)
    rows = []
    for e in np.unique(exp):
        te = exp == e
        rows.append({"experiment": str(e), "n_train": int((~te).sum()), "n_test": int(te.sum()),
                     "f1_rule": f1(y[te], nested[te]), "f1_flag_all": f1(y[te], np.ones(te.sum(), dtype=int))})
    diff = np.array([r["f1_rule"] - r["f1_flag_all"] for r in rows])
    t = corrected_t(diff, [r["n_train"] for r in rows], [r["n_test"] for r in rows])
    out["nested_vs_flag_all"] = {**{k: float(v) for k, v in t.items()},
                                 "wilcoxon_p": float(stats.wilcoxon(diff).pvalue),
                                 "experiments_rule_better": int((diff > 0).sum())}

    # 3. rule minus the best sensor classifier, bootstrap by experiment
    tuned = pd.read_csv(ROOT / "results" / TUNED)
    key = sub[["experiment", "row_in_file"]].astype({"experiment": str})
    tuned = key.merge(tuned.astype({"experiment": str}), on=["experiment", "row_in_file"], how="left")
    assert tuned["pred"].notna().all()
    sens = tuned["pred"].to_numpy().astype(int)
    out["tuned_sensors_pooled_f1"] = f1(y, sens)
    b = pooled_boot(y, {"nested": nested, "schedule": sched, "sensors": sens, "flag_all": np.ones_like(y)}, exp)
    for name in ("nested", "schedule"):
        g = b[name] - b["sensors"]
        out[f"{name}_minus_sensors"] = {"diff": f1(y, nested if name == "nested" else sched) - out["tuned_sensors_pooled_f1"],
                                        "boot_low": float(np.quantile(g, 0.025)), "boot_high": float(np.quantile(g, 0.975)),
                                        "boot_share_le_0": float((g <= 0).mean())}
    out["nested_pooled_f1_boot"] = [float(np.quantile(b["nested"], 0.025)), float(np.quantile(b["nested"], 0.975))]
    out["schedule_pooled_f1_boot"] = [float(np.quantile(b["schedule"], 0.025)), float(np.quantile(b["schedule"], 0.975))]
    out["n_boot"] = N_BOOT
    (ROOT / "results" / "skab_schedule_rule.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    print(json.dumps(main(sys.argv[1]), indent=1))
