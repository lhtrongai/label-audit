"""SKAB: bin width chosen inside each fold, and two controls for the elapsed-time rule.

Usage: python -I scripts/skab_nested_controls.py SKAB_DIR

1. Nested bin width. The elapsed-time rule bins elapsed seconds and flags the bins
   whose anomaly rate the oracle sweep picks on the training experiments. The width was
   fixed at 10 s; the sweep over 1-60 s in skab_published_predictions.py shows the range.
   Here, for every held-out experiment, the width is chosen on the other 33 alone: each
   candidate width is scored by the pooled F1 of a leave-one-experiment-out run of the
   rule inside those 33, the best width (smallest on ties) is refitted on the 33 and
   applied to the held-out experiment. The pooled F1 of these predictions is the rule's
   score with no width chosen on the test experiment.
2. Controls under the same protocol (test rows, leave one experiment out, pooled F1):
   a. LightGBM on the eight sensors plus elapsed time;
   b. every scorer on the 29 experiments whose onset lies within 2 s of 600 s and on the
      5 others: the nine published prediction sets, the rule, the sensors-only classifier
      and the sensors-plus-time classifier.

Writes results/skab_nested_controls.json.
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from audit_skab import load  # noqa: E402
from skab_published_predictions import BIN_S, LEADERBOARD_FILES, clock_rule, f1, read_predictions  # noqa: E402
from skab_sensor_clock import SENSORS, loeo  # noqa: E402

WIDTHS = list(range(1, 61))
MARK_S, TOL_S = 600.0, 2.0
_SUB = None


def _init(sub):
    global _SUB
    _SUB = sub


def _outer(e):
    """Width chosen on every experiment but e, then the rule's predictions on e."""
    sub = _SUB
    inner = sub[sub["experiment"] != e].reset_index(drop=True)
    y_in = inner["anomaly"].to_numpy()
    scores = [f1(y_in, clock_rule(inner, w)) for w in WIDTHS]
    w = WIDTHS[int(np.argmax(scores))]
    # the rule refitted on all 33 with that width, applied to e: clock_rule with e held out
    pred = clock_rule(sub, w)[(sub["experiment"] == e).to_numpy()]
    return e, w, max(scores), pred


def main(skab: str) -> dict:
    skab = Path(skab)
    d = load(skab / "data")
    sub = d[d["test_part"]].reset_index(drop=True)
    y = sub["anomaly"].to_numpy().astype(int)
    exp = sub["experiment"].to_numpy()
    out = {"widths_s": [WIDTHS[0], WIDTHS[-1]]}

    # 1. nested width
    nested = np.zeros(len(sub), dtype=int)
    chosen = {}
    with ProcessPoolExecutor(max_workers=2, initializer=_init, initargs=(sub,)) as ex:
        for e, w, inner_f1, pred in ex.map(_outer, list(np.unique(exp))):
            nested[exp == e] = pred
            chosen[str(e)] = {"width_s": int(w), "inner_pooled_f1": float(inner_f1)}
            print(f"{e}: width {w} s, inner F1 {inner_f1:.4f}", flush=True)
    fixed = clock_rule(sub, BIN_S)
    widths = pd.Series({k: v["width_s"] for k, v in chosen.items()})
    sweep = pd.read_csv(ROOT / "results" / "skab_bin_width_sweep.csv")
    out["nested"] = {"pooled_f1": f1(y, nested), "fixed_10s_pooled_f1": f1(y, fixed),
                     "sweep_min_f1": float(sweep.pooled_f1.min()), "sweep_max_f1": float(sweep.pooled_f1.max()),
                     "chosen_width_counts": {int(k): int(v) for k, v in widths.value_counts().sort_index().items()},
                     "chosen_width_min": int(widths.min()), "chosen_width_max": int(widths.max()),
                     "per_experiment": chosen}

    # 2a. sensors plus elapsed time
    Xs = sub[SENSORS].to_numpy()
    Xst = np.column_stack([Xs, sub["elapsed_s"].to_numpy()])
    sens = (loeo(Xs, y, exp, "clf") >= 0.5).astype(int)
    sens_time = (loeo(Xst, y, exp, "clf") >= 0.5).astype(int)
    out["sensors_pooled_f1"] = f1(y, sens)
    out["sensors_plus_time_pooled_f1"] = f1(y, sens_time)

    # 2b. on-schedule against off-schedule experiments
    onset = d[d["anomaly"] == 1].groupby("experiment")["elapsed_s"].min()
    on = set(onset.index[(onset - MARK_S).abs() <= TOL_S])
    on_rows = np.isin(exp, list(on))
    preds = {"elapsed_time_rule_nested": nested, "elapsed_time_rule_10s": fixed,
             "sensors_only": sens, "sensors_plus_time": sens_time}
    stamps = {e: pd.Index(sub.loc[exp == e, "datetime"]) for e in np.unique(exp)}
    for k, fname in LEADERBOARD_FILES.items():
        if not fname:
            continue
        col = pd.Series(np.nan, index=sub.index)
        for s in read_predictions(skab / "results" / f"results-{fname}.pkl"):
            e = [k2 for k2, idx in stamps.items() if s.index.isin(idx).all()][0]
            rows = sub.index[(exp == e) & sub["datetime"].isin(s.index).to_numpy()]
            col.loc[rows] = s.reindex(sub.loc[rows, "datetime"]).to_numpy()
        preds[k] = col.to_numpy()
    common = np.logical_and.reduce([~np.isnan(np.asarray(p, dtype=float)) for p in preds.values()])
    groups = {}
    for name, p in preds.items():
        p = np.asarray(p, dtype=float)
        groups[name] = {g: f1(y[m & common], p[m & common].astype(int))
                        for g, m in (("on_schedule", on_rows), ("off_schedule", ~on_rows), ("all", np.ones_like(on_rows)))}
    out["by_schedule"] = {"on_schedule_experiments": int(len(on)), "off_schedule_experiments": int(len(set(exp)) - len(on)),
                          "off_schedule_names": sorted(set(map(str, exp)) - set(map(str, on))),
                          "common_rows_on": int((on_rows & common).sum()), "common_rows_off": int((~on_rows & common).sum()),
                          "pooled_f1": groups}
    (ROOT / "results" / "skab_nested_controls.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    r = main(sys.argv[1])
    print(json.dumps({k: r[k] for k in ("sensors_pooled_f1", "sensors_plus_time_pooled_f1")}))
    print(json.dumps({k: v for k, v in r["nested"].items() if k != "per_experiment"}))
    print(json.dumps(r["by_schedule"], indent=1))
