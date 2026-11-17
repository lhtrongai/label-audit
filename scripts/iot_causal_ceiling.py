"""Robotic IoT: anomaly F1 bounds on the uncalibrated rows, by information set.

Usage: python scripts/iot_causal_ceiling.py

On the uncalibrated file the generator draws the rows of obstacle_near and
emergency_stop outside their fault windows exactly like nominal rows, apart from the
integrated states (odometry x, y and yaw), which carry an in-window change forward. The
label is set per run. Which rows a model can tell apart depends on what it reads:

  row, no step, after-window rows separable  - one ambiguous cell: every nominal row and
                                               every row before a window
  row, no step, nothing outside a window     - one ambiguous cell: nominal rows and every
    separable                                  fault-free row of the two scenarios
  row and step, no history                   - one ambiguous cell per step: the nominal
                                               rows and the fault-free rows (before or
                                               after the window) at that step
  row, step and history (causal)             - one ambiguous cell per step: the nominal
                                               rows and the rows before the window at that
                                               step; after the window the history shows it

Every other row is assumed separable (a fault that acts is recognised). Within each
assumption the rows of one cell are exchangeable, so the oracle sweep over these cells is
the exact best F1 of any model with that information (the rows are the generator's, not a
sample of cells: every stream has the same layout).

It also fills the missing cell of the relabelling table: LightGBM on the 29 features plus
causal history features (and, separately, plus the step), on the uncalibrated rows with
the per-run label, under the pipeline folds.

The bounds assume that the rows before a window cannot be told from nominal rows at the
same step. The event-free-row test is run with the history features on those rows to
check it.

Writes results/iot_causal_ceiling.json.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from iot_provenance import load_both  # noqa: E402
from label_audit import event_free_test, oracle_f1_sweep  # noqa: E402
from robotic_iot import evaluate, models, temporal  # noqa: E402

WINDOWED = list(temporal.GENERATOR_WINDOWS_S)


def cells(df, step, active, *, use_step: bool, after_separable: bool) -> pd.Series:
    scen = df["scenario_name"].to_numpy()
    lo = df["scenario_name"].map({k: v[0] for k, v in temporal.GENERATOR_WINDOWS_S.items()}).to_numpy()
    t = step.to_numpy() / 2.0
    windowed = np.isin(scen, WINDOWED)
    before = windowed & ~active & (t <= lo)
    after = windowed & ~active & (t > lo)
    nominal = scen == temporal.NOMINAL
    ambiguous = nominal | before | (after & (not after_separable))
    c = scen.astype(object).copy()
    c[windowed & active] = c[windowed & active] + "|active"
    if after_separable:
        c[after] = c[after] + "|after"
    key = ("ambiguous|" + step.astype(str).to_numpy()) if use_step else np.full(len(c), "ambiguous", dtype=object)
    c[ambiguous] = key[ambiguous]
    c = pd.Series(c, index=df.index)
    return c


def main() -> dict:
    _, _, cal, unc, feats = load_both()
    step = temporal.add_step(unc)
    active = temporal.fault_active(unc, step).to_numpy().astype(bool)
    y = unc["anomaly_label"].to_numpy().astype(int)
    out = {"n_rows": int(len(y)), "positives": int(y.sum())}
    sets = {"row_no_step_after_separable": (False, True), "row_no_step_nothing_outside_separable": (False, False),
            "row_and_step_no_history": (True, False), "row_step_and_history": (True, True)}
    bounds = {}
    for name, (use_step, after_sep) in sets.items():
        c = cells(unc, step, active, use_step=use_step, after_separable=after_sep)
        s = oracle_f1_sweep(y, c)
        flagged = c.isin(s.flagged_levels) if hasattr(s, "flagged_levels") else None
        rec = {"f1": s.best_f1, "cells": int(c.nunique())}
        if flagged is not None:
            fl = flagged.to_numpy()
            rec.update(false_positives=int((fl & (y == 0)).sum()), false_negatives=int((~fl & (y == 1)).sum()))
        bounds[name] = rec
        print(name, rec, flush=True)
    out["bounds"] = bounds

    # history model on the uncalibrated per-run label (and per-row label), pipeline folds
    split = evaluate.folds("classification", unc["anomaly_label"], unc["run_id"])
    hist = temporal.history_features(unc, feats, expanding=True)
    X_sets = {"history": pd.concat([unc[feats], hist], axis=1),
              "history_and_step": pd.concat([unc[feats], hist, step.rename("step")], axis=1),
              "row_and_step": pd.concat([unc[feats], step.rename("step")], axis=1)}
    make = models.classifiers()["LightGBM"]
    nominal = (unc["scenario_name"] == temporal.NOMINAL).to_numpy()
    inactive = (~nominal) & (~active)
    res = {}
    for xname, X in X_sets.items():
        for lname, lab in (("per_run", unc["anomaly_label"]), ("per_row", pd.Series(active.astype(int), index=unc.index))):
            f1s, fp_nom, flag_inact = [], [], []
            pooled = np.zeros(len(lab), dtype=int)
            t0 = time.time()
            for a, b in split:
                m = make().fit(X.iloc[a], lab.iloc[a])
                p = m.predict(X.iloc[b])
                pooled[b] = p
                f1s.append(evaluate.classification_scores(lab.iloc[b], p, "binary")["F1"])
                fp_nom.append(float(p[nominal[b]].mean()))
                flag_inact.append(float(p[inactive[b]].mean()))
            yl = lab.to_numpy().astype(int)
            res[f"{xname}|{lname}"] = {"f1_mean": float(np.mean(f1s)), "f1_sd": float(np.std(f1s)),
                                       "f1_pooled": float(2 * (pooled & yl).sum() / (pooled.sum() + yl.sum())),
                                       "false_positives_pooled": int((pooled & (1 - yl)).sum()),
                                       "flagged_share_nominal": float(np.mean(fp_nom)),
                                       "flagged_share_inactive": float(np.mean(flag_inact)), "n_features": X.shape[1]}
            print(xname, lname, res[f"{xname}|{lname}"], f"{time.time() - t0:.0f}s", flush=True)
    out["lightgbm_uncalibrated"] = res

    # do the history features separate the rows before the windows from nominal rows at the
    # same times? (the bounds assume they cannot)
    t = step.to_numpy() / 2.0
    start = min(v[0] for v in temporal.GENERATOR_WINDOWS_S.values())
    pool = unc["scenario_name"].isin([temporal.NOMINAL, *WINDOWED]).to_numpy() & (t <= start)
    r = event_free_test(X_sets["history"].to_numpy(), y, unc["run_id"].to_numpy(), pool, n_permutations=50, random_state=0)
    out["event_free_history_before_windows"] = {k: v for k, v in r.to_dict().items() if k != "null"}
    print("event-free with history", r.auc, r.p_value, flush=True)
    (ROOT / "results" / "iot_causal_ceiling.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


if __name__ == "__main__":
    main()
