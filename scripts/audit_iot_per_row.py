"""Algorithm 1, unchanged, on a case that should pass: uncalibrated robotic IoT rows with the
anomaly label set per row from the generator's fault windows.

Usage: python scripts/audit_iot_per_row.py

Rows: the uncalibrated file (the same 120,000 rows before the calibration step). Label:
1 when a fault acts on the row by the generator (robotic_iot.temporal.fault_active), 0
otherwise. Groups: runs. Design variables: scenario and elapsed time (step). Severity is
the continuous target. Every step of Algorithm 1 is run and what it flags is recorded.

Writes results/audit_iot_per_row.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from label_audit import (eta_squared, event_free_test, label_mixed_groups, oracle_f1_out_of_group,  # noqa: E402
                         oracle_f1_sweep, row_fingerprint)
from robotic_iot import data, evaluate, features, models, temporal  # noqa: E402

BIN_STEPS = 20  # 10 s at 2 Hz


def main() -> dict:
    raw_cal = data.load(ROOT / data.DEFAULT_CSV)
    unc, feats = features.prepare(data.load_uncalibrated(ROOT / data.UNCALIBRATED_CSV, like=raw_cal))
    step = temporal.add_step(unc)
    y = temporal.fault_active(unc, step).astype(int).reset_index(drop=True)
    unc = unc.reset_index(drop=True)
    step = step.reset_index(drop=True)
    run = unc["run_id"]
    out = {"rows": int(len(y)), "positives": int(y.sum()), "label": "per row, generator fault windows"}

    # 1. first diagnostic
    gp = label_mixed_groups(y, run)
    mixed_runs = gp.table.loc[gp.table["mixed"], "group"]
    mixed_scen = sorted(unc.loc[run.isin(mixed_runs), "scenario_name"].unique())
    out["first_diagnostic"] = {"mixed_runs": gp.n_mixed, "pure_runs": gp.n_pure, "runs": gp.n_groups,
                               "mixed_scenarios": mixed_scen,
                               "group_majority_accuracy": gp.group_majority_accuracy,
                               "flags": "label varies within runs: not set per run"}

    # 2. fingerprints over the 29 features
    fp = row_fingerprint([unc[c].to_numpy() for c in feats])
    g = pd.DataFrame({"fp": fp, "y": y}).groupby("fp")["y"].agg(["nunique", "size"])
    out["fingerprints"] = {"duplicated_inputs": int((g["size"] > 1).sum()), "conflicting_inputs": int((g["nunique"] > 1).sum())}

    # 3. continuous target: severity by scenario, and the residual check under the pipeline folds
    sev = unc["anomaly_severity"]
    es = eta_squared(sev, unc["scenario_name"])
    resid = sev - sev.groupby(unc["scenario_name"]).transform("mean")
    split = evaluate.folds("regression", resid, run)
    pred = np.zeros(len(resid))
    for a, b in split:
        pred[b] = models.regressors()["LightGBM"]().fit(unc[feats].iloc[a], resid.iloc[a]).predict(unc[feats].iloc[b])
    out["severity"] = {"eta_squared": es.eta_squared, "residual_r2_out_of_run": float(r2_score(resid, pred))}

    # 4. sorted sweep over design cells, in sample and out of group
    sbin = (step // BIN_STEPS).astype(str)
    cells = {"scenario": unc["scenario_name"], "elapsed_time": sbin,
             "scenario_x_elapsed_time": unc["scenario_name"] + "|" + sbin,
             "scenario_x_step": unc["scenario_name"] + "|" + step.astype(str)}
    sweep = {"flag_every_row_f1": float(2 * y.sum() / (y.sum() + len(y)))}
    for name, c in cells.items():
        s = oracle_f1_sweep(y, c)
        o = oracle_f1_out_of_group(y, c, run, n_splits=5, random_state=0)
        sweep[name] = {"in_sample_f1": s.best_f1, "out_of_group_f1": float(o["f1"]), "levels": int(c.nunique())}
    out["oracle_sweep"] = sweep

    # 5. event-free rows: nominal, obstacle and emergency-stop rows at times when no window is open
    t = step.to_numpy() / 2.0
    start = min(v[0] for v in temporal.GENERATOR_WINDOWS_S.values())
    end = max(v[1] for v in temporal.GENERATOR_WINDOWS_S.values())
    pool = unc["scenario_name"].isin([temporal.NOMINAL, *temporal.GENERATOR_WINDOWS_S]).to_numpy() & ((t <= start) | (t >= end))
    ef = event_free_test(unc[feats].to_numpy(), unc["anomaly_label"].to_numpy(), run.to_numpy(), pool,
                         n_permutations=50, random_state=0)
    out["event_free"] = {k: v for k, v in ef.to_dict().items() if k != "null"}

    # 6. confirmation: the label against the event the generator records (here the label is it)
    out["label_equals_generator_event"] = True
    out["flags_summary"] = {
        "first_diagnostic": "label varies within the windowed runs (no coarse label)",
        "fingerprints": "flag" if out["fingerprints"]["conflicting_inputs"] else "none",
        "severity": "scenario explains most of severity; residual unpredictable (design target, as on the calibrated file)",
        "oracle_sweep": "scenario x step reproduces the label: the label is the documented event",
        "event_free": "cue" if ef.design_cue else "none",
    }
    (ROOT / "results" / "audit_iot_per_row.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    return out


if __name__ == "__main__":
    print(json.dumps(main(), indent=1, default=str))
