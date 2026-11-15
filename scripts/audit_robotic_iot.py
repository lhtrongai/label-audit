"""Audit of the pilot-real-calibrated robotic IoT benchmark (Zenodo 10.5281/zenodo.20346694).

Usage:
    python scripts/audit_robotic_iot.py PATH/TO/merged_dataset_pilot_real_calibrated_with_jetson.csv

Writes results/robotic_iot.json and checks the three numbers reported in the paper:
100 pure runs / 0 mixed for the per-run anomaly label, eta squared of severity by
scenario = 0.9774, oracle F1 for "severity > 0.7" by scenario = 0.8804.
"""

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from label_audit import (  # noqa: E402
    eta_squared,
    label_mixed_groups,
    oracle_f1_out_of_group,
    oracle_f1_sweep,
)

DANGER_THRESHOLD = 0.7  # severity above this is the "dangerous" binary target
EXPECTED = {"n_pure": 100, "n_mixed": 0, "eta_squared": 0.9774, "oracle_f1": 0.8804}


def main(csv_path: str) -> dict:
    cols = ["run_id", "scenario_name", "anomaly_label", "anomaly_severity"]
    df = pd.read_csv(csv_path, usecols=cols)

    purity = label_mixed_groups(df["anomaly_label"], df["run_id"])
    # the scenario is also constant within each run: the design unit is the run
    scen_per_run = label_mixed_groups(df["scenario_name"], df["run_id"])
    eta = eta_squared(df["anomaly_severity"], df["scenario_name"])
    danger = (df["anomaly_severity"] > DANGER_THRESHOLD).astype(int)
    oracle = oracle_f1_sweep(danger, df["scenario_name"])
    oracle_oog = oracle_f1_out_of_group(danger, df["scenario_name"], df["run_id"])
    # run-level oracle, for comparison: the run is a finer factor than the scenario
    oracle_run = oracle_f1_sweep(danger, df["run_id"])

    out = {
        "dataset": "robotic IoT, pilot-real-calibrated (Zenodo 10.5281/zenodo.20346694)",
        "file": Path(csv_path).name,
        "n_rows": int(len(df)),
        "n_runs": int(df["run_id"].nunique()),
        "per_run_anomaly_label_by_run": purity.to_dict(include_tables=False),
        "scenario_by_run": scen_per_run.to_dict(include_tables=False),
        "severity_eta_squared_by_scenario": eta.to_dict(),
        "danger_threshold": DANGER_THRESHOLD,
        "danger_oracle_by_scenario": oracle.to_dict(),
        "danger_oracle_by_scenario_out_of_run": oracle_oog,
        "danger_oracle_by_run_in_sample": oracle_run.to_dict(include_tables=False),
    }

    got = {
        "n_pure": purity.n_pure,
        "n_mixed": purity.n_mixed,
        "eta_squared": round(eta.eta_squared, 4),
        "oracle_f1": round(oracle.best_f1, 4),
    }
    out["check_against_paper"] = {k: {"paper": EXPECTED[k], "module": got[k],
                                      "match": EXPECTED[k] == got[k]} for k in EXPECTED}

    res = ROOT / "results"
    res.mkdir(exist_ok=True)
    (res / "robotic_iot.json").write_text(json.dumps(out, indent=2))

    print(f"rows {len(df)}, runs {out['n_runs']}")
    print(f"per-run anomaly label: {purity.n_pure} pure / {purity.n_mixed} mixed runs")
    print(f"scenario by run: {scen_per_run.n_pure} pure / {scen_per_run.n_mixed} mixed runs")
    print(f"eta squared (severity ~ scenario) = {eta.eta_squared:.6f}, "
          f"pooled within-scenario SD = {eta.pooled_within_sd:.4f}")
    print(f"oracle F1 (severity > {DANGER_THRESHOLD}, by scenario) = {oracle.best_f1:.6f} "
          f"at k = {oracle.best_k}: {', '.join(oracle.flagged_levels)}")
    print(oracle.curve[["k", "level_added", "tp", "fp", "fn", "precision", "recall", "f1"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"oracle F1 by scenario, chosen out of run (5 folds) = {oracle_oog['f1']:.4f}")
    print(f"oracle F1 by run (finer factor), in-sample: {oracle_run.best_f1:.4f}")
    for k, v in out["check_against_paper"].items():
        print(f"  {k:12s} paper {v['paper']}  module {v['module']}  "
              f"{'OK' if v['match'] else 'MISMATCH'}")
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    result = main(sys.argv[1])
    if not all(v["match"] for v in result["check_against_paper"].values()):
        sys.exit(1)
