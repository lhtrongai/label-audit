"""Robotic IoT: where the per-row labels come from, and how the data rule depends on its threshold.

Usage: python scripts/iot_activity_rule.py

The per-row labels of the relabelling (Table of the provenance section) and the share of
fault rows on which no fault acts come from robotic_iot.temporal.fault_active, which
reads the generator's windows (obstacle_near 90-210 s, emergency_stop 135-185 s, open
intervals, 2 Hz) and nothing in the data. This script checks that count against the
arithmetic of the windows, then runs the data rule (robotic_iot.temporal.onset_profile:
a step is active when the fault's signature channel departs from the other synthetic
scenarios by more than z pooled standard errors) for z = 3 .. 10 and reports, for every
fault, the active steps it finds and whether they match the generator's windows.

It also counts, per scenario, the danger rows behind the within-scenario AUCs of
iot_danger.py and the runs that hold them.

Writes results/iot_activity_rule.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from iot_generator_audit import window_rows  # noqa: E402
from robotic_iot import data, features, temporal  # noqa: E402

THRESHOLDS = list(range(3, 11))


def main() -> dict:
    df, _ = features.prepare(data.load(ROOT / data.DEFAULT_CSV))
    step = temporal.add_step(df)
    active = temporal.fault_active(df, step).to_numpy()
    fault = (df["scenario_name"] != temporal.NOMINAL).to_numpy()
    streams = df.groupby(temporal.STREAM).ngroups // df["scenario_name"].nunique()
    gen = {s: window_rows(*w) for s, w in temporal.GENERATOR_WINDOWS_S.items()}
    expected_inactive = streams * sum(g["before"] + g["after"] for g in gen.values())
    out = {"label_source": "robotic_iot.temporal.fault_active (generator windows)",
           "streams_per_scenario": int(streams),
           "inactive_fault_rows": int((fault & (active == 0)).sum()),
           "inactive_fault_rows_from_windows": int(expected_inactive),
           "fault_rows": int(fault.sum()),
           "generator_active_steps": {s: {"first": g["before"], "last": g["before"] + g["inside"] - 1, "n": g["inside"]}
                                      for s, g in gen.items()}}
    assert out["inactive_fault_rows"] == expected_inactive

    by_z = {}
    for z in THRESHOLDS:
        prof = temporal.onset_profile(df, z=float(z)).set_index("scenario")
        rows = {}
        for scen, r in prof.iterrows():
            first = None if r.first_active_step is None or np.isnan(r.first_active_step) else int(r.first_active_step)
            last = None if r.last_active_step is None or np.isnan(r.last_active_step) else int(r.last_active_step)
            entry = {"first": first, "last": last, "n_active": int(r.n_active_steps), "share": float(r.active_share)}
            if scen in gen:
                g = out["generator_active_steps"][scen]
                entry["matches_generator"] = bool(first == g["first"] and last == g["last"] and entry["n_active"] == g["n"])
            else:
                entry["matches_generator"] = bool(entry["n_active"] == 600)  # the generator acts over the whole run
            rows[scen] = entry
        by_z[str(z)] = rows
    out["data_rule_by_threshold"] = by_z
    out["windowed_match_every_threshold"] = all(by_z[str(z)][s]["matches_generator"] for z in THRESHOLDS for s in gen)
    out["whole_run_match_every_threshold"] = {s: all(by_z[str(z)][s]["matches_generator"] for z in THRESHOLDS)
                                              for s in by_z[str(THRESHOLDS[0])] if s not in gen}
    dg = df.groupby("scenario_name").apply(lambda g: {"rows": int(len(g)), "danger_rows": int(g["severity_high"].sum()),
                                                      "runs_with_danger": int(g.loc[g["severity_high"] == 1, "run_id"].nunique()),
                                                      "runs": int(g["run_id"].nunique())}, include_groups=False)
    out["danger_rows_by_scenario"] = dg.to_dict()
    (ROOT / "results" / "iot_activity_rule.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


if __name__ == "__main__":
    r = main()
    print({k: r[k] for k in ("inactive_fault_rows", "inactive_fault_rows_from_windows", "windowed_match_every_threshold",
                             "whole_run_match_every_threshold")})
    for z, rows in r["data_rule_by_threshold"].items():
        print(z, {s: (v["first"], v["last"], v["n_active"]) for s, v in rows.items()})
