"""Which robotic IoT ceilings are exact by construction, read from the released generator.

The generator script is read as text and never executed. The script records:

1. the line that draws the per-row severity and the line that sets the anomaly label;
2. that the function drawing the features (make_arrays) never sees the severity draw nor
   the scenario's default severity, so a fault's effect is a fixed constant per scenario,
   not scaled by either;
3. the fault windows and the number of rows of each fault run that no fault acts on,
   split into rows before the window and rows after it;
4. that the calibration step maps features only, never the severity column;
5. the exact upper bounds that follow, with the condition under which each is reached;
6. a verbatim excerpt of the lines behind each claim the paper makes from the scripts,
   with their line numbers, for the appendix.

Usage: python -I scripts/iot_generator_audit.py <extracted archive folder> [<Zenodo record JSON>]

The optional second argument is the record metadata saved from the Zenodo API
(https://zenodo.org/api/records/20346694); its version, DOI and file checksum are copied
into the output so that the excerpt names the release it quotes.
"""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GENERATOR = "scripts/generate_synthetic_robotic_iot_dataset_full.py"
CALIBRATION = "ros/calibration/calibrate_synthetic_with_real.py"
SAMPLE_HZ, DURATION_S, RUNS, ROBOTS = 2, 300, 10, 2


def find(lines: list[str], pattern: str) -> list[int]:
    return [i + 1 for i, s in enumerate(lines) if re.search(pattern, s)]


def function_body(src: str, name: str) -> tuple[int, int, str]:
    tree = ast.parse(src)
    node = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)
    body = "\n".join(src.splitlines()[node.lineno - 1:node.end_lineno])
    return node.lineno, node.end_lineno, body


def window_rows(lo: float, hi: float) -> dict:
    """Rows of one run (t = k / SAMPLE_HZ) before, inside and after the open window (lo, hi)."""
    t = [k / SAMPLE_HZ for k in range(DURATION_S * SAMPLE_HZ)]
    return {"before": sum(x <= lo for x in t), "inside": sum(lo < x < hi for x in t),
            "after": sum(x >= hi for x in t)}


def f1(tp: float, fp: float, fn: float) -> float:
    return 2 * tp / (2 * tp + fp + fn)


def main(archive: str) -> dict:
    archive = Path(archive)
    gen = (archive / GENERATOR).read_text()
    lines = gen.splitlines()
    out: dict = {"generator": GENERATOR}

    sev = find(lines, r"'anomaly_severity':np\.round\(np\.clip\(scenario_desc\[s\]\[1\]\+rng\.normal")
    assert len(sev) == 1
    m = re.search(r"'anomaly_severity':(np\.round\(np\.clip\(scenario_desc\[s\]\[1\]\+rng\.normal\([^)]*\),0,1\),3\))",
                  lines[sev[0] - 1])
    lab = re.search(r"'anomaly_label':(int\(s!='normal_navigation'\))", lines[sev[0] - 1])
    out["severity_draw"] = {"line": sev[0], "code": m.group(1)}
    out["anomaly_label"] = {"line": sev[0], "code": lab.group(1)}
    noise_sd = float(re.search(r"rng\.normal\(0,([0-9.]+),n_per_run\)", m.group(1)).group(1))

    lo, hi, body = function_body(gen, "make_arrays")
    out["make_arrays_lines"] = [lo, hi]
    out["make_arrays_reads_severity"] = bool(re.search(r"severity|scenario_desc", body))
    assert not out["make_arrays_reads_severity"]
    # the feature function is called with the scenario name and the row count only
    call = find(lines, r"a=make_arrays\(")
    out["make_arrays_call"] = {"line": call[0], "code": re.search(r"a=make_arrays\([^)]*\)", lines[call[0] - 1]).group(0)}
    # the severity draw happens after the features of the same robot stream are drawn
    assert call[0] < sev[0]

    defaults = dict(re.findall(r"'(\w+)':\('[^']*',([0-9.]+)\)", "\n".join(lines[:40])))
    out["default_severity"] = {k: float(v) for k, v in defaults.items()}

    windows = {}
    for scen in ("obstacle_near", "emergency_stop"):
        ln = find(lines, rf"(if|elif) name=='{scen}':")[0] + 1
        w = re.search(r"e=\(t>([0-9.]+)\)&\(t<([0-9.]+)\)", lines[ln - 1])
        a, b = float(w.group(1)), float(w.group(2))
        windows[scen] = {"line": ln, "code": w.group(0), "window_s": [a, b], "rows_per_run": window_rows(a, b)}
    out["fault_windows"] = windows
    # every other fault branch changes its features over the whole run
    branches = [b for b in find(lines, r"(if|elif) name=='") if lo <= b <= hi]
    out["whole_run_fault_branches"] = [{"line": b, "scenario": re.search(r"name=='(\w+)'", lines[b - 1]).group(1)}
                                       for b in branches
                                       if re.search(r"name=='(\w+)'", lines[b - 1]).group(1) not in windows]
    # integrated states carry an in-window change into the rows after the window
    out["integrated_states"] = {"line": find(lines, r"yaw=np\.cumsum")[0],
                                "code": "yaw=np.cumsum(...); x=np.cumsum(odom*np.cos(yaw)/sample_hz); y=np.cumsum(odom*np.sin(yaw)/sample_hz)"}

    cal = (archive / CALIBRATION).read_text()
    cols = ast.literal_eval(re.search(r"CALIBRATION_COLUMNS = (\[[^\]]*\])", cal, flags=re.S).group(1))
    out["calibration"] = {"file": CALIBRATION, "maps_columns": len(cols),
                          "maps_severity_or_label": any("severity" in c or "label" in c for c in cols),
                          "group_by_default": re.search(r'"--group-by", default="(\w+)"', cal).group(1)}
    assert not out["calibration"]["maps_severity_or_label"]

    # exact bounds for the run-level anomaly label on the uncalibrated generator, per unit
    # of one run index and one robot (every scenario has the same number of runs and robots)
    n = DURATION_S * SAMPLE_HZ
    fault_runs = len(defaults) - 1
    pre = sum(w["rows_per_run"]["before"] for w in windows.values())
    off = sum(w["rows_per_run"]["before"] + w["rows_per_run"]["after"] for w in windows.values())
    tp_all = fault_runs * n
    out["anomaly_bounds_uncalibrated"] = {
        "flag_every_row": f1(tp_all, n, 0),
        # rows before the window are drawn exactly like nominal rows: the best any detector
        # can do is flag them all or none, every other row being told apart perfectly
        "before_window_rows_exchangeable": {"rows_per_unit": pre, "nominal_rows_per_unit": n,
                                            "f1_flag_them": f1(tp_all, n, 0), "f1_leave_them": f1(tp_all - pre, 0, pre)},
        # if the rows after the window could not be told apart either (they can: odometry
        # position and yaw integrate the in-window change)
        "all_fault_free_rows_exchangeable": {"rows_per_unit": off,
                                             "f1_flag_them": f1(tp_all, n, 0), "f1_leave_them": f1(tp_all - off, 0, off)},
    }
    b = out["anomaly_bounds_uncalibrated"]
    b["ceiling_if_only_before_rows_exchangeable"] = max(b["before_window_rows_exchangeable"]["f1_flag_them"],
                                                        b["before_window_rows_exchangeable"]["f1_leave_them"])
    b["ceiling_if_all_fault_free_rows_exchangeable"] = max(b["all_fault_free_rows_exchangeable"]["f1_flag_them"],
                                                           b["all_fault_free_rows_exchangeable"]["f1_leave_them"])
    out["runs_per_scenario"], out["robots"] = RUNS, ROBOTS
    out["severity_noise_sd"] = noise_sd

    out["ceilings"] = [
        {"ceiling": "severity R2 = eta squared by scenario", "status": "exact upper bound by construction",
         "reason": "severity is the scenario default plus i.i.d. noise drawn after the features and never mapped by "
                   "the calibration, so it is independent of every feature, of every other row and of the run given "
                   "the scenario; by the law of total variance no predictor exceeds the share explained by the "
                   "scenario mean",
         "reached_when": "the scenario is identified from the features"},
        {"ceiling": "danger F1 = best set of scenarios flagged whole", "status": "exact upper bound by construction",
         "reason": "danger is the indicator that the same noise lifts severity above the threshold, so given the "
                   "scenario it is a Bernoulli draw independent of every feature; the F1-optimal rule thresholds the "
                   "per-scenario danger rate",
         "reached_when": "the scenario is identified from the features"},
        {"ceiling": "anomaly F1 = 1 and scenario macro-F1 = 1", "status": "holds under a named condition",
         "reason": "the label is set per run, and rows of obstacle_near and emergency_stop before the fault window "
                   "are drawn exactly like nominal rows in the generator",
         "reached_when": "the scenario-wise calibration makes those rows separable (the calibrated file); on the "
                         "uncalibrated generator the per-run anomaly F1 is at most the value in "
                         "ceiling_if_only_before_rows_exchangeable"},
    ]

    # verbatim excerpt: the lines behind each claim made from the scripts, located by pattern
    def span(first_pat: str, last_pat: str | None = None) -> list[int]:
        a = find(lines, first_pat)[0]
        return [a, find(lines, last_pat)[0] if last_pat else a]

    gen_spans = [
        span(r"^SEED=", r"^'normal_navigation':\('Baseline"),       # seed, sampling, run length, scenario defaults
        [lo, hi],                                                     # make_arrays: every feature of a stream
        span(r"^for si,s in enumerate\(scenario_names", r"a=make_arrays\("),  # runs and the call per stream
        [sev[0], sev[0]],                                             # per-run label and severity draw
        span(r"Xtr,Xte,ytr,yte=train_test_split\(X,y,", r"^models=\{'Logistic Regression'"),  # published baselines
        span(r"^le=LabelEncoder\(\); ym=", r"^rf=RandomForestClassifier"),
        span(r"^reg=RandomForestRegressor"),
    ]
    cal_lines = cal.splitlines()
    c0 = [i + 1 for i, t in enumerate(cal_lines) if t.startswith("CALIBRATION_COLUMNS = [")][0]
    c1 = c0 + next(k for k, t in enumerate(cal_lines[c0 - 1:]) if t.strip() == "]")
    out["excerpt"] = {
        "generator": {"file": GENERATOR, "spans": [{"first": a, "lines": lines[a - 1:b]} for a, b in gen_spans]},
        "calibration": {"file": CALIBRATION, "spans": [{"first": c0, "lines": cal_lines[c0 - 1:c1]}]},
    }
    return out


def record_meta(path: str) -> dict:
    r = json.loads(Path(path).read_text())
    f = r["files"][0]
    return {"doi": r["doi"], "version": r["metadata"]["version"], "publication_date": r["metadata"]["publication_date"],
            "license": r["metadata"]["license"]["id"], "archive": f["key"], "checksum": f["checksum"]}


if __name__ == "__main__":
    res = main(sys.argv[1])
    if len(sys.argv) > 2:
        res["record"] = record_meta(sys.argv[2])
    path = ROOT / "results" / "iot_generator_audit.json"
    path.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps({k: res[k] for k in ("severity_draw", "fault_windows", "anomaly_bounds_uncalibrated")}, indent=1))
