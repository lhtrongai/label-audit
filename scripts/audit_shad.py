"""SHAD (Scality High-dimensional Anomaly Detection benchmark): Algorithm 1, unchanged.

Usage: python -I scripts/audit_shad.py SHAD_REPOSITORY_FOLDER

SHAD holds 215 series of 171 storage-cluster metrics at one row per minute: 83 nominal
series and 132 series with disk, server or storage-node failures injected at offsets
recorded in an XML annotation per series. The paper's protocol trains on the nominal
series and tests on the others; the top-level label marks the minutes in which an
injected failure is ongoing. The repository's code is not run: the CSV files are read
with pandas and the annotations are not needed, because the label column records the
same windows.

Design variables from the documentation: the scenario (type, category, criticality), the
elapsed time within the series, the metric naming scheme (47 nominal files name the
servers s0-s2 instead of store1-store3) and the recording session (the start date).

Steps, in the order of Algorithm 1:
1. first diagnostic on the row label, groups = series;
2. row fingerprints over the 171 raw metrics, identical inputs with different labels;
3. no continuous target;
4. oracle sweep F1* for the label on the test series, in sample and out of group
   (five folds over series), for the cells of elapsed time (10-minute bins), scenario,
   and their combination, beside flag-every-row;
5. event-free-row test: rows of the failure series before any failure starts against
   nominal rows at the same minutes (the minutes before the earliest onset in the set),
   label = the series is a failure series, groups = series. The nominal series are the
   training set of the protocol, so a cue here is a difference between training and test
   series that no failure causes;
6. confirmation of any flagged cue: the recording date of each series, and a rule that
   reads only the date on held-out series.

Writes results/shad_audit.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from label_audit import (event_free_test, label_mixed_groups, oracle_f1_out_of_group,  # noqa: E402
                         oracle_f1_sweep, row_fingerprint)

BIN_MIN = 10
N_PERM = 50
RENAME = {"s0-": "store1-", "s1-": "store2-", "s2-": "store3-"}


def read_series(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [next((RENAME[p] + c[len(p):] for p in RENAME if c.startswith(p)), c) for c in df.columns]
    df.columns = [("label_" + next((RENAME[p] + c[6 + len(p):] for p in RENAME if c[6:].startswith(p)), c[6:]))
                  if c.startswith("label_") else c for c in df.columns]
    ts = pd.to_datetime(df["metric_timestamp"], utc=True, format="ISO8601")
    df["elapsed_min"] = ((ts - ts.iloc[0]).dt.total_seconds() / 60).round().astype(int)
    df["start_date"] = ts.iloc[0].strftime("%Y-%m-%d")
    return df


def f1(y, p):
    tp = int((y & p).sum())
    d = int(y.sum() + p.sum())
    return 2 * tp / d if d else 0.0


def main(repo: str) -> dict:
    repo = Path(repo)
    frames = []
    for f in sorted((repo / "Dataset").glob("*/*.csv")):
        d = read_series(f)
        d["series"], d["scenario"] = f.stem, f.parent.name
        frames.append(d)
    metrics = [c for c in frames[0].columns if c not in ("metric_timestamp", "label", "elapsed_min", "start_date",
                                                         "series", "scenario") and not c.startswith("label_")]
    assert len(metrics) == 171
    for d in frames:
        assert set(metrics) <= set(d.columns), d["series"].iloc[0]
    data = pd.concat([d[["series", "scenario", "start_date", "elapsed_min", "label", *metrics]] for d in frames],
                     ignore_index=True)
    nominal = data["scenario"] == "Nominal"
    out = {"series": int(data["series"].nunique()), "nominal_series": int(data.loc[nominal, "series"].nunique()),
           "failure_series": int(data.loc[~nominal, "series"].nunique()), "rows": int(len(data)),
           "metrics": len(metrics)}

    # 1. first diagnostic
    test = data[~nominal].reset_index(drop=True)
    y = test["label"].to_numpy().astype(int)
    gp = label_mixed_groups(test["label"], test["series"])
    out["first_diagnostic"] = {"mixed_series": gp.n_mixed, "pure_series": gp.n_pure,
                               "pure_all_negative": int((test.groupby("series")["label"].max() == 0).sum()),
                               "group_majority_accuracy": gp.group_majority_accuracy,
                               "positive_share_test": float(y.mean())}

    # 2. fingerprints over the raw metrics (missing values hashed as such)
    fp = row_fingerprint([data[c].to_numpy() for c in metrics])
    g = pd.DataFrame({"fp": fp, "label": data["label"].to_numpy()}).groupby("fp")["label"].agg(["nunique", "size"])
    out["fingerprints"] = {"distinct_inputs": int(len(g)), "duplicated_inputs": int((g["size"] > 1).sum()),
                           "conflicting_inputs": int((g["nunique"] > 1).sum()),
                           "rows_in_conflicting_inputs": int(g.loc[g["nunique"] > 1, "size"].sum())}

    # 4. oracle sweep over design cells, test series
    cells = {"elapsed_time": (test["elapsed_min"] // BIN_MIN).astype(str),
             "scenario": test["scenario"],
             "scenario_x_elapsed_time": test["scenario"] + "|" + (test["elapsed_min"] // BIN_MIN).astype(str)}
    sweep = {"flag_every_row_f1": f1(y, np.ones_like(y))}
    for name, cell in cells.items():
        s = oracle_f1_sweep(y, cell)
        o = oracle_f1_out_of_group(y, cell, test["series"], n_splits=5, random_state=0)
        sweep[name] = {"in_sample_f1": s.best_f1, "out_of_group_f1": float(o["f1"]), "levels": int(cell.nunique())}
    onset = test[test["label"] == 1].groupby("series")["elapsed_min"].min()
    sweep["onsets"] = {"min": int(onset.min()), "max": int(onset.max()), "distinct": int(onset.nunique()),
                       "on_30_min_grid": int((onset % 30 == 0).sum()), "series": int(len(onset)),
                       "most_common": int(onset.mode().iloc[0]), "most_common_count": int((onset == onset.mode().iloc[0]).sum())}
    out["oracle_sweep"] = sweep

    # 5. event-free rows at matched minutes: before the earliest onset in the set
    first = int(onset.min())
    free = (data["elapsed_min"] < first).to_numpy()
    assert data.loc[free, "label"].sum() == 0
    X = data[metrics].to_numpy(dtype=float)
    cls = (~nominal).astype(int).to_numpy()
    ef = event_free_test(X, cls, data["series"].to_numpy(), free, n_permutations=N_PERM, random_state=0)
    out["event_free"] = {**{k: v for k, v in ef.to_dict().items() if k != "null"}, "minutes": [0, first - 1]}

    # 6. confirmation: recording dates of the two classes, and a date-only rule on held-out series
    per = data.groupby("series").agg(nominal=("scenario", lambda s: (s == "Nominal").all()), date=("start_date", "first"))
    late = per["date"] >= "2026-05-01"
    out["sessions"] = {"nominal_series_after_may": int((per.nominal & late).sum()),
                       "nominal_series_march_april": int((per.nominal & ~late).sum()),
                       "failure_series_after_may": int((~per.nominal & late).sum()),
                       "failure_series_march_april": int((~per.nominal & ~late).sum()),
                       "nominal_date_range": [per.loc[per.nominal, "date"].min(), per.loc[per.nominal, "date"].max()],
                       "failure_date_range": [per.loc[~per.nominal, "date"].min(), per.loc[~per.nominal, "date"].max()]}
    month = data["start_date"].str[:7]
    o = oracle_f1_out_of_group(cls[free], month[free].reset_index(drop=True), data.loc[free, "series"].reset_index(drop=True),
                               n_splits=5, random_state=0)
    out["date_rule_out_of_group_f1_failure_series"] = float(o["f1"])
    # the same event-free test inside one recording period (March-April only)
    ma = free & (data["start_date"] < "2026-05-01").to_numpy()
    try:
        ef2 = event_free_test(X, cls, data["series"].to_numpy(), ma, n_permutations=N_PERM, random_state=0)
        out["event_free_march_april"] = {k: v for k, v in ef2.to_dict().items() if k != "null"}
    except ValueError as e:
        out["event_free_march_april"] = {"skipped": str(e)}
    (ROOT / "results" / "shad_audit.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    print(json.dumps(main(sys.argv[1]), indent=1, default=str))
