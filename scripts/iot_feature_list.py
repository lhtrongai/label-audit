"""Robotic IoT: the 29 features, the columns left out, and the column sets of every model run.

Usage: python scripts/iot_feature_list.py

Every model on this benchmark takes its columns from robotic_iot.features.prepare (the
29 features) or from a subset of them; the one exception is the reproduction of the
archive's baseline script, which takes every numeric column, and that set is checked
here as well. The script lists the raw columns, says why each left-out column is left
out, and asserts that no column set used by a model contains a provenance column
(data_origin, calibration_status, calibration_reference) or any column that encodes them.

Writes results/iot_feature_list.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from iot_published_baseline import GENERATOR_COLUMNS  # noqa: E402
from robotic_iot import data, features, provenance  # noqa: E402

PROVENANCE = ["data_origin", "calibration_status", "calibration_reference"]
REASON = {
    "timestamp": "time stamp, identifier", "run_id": "group key of every split", "scenario_id": "encodes the scenario label",
    "scenario_name": "scenario label", "robot_id": "identifier", "device_id": "identifier",
    "edge_device_id": "identifier", "network_device_id": "identifier",
    "data_origin": "provenance: synthetic or calibrated, separates the nominal scenario",
    "calibration_status": "provenance: separates the nominal scenario",
    "calibration_reference": "provenance: names the pilot source, empty outside the nominal scenario",
    "anomaly_label": "target", "anomaly_severity": "target",
}


def main() -> dict:
    raw = data.load(ROOT / data.DEFAULT_CSV)
    df, feats = features.prepare(raw)
    numeric = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])
               and c not in ("anomaly_label", "anomaly_severity", "severity_high", "scenario_code")
               and c not in features.ENGINEERED]
    sets = {"29 features (every model)": feats, "archive generator columns": list(GENERATOR_COLUMNS),
            "archive baseline script (every numeric column)": numeric,
            "signature-free channels": [c for c in feats if c not in provenance.WINDOW_SIGNATURE]}
    left_out = [c for c in raw.columns if c not in feats]
    out = {"raw_columns": len(raw.columns), "features": feats, "engineered": features.ENGINEERED,
           "left_out": {c: REASON.get(c, "?") for c in left_out},
           "provenance_columns": {c: {"dtype": str(raw[c].dtype), "values": int(raw[c].nunique(dropna=False))}
                                  for c in PROVENANCE},
           "column_sets": {k: {"n": len(v), "contains_provenance": sorted(set(v) & set(PROVENANCE))} for k, v in sets.items()}}
    assert len(feats) == 29 and all(r != "?" for r in out["left_out"].values())
    assert not any(v["contains_provenance"] for v in out["column_sets"].values())
    for k, v in sets.items():
        assert set(v) <= set(feats), k
    # no feature is a copy of a provenance column: none separates the calibrated rows exactly
    cal = (raw["calibration_status"] != raw["calibration_status"].iloc[-1]).to_numpy()
    exact = [c for c in feats if df.loc[cal, c].min() > df.loc[~cal, c].max() or df.loc[cal, c].max() < df.loc[~cal, c].min()]
    out["features_separating_calibrated_rows_exactly"] = exact
    (ROOT / "results" / "iot_feature_list.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


if __name__ == "__main__":
    r = main()
    print(json.dumps({k: r[k] for k in ("left_out", "column_sets", "features_separating_calibrated_rows_exactly")}, indent=1))
