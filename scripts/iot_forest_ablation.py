"""Robotic IoT: the reproduced published forest with and without the calibrated channels.

Usage: python scripts/iot_forest_ablation.py

The published Random Forest (archive generator columns, the descriptor's split of the
final runs of each scenario) reaches F1 = 1 on the per-run anomaly label. This script
refits it, under the same split and settings, on four column sets x two files:
  - the archive generator columns,
  - the same columns without the eleven calibrated channels (and their derived features),
  - the calibrated channels only,
on the calibrated file and on the uncalibrated file. If the score needs both the per-run
label and the calibration, it falls below 1 when the calibrated channels are removed and
on the uncalibrated file.

Writes results/iot_forest_ablation.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from iot_provenance import load_both  # noqa: E402
from iot_published_baseline import GENERATOR_COLUMNS, binary_scores, descriptor_split, forests  # noqa: E402
from robotic_iot import provenance  # noqa: E402


def main() -> dict:
    _, _, cal, unc, feats = load_both()
    tr, te, _ = descriptor_split(cal)
    calibrated = set(provenance.CALIBRATED + provenance.CALIBRATED_DERIVED)
    sets = {"generator_columns": list(GENERATOR_COLUMNS),
            "generator_columns_without_calibrated": [c for c in GENERATOR_COLUMNS if c not in calibrated],
            "calibrated_channels_only": [c for c in GENERATOR_COLUMNS if c in calibrated]}
    out = {"n_train": len(tr), "n_test": len(te), "sets": {k: len(v) for k, v in sets.items()}, "scores": {}}
    make = forests("archive_generator")["binary"]
    for file_tag, df in (("calibrated", cal), ("uncalibrated", unc)):
        y = df["anomaly_label"]
        for name, cols in sets.items():
            m = make().fit(df[cols].iloc[tr], y.iloc[tr])
            p = m.predict(df[cols].iloc[te])
            s = binary_scores(y.iloc[te], p, m.predict_proba(df[cols].iloc[te])[:, 1])
            out["scores"][f"{file_tag}|{name}"] = {k: float(v) for k, v in s.items()}
            print(file_tag, name, {k: round(float(v), 4) for k, v in s.items()}, flush=True)
    (ROOT / "results" / "iot_forest_ablation.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


if __name__ == "__main__":
    main()
