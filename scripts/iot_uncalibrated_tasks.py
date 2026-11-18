"""Robotic IoT: the danger, scenario and severity scores on the rows before calibration.

Usage: python -I scripts/iot_uncalibrated_tasks.py

Table 3 of the paper scores the five classifiers and the regressors on the released,
calibrated file. The archive also holds the same rows before calibration
(data/processed/merged_dataset.csv), which differ only in 11 columns of the nominal rows.
This script refits the same models, with the same 29 per-row features and the same
run-grouped folds as scripts/reproduce_iot_pipeline.py, on the uncalibrated rows, for the
three targets that Table 3 does not already show before calibration (the anomaly label
is in Table 4). Fold assignment depends only on the target and the runs, which both
files share, so every fold holds the same rows as in Table 3.

Writes results/iot_uncalibrated/cv/<task>.csv (one row per model and fold) and
results/iot_uncalibrated/cv_summary_<task>.csv (mean and SD over folds).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.preprocessing import LabelEncoder

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from robotic_iot import data, evaluate, features, models  # noqa: E402

OUT = ROOT / "results" / "iot_uncalibrated"
TASKS = {
    # name: (target column, task type, averaging)
    "danger_per_timestamp": ("severity_high", "classification", "binary"),
    "scenario": ("scenario_code", "classification", "macro"),
    "severity": ("anomaly_severity", "regression", None),
}
CLF_METRICS = ["Accuracy", "Precision", "Recall", "F1"]
REG_METRICS = ["MAE", "RMSE", "R2"]


def main() -> None:
    root = ROOT / data.DEFAULT_ROOT
    data.download(root)
    raw_c = data.load(root / "extracted" / data.CSV_IN_ZIP)
    raw_u = data.load_uncalibrated(root / "extracted" / data.UNCALIBRATED_IN_ZIP, like=raw_c)
    cal, feats = features.prepare(raw_c)
    unc, feats_u = features.prepare(raw_u)
    assert feats == feats_u, "the two files give different feature sets"
    enc = LabelEncoder().fit(cal["scenario_name"])
    cal["scenario_code"] = enc.transform(cal["scenario_name"])
    unc["scenario_code"] = enc.transform(unc["scenario_name"])
    OUT.joinpath("cv").mkdir(parents=True, exist_ok=True)
    for name, (target, kind, avg) in TASKS.items():
        assert (cal[target].to_numpy() == unc[target].to_numpy()).all()
        task = "regression" if kind == "regression" else "classification"
        # folds computed on the calibrated file, exactly as in the pipeline; both files have the same rows in the same order
        split = evaluate.folds(task, cal[target], cal["run_id"])
        cached = pd.read_csv(ROOT / "results" / "iot_pipeline" / "cv" / f"{name}.csv")
        sizes = cached.drop_duplicates("fold").sort_values("fold")[["n_train", "n_test"]].to_numpy().tolist()
        assert sizes == [[len(a), len(b)] for a, b in split], "folds differ from the pipeline's"
        mk = models.regressors() if kind == "regression" else models.classifiers()
        t0 = time.time()
        res = evaluate.run_cv(mk, unc[feats], unc[target], split, task, avg or "binary")
        res.to_csv(OUT / "cv" / f"{name}.csv", index=False)
        metrics = REG_METRICS if kind == "regression" else CLF_METRICS
        summ = evaluate.summarize(res, metrics, "R2" if kind == "regression" else "F1")
        summ.to_csv(OUT / f"cv_summary_{name}.csv", index=False)
        print(f"{name}: {time.time() - t0:.0f} s", flush=True)
        print(summ[["model", f"{'R2' if kind == 'regression' else 'F1'}_mean"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
