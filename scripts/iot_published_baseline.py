"""Robotic IoT benchmark: reproduce the published Random Forest baseline on the split the
data descriptor states, and compare it with the pipeline models on the same rows.

The descriptor (Aggul 2026, Data 11(7):165, Section 5.3) holds out the final two runs
of every scenario (96,000 training and 24,000 test rows) and reports, for a Random
Forest: binary anomaly metrics of 1.000, ten-class accuracy 0.9286 and macro-F1 0.9267,
and severity MSE 0.0081, MAE 0.0531 and R2 0.8406. It names neither the input columns
nor the hyperparameters, so three configurations are fitted:

- archive_generator: the 21 columns and the forests of the generator script in the
  archive (160 trees for the binary task, 180 for the scenario, both with balanced class
  weights; 120 trees for severity; seed 42);
- archive_baseline_script: every numeric column except the two targets, as in
  scripts/baseline_ml.py of the archive, with the same forests (binary and scenario;
  that script fits no severity model);
- pipeline: the 29 pipeline features and the pipeline forest (50 trees, depth 20).

The pipeline models (XGBoost for the scenario, LightGBM for severity, all five for the
binary label) are fitted on the same training runs. Paired comparisons on the 20 test
runs: a bootstrap that resamples the two test runs of each scenario, and a permutation
test that swaps the two models' predictions run by run.

    python scripts/iot_published_baseline.py

Writes results/iot_published_baseline/.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             mean_absolute_error, mean_squared_error, precision_score, r2_score,
                             recall_score, roc_auc_score)
from sklearn.preprocessing import LabelEncoder

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from robotic_iot import data, features, models  # noqa: E402

OUT = ROOT / "results" / "iot_published_baseline"
PUBLISHED = {"binary_all_metrics": 1.0, "scenario_accuracy": 0.9286, "scenario_macro_f1": 0.9267,
             "scenario_weighted_f1": 0.9267, "severity_mse": 0.0081, "severity_mae": 0.0531,
             "severity_r2": 0.8406}
# columns of the baseline in the archive's generator script
GENERATOR_COLUMNS = [
    "cmd_linear_velocity_mps", "cmd_angular_velocity_rps", "odom_linear_velocity_mps",
    "battery_voltage_v", "cmd_odom_slip_ratio", "min_lidar_distance_m", "mean_lidar_distance_m",
    "lidar_distance_std_m", "obstacle_density", "lidar_outlier_rate", "ros_topic_rate_hz",
    "cpu_usage_percent", "ram_usage_percent", "gpu_usage_percent", "device_temperature_c",
    "edge_processing_time_ms", "network_latency_ms", "packet_loss_percent", "jitter_ms",
    "dropped_message_count", "synchronization_drift_ms",
]
N_BOOT = 10_000
N_PERM = 10_000


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def descriptor_split(df):
    """Final two runs of every scenario (by run number) in test, the other eight in training."""
    runs = df[["run_id", "scenario_name"]].drop_duplicates()
    runs = runs.assign(num=runs.run_id.str.extract(r"(\d+)$")[0].astype(int)).sort_values("num")
    test_runs = set(runs.groupby("scenario_name").tail(2).run_id)
    te = df.run_id.isin(test_runs).to_numpy()
    return np.flatnonzero(~te), np.flatnonzero(te), sorted(test_runs)


def forests(cfg):
    if cfg == "pipeline":
        c = models.classifiers()["RandomForest"]
        return {"binary": c, "scenario": c, "severity": models.regressors()["RandomForest"]}
    return {
        "binary": lambda: RandomForestClassifier(n_estimators=160, random_state=42, n_jobs=-1,
                                                 class_weight="balanced"),
        "scenario": lambda: RandomForestClassifier(n_estimators=180, random_state=42, n_jobs=-1,
                                                   class_weight="balanced"),
        "severity": lambda: RandomForestRegressor(n_estimators=120, random_state=42, n_jobs=-1),
    }


def scenario_scores(y, p):
    return {"accuracy": accuracy_score(y, p), "macro_f1": f1_score(y, p, average="macro"),
            "weighted_f1": f1_score(y, p, average="weighted")}


def severity_scores(y, p):
    return {"mse": mean_squared_error(y, p), "mae": mean_absolute_error(y, p), "r2": r2_score(y, p)}


def binary_scores(y, p, proba):
    return {"accuracy": accuracy_score(y, p), "precision": precision_score(y, p),
            "recall": recall_score(y, p), "f1": f1_score(y, p), "roc_auc": roc_auc_score(y, proba),
            "balanced_accuracy": balanced_accuracy_score(y, p)}


def paired(metric, y, p_a, p_b, runs, scen, seed=0):
    """metric(a) - metric(b) on the test rows, with a stratified run bootstrap and a run-level
    swap permutation test (two-sided)."""
    y, p_a, p_b = np.asarray(y), np.asarray(p_a), np.asarray(p_b)
    obs = metric(y, p_a) - metric(y, p_b)
    run_ids = pd.unique(runs)
    idx = {r: np.flatnonzero(runs == r) for r in run_ids}
    by_scen = pd.Series(run_ids, index=run_ids).groupby(pd.Series({r: scen[idx[r][0]] for r in run_ids}))
    groups = [g.to_numpy() for _, g in by_scen]
    rng = np.random.default_rng(seed)
    boot = np.empty(N_BOOT)
    for i in range(N_BOOT):
        pick = np.concatenate([idx[r] for g in groups for r in rng.choice(g, size=len(g), replace=True)])
        boot[i] = metric(y[pick], p_a[pick]) - metric(y[pick], p_b[pick])
    perm = np.empty(N_PERM)
    for i in range(N_PERM):
        swap = np.concatenate([idx[r] for r in run_ids[rng.random(len(run_ids)) < 0.5]] or [np.array([], int)])
        a, b = p_a.copy(), p_b.copy()
        a[swap], b[swap] = p_b[swap], p_a[swap]
        perm[i] = metric(y, a) - metric(y, b)
    p = float((1 + np.sum(np.abs(perm) >= abs(obs) - 1e-12)) / (1 + N_PERM))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"diff": float(obs), "boot_ci95": [float(lo), float(hi)], "p_permutation": p}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df, feats = features.prepare(data.load(ROOT / data.DEFAULT_CSV))
    le = LabelEncoder().fit(df["scenario_name"])
    df["scenario_code"] = le.transform(df["scenario_name"])
    tr, te, test_runs = descriptor_split(df)
    assert len(tr) == 96_000 and len(te) == 24_000 and len(test_runs) == 20
    numeric = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])
               and c not in ("anomaly_label", "anomaly_severity", "severity_high", "scenario_code")
               and c not in features.ENGINEERED]
    configs = {"archive_generator": GENERATOR_COLUMNS, "archive_baseline_script": numeric, "pipeline": feats}
    test = df.iloc[te]
    runs, scen = test.run_id.to_numpy(), test.scenario_name.to_numpy()

    rows, preds = [], {}
    for cfg, cols in configs.items():
        fm = forests(cfg)
        t0 = time.time()
        m = fm["binary"]().fit(df[cols].iloc[tr], df.anomaly_label.iloc[tr])
        pb = m.predict(df[cols].iloc[te])
        rows.append({"config": cfg, "task": "binary", "n_columns": len(cols),
                     **binary_scores(test.anomaly_label, pb, m.predict_proba(df[cols].iloc[te])[:, 1]),
                     "time_s": time.time() - t0})
        t0 = time.time()
        m = fm["scenario"]().fit(df[cols].iloc[tr], df.scenario_code.iloc[tr])
        ps = m.predict(df[cols].iloc[te])
        rows.append({"config": cfg, "task": "scenario", "n_columns": len(cols),
                     **scenario_scores(test.scenario_code, ps), "time_s": time.time() - t0})
        pv = None
        if cfg != "archive_baseline_script":  # that script fits the binary task only
            t0 = time.time()
            m = fm["severity"]().fit(df[cols].iloc[tr], df.anomaly_severity.iloc[tr])
            pv = m.predict(df[cols].iloc[te])
            rows.append({"config": cfg, "task": "severity", "n_columns": len(cols),
                         **severity_scores(test.anomaly_severity, pv), "time_s": time.time() - t0})
        preds[cfg] = {"scenario": ps, "severity": pv, "binary": pb}
        log(f"forest {cfg}: done")

    # pipeline models on the same split
    t0 = time.time()
    xgb = models.classifiers()["XGBoost"]().fit(df[feats].iloc[tr], df.scenario_code.iloc[tr])
    ps_x = xgb.predict(df[feats].iloc[te])
    rows.append({"config": "pipeline XGBoost", "task": "scenario", "n_columns": len(feats),
                 **scenario_scores(test.scenario_code, ps_x), "time_s": time.time() - t0})
    t0 = time.time()
    lgb = models.regressors()["LightGBM"]().fit(df[feats].iloc[tr], df.anomaly_severity.iloc[tr])
    pv_l = lgb.predict(df[feats].iloc[te])
    rows.append({"config": "pipeline LightGBM", "task": "severity", "n_columns": len(feats),
                 **severity_scores(test.anomaly_severity, pv_l), "time_s": time.time() - t0})
    for name, make in models.classifiers().items():
        m = make().fit(df[feats].iloc[tr], df.anomaly_label.iloc[tr])
        rows.append({"config": f"pipeline {name}", "task": "binary", "n_columns": len(feats),
                     **binary_scores(test.anomaly_label, m.predict(df[feats].iloc[te]),
                                     m.predict_proba(df[feats].iloc[te])[:, 1])})
    scores = pd.DataFrame(rows)
    scores.to_csv(OUT / "scores.csv", index=False)
    log("pipeline models: done")

    # which configuration reproduces the published numbers
    sc = scores[scores.task == "scenario"].set_index("config")
    sv = scores[scores.task == "severity"].set_index("config")
    dist = {cfg: abs(sc.loc[cfg, "macro_f1"] - PUBLISHED["scenario_macro_f1"])
            + abs(sc.loc[cfg, "accuracy"] - PUBLISHED["scenario_accuracy"])
            + abs(sv.loc[cfg, "r2"] - PUBLISHED["severity_r2"]) for cfg in configs if cfg in sv.index}
    closest = min(dist, key=dist.get)
    macro = lambda y, p: f1_score(y, p, average="macro")
    tests = {
        "scenario_macro_f1_pipeline_xgboost_minus_forest": paired(
            macro, test.scenario_code.to_numpy(), ps_x, preds[closest]["scenario"], runs, scen),
        "severity_r2_pipeline_lightgbm_minus_forest": paired(
            r2_score, test.anomaly_severity.to_numpy(), pv_l, preds[closest]["severity"], runs, scen),
    }
    out = {"published": PUBLISHED, "test_runs": test_runs, "train_rows": int(len(tr)), "test_rows": int(len(te)),
           "configs": {k: len(v) for k, v in configs.items()},
           "distance_to_published": dist, "closest_config": closest,
           "closest_scores": {"scenario": sc.loc[closest].dropna().to_dict(),
                              "severity": sv.loc[closest].dropna().to_dict()},
           "paired_on_descriptor_split": tests, "n_boot": N_BOOT, "n_perm": N_PERM}
    (OUT / "summary.json").write_text(json.dumps(out, indent=1, default=float))
    pd.set_option("display.width", 250)
    print(scores.round(4).to_string(index=False))
    print(json.dumps({k: out[k] for k in ("distance_to_published", "closest_config", "paired_on_descriptor_split")},
                     indent=1, default=float))


if __name__ == "__main__":
    main()
