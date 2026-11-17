"""Robotic IoT benchmark: the residual check behind the severity ceiling, on every fold.

eta squared bounds R2 only if the features carry no information about the residual
within a scenario. An earlier version checked this on one hold-out with LightGBM. Here:

1. on each of the five pipeline folds (GroupKFold by run, two runs of every scenario per
   fold), the scenario means are taken from the training runs, and LightGBM, the
   pipeline random forest and k-nearest neighbours are fitted to the training residuals
   and scored by R2 on the test residuals;
2. the out-of-fold oracle: every test row predicted by its scenario's training mean;
3. eta squared by scenario and by run, and the nested F test of run within scenario.

    python scripts/iot_severity_residual.py

Writes results/iot_severity_residual/.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import r2_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from label_audit import eta_squared  # noqa: E402
from robotic_iot import data, evaluate, features, models  # noqa: E402

OUT = ROOT / "results" / "iot_severity_residual"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def residual_models():
    reg = models.regressors()
    return {"LightGBM": reg["LightGBM"], "RandomForest": reg["RandomForest"],
            "KNN": lambda: make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=5, n_jobs=-1))}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df, feats = features.prepare(data.load(ROOT / data.DEFAULT_CSV))
    y = df["anomaly_severity"]
    split = evaluate.folds("regression", y, df["run_id"])
    rows, oracle_rows = [], []
    oof_oracle = np.empty(len(df))
    for k, (a, b) in enumerate(split):
        mu = y.iloc[a].groupby(df["scenario_name"].iloc[a]).mean()
        fit_tr = df["scenario_name"].iloc[a].map(mu).to_numpy()
        fit_te = df["scenario_name"].iloc[b].map(mu).to_numpy()
        oof_oracle[b] = fit_te
        oracle_rows.append({"fold": k + 1, "oracle_r2": r2_score(y.iloc[b], fit_te)})
        r_tr, r_te = y.iloc[a].to_numpy() - fit_tr, y.iloc[b].to_numpy() - fit_te
        for name, make in residual_models().items():
            t0 = time.time()
            m = make().fit(df[feats].iloc[a], r_tr)
            rows.append({"fold": k + 1, "model": name, "residual_r2": r2_score(r_te, m.predict(df[feats].iloc[b])),
                         "time_s": time.time() - t0})
            log(f"fold {k + 1} {name}: {rows[-1]['residual_r2']:.4f}")
    folds = pd.DataFrame(rows)
    folds.to_csv(OUT / "residual_folds.csv", index=False)
    pd.DataFrame(oracle_rows).to_csv(OUT / "oracle_folds.csv", index=False)

    scen = eta_squared(y, df["scenario_name"])
    run = eta_squared(y, df["run_id"])
    n, k_s, k_r = len(df), scen.n_levels, run.n_levels
    # nested F test: does the run explain variance beyond its scenario?
    f_stat = ((run.ss_between - scen.ss_between) / (k_r - k_s)) / (run.ss_within / (n - k_r))
    p_run = float(stats.f.sf(f_stat, k_r - k_s, n - k_r))
    summ = folds.groupby("model").residual_r2.agg(["mean", "min", "max"]).reset_index()
    out = {
        "residual_r2": summ.set_index("model").to_dict("index"),
        "residual_r2_max_over_models_and_folds": float(folds.residual_r2.max()),
        "oracle_out_of_fold_r2_pooled": float(r2_score(y, oof_oracle)),
        "oracle_out_of_fold_r2_fold_mean": float(np.mean([r["oracle_r2"] for r in oracle_rows])),
        "eta_squared_scenario": scen.eta_squared, "eta_squared_run": run.eta_squared,
        "run_within_scenario_share_of_residual": (run.ss_between - scen.ss_between) / scen.ss_within,
        "run_within_scenario_F": float(f_stat), "run_within_scenario_df": [k_r - k_s, n - k_r],
        "run_within_scenario_p": p_run,
    }
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
