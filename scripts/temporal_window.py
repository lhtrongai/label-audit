"""Temporal-window experiment on the robotic IoT benchmark.

Does adding history move the single-timestamp results towards, or past, the design
ceilings? Three feature sets are scored with the same run-grouped folds as the pipeline
version (fold assignment depends only on the target and the run, so every fold is
identical across feature sets and the comparison is paired):

- single: the 29 single-timestamp features of the pipeline;
- window: plus, per stream and causally, the change since the previous row and the
  rolling mean and SD over 5, 20 and 60 rows (2.5 s, 10 s, 30 s);
- window_all: plus the mean over the whole past of the stream.

    python scripts/temporal_window.py [--force]

Writes results/temporal/. Requires results/iot_pipeline/summary.json for the ceilings.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.preprocessing import LabelEncoder

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from robotic_iot import analysis, data, evaluate, features, models, temporal  # noqa: E402

OUT = ROOT / "results" / "temporal"
MODELS = ["XGBoost", "LightGBM"]
TASKS = {
    "scenario": ("scenario_code", "classification", "macro"),
    "severity": ("anomaly_severity", "regression", None),
    "danger_per_timestamp": ("severity_high", "classification", "binary"),
}
PAIR = ("emergency_stop", "obstacle_near")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def fit_predict(task, model, X, y, split):
    """Fold scores plus out-of-fold predictions."""
    kind = TASKS[task][1]
    make = (models.regressors() if kind == "regression" else models.classifiers())[model]
    oof = np.empty(len(y), dtype=float if kind == "regression" else int)
    rows = []
    for k, (a, b) in enumerate(split):
        t0 = time.time()
        m = make().fit(X.iloc[a], y.iloc[a])
        p = m.predict(X.iloc[b])
        oof[b] = p
        s = (evaluate.regression_scores(y.iloc[b], p) if kind == "regression"
             else evaluate.classification_scores(y.iloc[b], p, TASKS[task][2]))
        rows.append({"task": task, "model": model, "fold": k + 1, "n_train": len(a),
                     "n_test": len(b), **s, "time_s": time.time() - t0})
    return pd.DataFrame(rows), oof


def phase(df, step, onset):
    """before / active / after the fault window, for the two scenarios of the pair."""
    ph = pd.Series("other", index=df.index)
    for s in PAIR:
        r = onset.set_index("scenario").loc[s]
        m = df.scenario_name == s
        ph[m & (step < r.first_active_step)] = f"{s}:before"
        ph[m & step.between(r.first_active_step, r.last_active_step)] = f"{s}:active"
        ph[m & (step > r.last_active_step)] = f"{s}:after"
    return ph


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    pipe = json.loads((ROOT / "results" / "iot_pipeline" / "summary.json").read_text())

    df, base = features.prepare(data.load(ROOT / data.DEFAULT_CSV))
    le = LabelEncoder().fit(df["scenario_name"])
    df["scenario_code"] = le.transform(df["scenario_name"])
    step = temporal.add_step(df)
    onset = temporal.onset_profile(df)
    onset.to_csv(OUT / "onset_profile.csv", index=False)
    log("onset profile written")

    hist = temporal.history_features(df, base, expanding=True)
    window_cols = [c for c in hist if not c.endswith("__mean_all")]
    sets = {"single": base, "window": base + window_cols, "window_all": base + list(hist.columns)}
    X_all = pd.concat([df[base], hist], axis=1)

    fold_path, oof_path = OUT / "cv_folds.csv", OUT / "oof_predictions.npz"
    if fold_path.exists() and oof_path.exists() and not args.force:
        folds_df = pd.read_csv(fold_path)
        oof = dict(np.load(oof_path))
        log("fold results: cached")
    else:
        parts, oof = [], {}
        for task, (target, kind, _) in TASKS.items():
            split = evaluate.folds("regression" if kind == "regression" else "classification",
                                   df[target], df["run_id"])
            for vname, cols in sets.items():
                for mname in MODELS:
                    f, p = fit_predict(task, mname, X_all[cols], df[target], split)
                    f["features"] = vname
                    f["n_features"] = len(cols)
                    parts.append(f)
                    oof[f"{task}|{vname}|{mname}"] = p
                    log(f"{task} {vname} {mname}: done")
        folds_df = pd.concat(parts, ignore_index=True)
        folds_df.to_csv(fold_path, index=False)
        np.savez_compressed(oof_path, **oof)

    # summary against the ceilings
    rows = []
    for (task, v, m), g in folds_df.groupby(["task", "features", "model"], sort=False):
        metric = "R2" if task == "severity" else "F1"
        ceiling = {"severity": pipe["eta_squared"], "danger_per_timestamp": pipe["oracle_best_F1"],
                   "scenario": 1.0}[task]
        rows.append({"task": task, "features": v, "model": m, "n_features": int(g.n_features.iloc[0]),
                     "metric": metric, "mean": g[metric].mean(), "sd": g[metric].std(ddof=0),
                     "ceiling": ceiling, "gap_to_ceiling": ceiling - g[metric].mean(),
                     "time_s": g.time_s.sum()})
    summ = pd.DataFrame(rows)
    summ.to_csv(OUT / "summary.csv", index=False)

    # where the scenario errors sit: the confusion pair by onset phase
    ph = phase(df, step, onset)
    y = df["scenario_code"].to_numpy()
    pair_codes = le.transform(list(PAIR))
    conf = []
    for key, p in oof.items():
        task, v, m = key.split("|")
        if task != "scenario":
            continue
        for name in ph.unique():
            mask = (ph == name).to_numpy()
            conf.append({"features": v, "model": m, "phase": name, "rows": int(mask.sum()),
                         "accuracy": float((p[mask] == y[mask]).mean()),
                         "predicted_as_other_pair_member": float(np.isin(p[mask], pair_codes).mean()
                                                                 - (p[mask] == y[mask]).mean())
                         if name != "other" else np.nan})
        cm = confusion_matrix(y, p, labels=pair_codes)
        conf.append({"features": v, "model": m, "phase": "pair confusion (all rows)",
                     "rows": int(np.isin(y, pair_codes).sum()),
                     "estop_as_obstacle": int(cm[0, 1]), "obstacle_as_estop": int(cm[1, 0])})
    pd.DataFrame(conf).to_csv(OUT / "pair_confusion_by_phase.csv", index=False)

    # can a model tell the two scenarios apart where neither fault is visible?
    # grouped CV on those rows only; chance is the share of the larger class
    sep = {}
    pools = {"inactive (before or after)": [f"{s}:{w}" for s in PAIR for w in ("before", "after")],
             "before onset": [f"{s}:before" for s in PAIR]}
    for pname, members in pools.items():
        sub = df[ph.isin(members)]
        ysub = (sub.scenario_name == PAIR[0]).astype(int)
        split = evaluate.folds("classification", ysub, sub["run_id"])
        sep[pname] = {"rows": len(sub), "chance_accuracy": float(max(ysub.mean(), 1 - ysub.mean()))}
        for vname in ["single", "window_all"]:
            f, _ = fit_predict("danger_per_timestamp", "XGBoost", X_all.loc[sub.index, sets[vname]], ysub, split)
            sep[pname][f"accuracy_{vname}"] = float(f.Accuracy.mean())
            sep[pname][f"accuracy_sd_{vname}"] = float(f.Accuracy.std(ddof=0))

    # the danger oracle when rows of the pair that a model cannot tell apart are pooled:
    # every inactive row for a single-timestamp model, the rows before onset for a model
    # that sees the whole past (after the fault window, the past gives the scenario away)
    oracles = {}
    for pname, members in pools.items():
        grp = df["scenario_name"].where(~ph.isin(members), "pair_pooled")
        o = analysis.oracle_sweep(df.assign(scenario_name=grp))
        o.to_csv(OUT / f"oracle_sweep_pair_pooled_{'inactive' if 'inactive' in pname else 'before_onset'}.csv",
                 index=False)
        eta2_pooled, _ = analysis.eta_squared(df["anomaly_severity"], grp)
        oracles[pname] = {"severity_eta_squared": eta2_pooled, "F1": float(o.F1.max()), "k": int(o.loc[o.F1.idxmax(), "k"]),
                          "flagged": list(o.scenario_added.iloc[: int(o.loc[o.F1.idxmax(), "k"])])}

    # does history carry any information about the within-scenario severity residual?
    tr, te = evaluate.holdout(df["run_id"])
    resid_r2 = {}
    for vname in ["single", "window_all"]:
        Xr = X_all[sets[vname]]
        resid = df["anomaly_severity"] - df.groupby("scenario_name")["anomaly_severity"].transform("mean")
        from lightgbm import LGBMRegressor
        m = LGBMRegressor(n_estimators=100, random_state=42, verbose=-1).fit(Xr.iloc[tr], resid.iloc[tr])
        from sklearn.metrics import r2_score
        resid_r2[vname] = float(r2_score(resid.iloc[te], m.predict(Xr.iloc[te])))

    out = {
        "streams_per_run": int(df.groupby("run_id").robot_id.nunique().max()),
        "rows_per_stream": int(df.groupby(temporal.STREAM).size().max()),
        "onset": onset.to_dict("records"),
        "pair_rows_by_phase": ph[ph != "other"].value_counts().to_dict(),
        "pair_separability_xgboost": sep,
        "ceilings_with_pair_pooled": oracles,
        "residual_R2_holdout_lightgbm": resid_r2,
    }
    (OUT / "summary.json").write_text(json.dumps(out, indent=1, default=float))
    print(summ.to_string(index=False))
    print(json.dumps({k: v for k, v in out.items() if k != "onset"}, indent=1, default=float))


if __name__ == "__main__":
    main()
