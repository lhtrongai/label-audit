"""Rebuild every course-version result of the robotic IoT case study from the raw dataset.

    python scripts/reproduce_course.py            # download if needed, run all, check
    python scripts/reproduce_course.py --force    # refit models even if fold results exist

Outputs go to results/course/. Fold-level CV results are cached in results/course/cv/
(one CSV per task) and reused unless --force is given, because the full run fits about
200 models. The last step compares every number with the value printed in the course
paper (scripts/course_paper_numbers.json) and exits with status 1 on any mismatch.
Timings are recorded but not compared: the paper's were measured on a Colab CPU runtime.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import LabelEncoder

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from robotic_iot import analysis, data, evaluate, features, models, sql  # noqa: E402

OUT = ROOT / "results" / "course"
REG_METRICS = ["MAE", "MSE", "RMSE", "R2"]
CLF_METRICS = ["Accuracy", "Precision", "Recall", "F1"]
TASKS = {
    # name: (target column, task kind, averaging)
    "anomaly_per_run": ("anomaly_label", "classification", "binary"),
    "severity": ("anomaly_severity", "regression", None),
    "scenario": ("scenario_code", "classification", "macro"),
    "danger_per_timestamp": ("severity_high", "classification", "binary"),
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def cv_task(df, feats, name, force):
    target, kind, avg = TASKS[name]
    path = OUT / "cv" / f"{name}.csv"
    if path.exists() and not force:
        log(f"cv {name}: cached")
        return pd.read_csv(path)
    log(f"cv {name}: fitting")
    split = evaluate.folds("regression" if kind == "regression" else "classification",
                           df[target], df["run_id"])
    mk = models.regressors() if kind == "regression" else models.classifiers()
    if name == "scenario":
        mk["KNN_unscaled"] = models.knn_unscaled()
    res = evaluate.run_cv(mk, df[feats], df[target], split,
                          "regression" if kind == "regression" else "classification", avg or "binary")
    path.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(path, index=False)
    return res


def fold_positive_rates(df):
    split = evaluate.folds("classification", df["severity_high"], df["run_id"])
    return [float(df["severity_high"].iloc[b].mean()) for _, b in split]


def holdout_task(df, feats, tr, te, name):
    target, kind, avg = TASKS[name]
    mk = models.regressors() if kind == "regression" else models.classifiers()
    if name == "scenario":
        mk["KNN_unscaled"] = models.knn_unscaled()
    X, y = df[feats], df[target]
    rows, cm = [], None
    for m_name, make in mk.items():
        t0 = time.time()
        m = make().fit(X.iloc[tr], y.iloc[tr])
        p = m.predict(X.iloc[te])
        s = (evaluate.regression_scores(y.iloc[te], p) if kind == "regression"
             else evaluate.classification_scores(y.iloc[te], p, avg))
        rows.append({"task": name, "model": m_name, **s, "time_s": time.time() - t0})
        if name == "danger_per_timestamp" and m_name == "XGBoost":
            tn, fp, fn, tp = confusion_matrix(y.iloc[te], p).ravel()
            cm = {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)}
        if name == "scenario" and m_name == "XGBoost":
            absent = sorted(set(y.iloc[tr]) - set(y.iloc[te]))
            cm = {"absent_classes": [int(a) for a in absent],
                  "predicted_absent_class": int(np.isin(p, absent).sum())}
    return pd.DataFrame(rows), cm


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, default=ROOT / data.DEFAULT_CSV)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if not args.csv.exists():
        log("downloading the dataset from Zenodo")
        data.download(ROOT / data.DEFAULT_ROOT)
    df, feats = features.prepare(data.load(args.csv))
    df["scenario_code"] = LabelEncoder().fit_transform(df["scenario_name"])
    OUT.mkdir(parents=True, exist_ok=True)
    res: dict = {"n_rows": len(df), "n_runs": int(df.run_id.nunique()), "n_features": len(feats),
                 "positive_rate_danger": float(df.severity_high.mean())}

    # SQL
    (OUT / "sql").mkdir(exist_ok=True)
    for k, t in sql.run_all(df, ROOT / "sql").items():
        t.to_csv(OUT / "sql" / f"{k}.csv", index=False)
    log("sql done")

    # model-free analyses
    purity = analysis.run_purity(df)
    purity.to_csv(OUT / "label_purity.csv", index=False)
    trans = analysis.label_transitions(df)
    gen = analysis.generator_table(df)
    gen.to_csv(OUT / "severity_generator.csv", index=False)
    eta2, pooled_sd = analysis.eta_squared(df["anomaly_severity"], df["scenario_name"])
    oracle = analysis.oracle_sweep(df)
    oracle.to_csv(OUT / "oracle_sweep.csv", index=False)
    best = oracle.loc[oracle.F1.idxmax()]
    oracle_subset = list(oracle.scenario_added.iloc[: int(best.k)])
    analysis.descriptive(df).to_csv(OUT / "descriptive.csv", index=False)
    analysis.within_scenario_contrast(df).to_csv(OUT / "within_scenario_contrast.csv", index=False)
    res.update({
        "purity": purity.set_index("target").to_dict("index"),
        "transitions_mixed_runs_median": float(trans[trans > 0].median()),
        "closed_form_mae_pp": float(gen.abs_error_pp.mean()),
        "eta_squared": eta2, "pooled_within_sd": pooled_sd,
        "oracle_best_k": int(best.k), "oracle_best_F1": float(best.F1), "oracle_subset": oracle_subset,
        "latency_above_100ms_by_scenario": analysis.outliers_by_scenario(df).to_dict(),
        "mutual_information": analysis.mutual_information(df, feats),
    })
    log("analyses done")

    # hold-out and substitution
    tr, te = evaluate.holdout(df["run_id"])
    res["holdout"] = {
        "train_rows": len(tr), "test_rows": len(te),
        "train_runs": int(df.run_id.iloc[tr].nunique()), "test_runs": int(df.run_id.iloc[te].nunique()),
        "test_positive_rate_danger": float(df.severity_high.iloc[te].mean()),
        "scenarios_in_test": int(df.scenario_name.iloc[te].nunique()),
        "missing_scenarios": sorted(set(df.scenario_name) - set(df.scenario_name.iloc[te])),
        "residual_R2": analysis.residual_r2(df, feats, tr, te),
        "substitution": analysis.substitution(df, feats, tr, te, oracle_subset),
    }
    ho_path = OUT / "holdout_scores.csv"
    if ho_path.exists() and not args.force and (OUT / "holdout_extra.json").exists():
        log("hold-out models: cached")
        res["holdout"].update(json.loads((OUT / "holdout_extra.json").read_text()))
    else:
        tabs, extra = [], {}
        for name in TASKS:
            t, cm = holdout_task(df, feats, tr, te, name)
            tabs.append(t)
            if cm:
                extra[f"{name}_detail"] = cm
            log(f"hold-out {name} done")
        pd.concat(tabs).to_csv(ho_path, index=False)
        (OUT / "holdout_extra.json").write_text(json.dumps(extra, indent=1))
        res["holdout"].update(extra)

    # cross-validation, the reported protocol
    fpr = fold_positive_rates(df)
    res["cv_danger_fold_positive_rates"] = fpr
    summ = {}
    for name, (target, kind, avg) in TASKS.items():
        folds_df = cv_task(df, feats, name, args.force)
        metrics = REG_METRICS if kind == "regression" else CLF_METRICS
        summ[name] = evaluate.summarize(folds_df, metrics, "R2" if kind == "regression" else "F1")
        summ[name].to_csv(OUT / f"cv_summary_{name}.csv", index=False)

    # derived comparisons quoted in the text
    def score(task, model, metric):
        t = summ[task].set_index("model")
        return float(t.loc[model, f"{metric}_mean"])
    best_sev = float(summ["severity"]["R2_mean"].max())
    best_scn = float(summ["scenario"].query("model != 'KNN_unscaled'")["F1_mean"].max())
    best_dng = float(summ["danger_per_timestamp"]["F1_mean"].max())
    res["derived"] = {
        "gap_severity_to_eta2": eta2 - best_sev,
        "gap_scenario_to_1": 1 - best_scn,
        "gap_danger_to_oracle": float(best.F1) - best_dng,
        "linear_over_best_severity_pct": 100 * score("severity", "LinearRegression", "R2") / best_sev,
        "linear_over_baseline_severity_pct": 100 * score("severity", "LinearRegression", "R2") / 0.8406,
        "linear_over_best_scenario_pct": 100 * score("scenario", "LogisticRegression", "F1") / best_scn,
        "linear_over_best_danger_pct": 100 * score("danger_per_timestamp", "LogisticRegression", "F1") / best_dng,
        "scenario_best_minus_baseline": best_scn - 0.9267,
        "scenario_spread_5_models": best_scn - float(summ["scenario"].query("model != 'KNN_unscaled'")["F1_mean"].min()),
        "holdout_minus_cv_severity": float(res["holdout"]["substitution"]["severity_R2_direct"]) - best_sev,
        "holdout_minus_cv_scenario": float(pd.read_csv(ho_path).query("task == 'scenario' and model == 'XGBoost'").F1.iloc[0]) - best_scn,
        "holdout_minus_cv_danger": float(res["holdout"]["substitution"]["danger_F1_direct"]) - best_dng,
        "cv_danger_fold_positive_rate_spread_pp": 100 * (max(fpr) - min(fpr)),
        "holdout_train_minus_test_positive_rate_pp": 100 * abs(float(df.severity_high.iloc[tr].mean()) - float(df.severity_high.iloc[te].mean())),
        "holdout_test_minus_population_positive_rate_pp": 100 * abs(float(df.severity_high.iloc[te].mean()) - float(df.severity_high.mean())),
    }
    res["software"] = {m.__name__: m.__version__ for m in map(__import__, [
        "sklearn", "xgboost", "lightgbm", "pandas", "numpy", "scipy"])}
    (OUT / "summary.json").write_text(json.dumps(res, indent=1, default=float))
    log("all results written")

    sys.path.insert(0, str(ROOT / "scripts"))
    from check_course_numbers import check  # noqa: E402
    return check(OUT, ROOT / "scripts" / "course_paper_numbers.json")


if __name__ == "__main__":
    sys.exit(main())
