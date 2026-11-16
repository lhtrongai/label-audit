"""Corrected resampled t-tests for every comparison the robotic IoT text makes.

Each comparison is scored on three repeats of five-fold run-grouped CV (15 resamples).
Repeat 1 uses the course folds (seed 42), so its means are the reported numbers; repeats
2 and 3 use seeds 43 and 44. Severity repeats stratify runs by scenario so that every
fold keeps two runs per scenario, as the course folds do (see evaluate.folds). Both sides of a paired comparison always see the same folds.
Comparisons against a fixed number (a published baseline, a ceiling) use the one-sample
form of the same test. p-values are Holm-adjusted within each task; the unadjusted
value from the five course folds alone (4 degrees of freedom) is reported next to it.

    python scripts/paired_tests.py [--repeats 3] [--force]

Writes results/paired/. Fold results are cached per repeat.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, r2_score
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from robotic_iot import data, evaluate, features, models, paired_tests, temporal  # noqa: E402

OUT = ROOT / "results" / "paired"
SEEDS = [42, 43, 44, 45, 46]
BASELINE = {"severity": 0.8406, "scenario": 0.9267}  # published baseline (dataset descriptor)
TASKS = {
    "severity": ("anomaly_severity", "regression", None, "R2"),
    "scenario": ("scenario_code", "classification", "macro", "F1"),
    "danger_per_timestamp": ("severity_high", "classification", "binary", "F1"),
}


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def lookup_rows(df, base, task, split, oracle_subset):
    """The scenario classifier plus a lookup, scored on the folds of the danger or
    severity task, so it can be paired with the direct models."""
    le = LabelEncoder().fit(df["scenario_name"])
    rows = []
    for k, (a, b) in enumerate(split):
        t0 = time.time()
        clf = XGBClassifier(n_estimators=100, random_state=42, tree_method="hist", verbosity=0)
        clf.fit(df[base].iloc[a], le.transform(df["scenario_name"].iloc[a]))
        proba = clf.predict_proba(df[base].iloc[b])
        test = df.iloc[b]
        if task == "danger_per_timestamp":
            pred = np.isin(le.classes_[proba.argmax(1)], oracle_subset)
            s = evaluate.classification_scores(test["severity_high"], pred, "binary")
            name = "scenario classifier + lookup"
        else:
            mu = df.iloc[a].groupby("scenario_name")["anomaly_severity"].mean().reindex(le.classes_)
            s = evaluate.regression_scores(test["anomaly_severity"], proba @ mu.to_numpy())
            name = "scenario posterior x mean severity"
        rows.append({"model": name, "fold": k + 1, "n_train": len(a), "n_test": len(b), **s,
                     "time_s": time.time() - t0})
    return pd.DataFrame(rows)


def repeat_from_caches(df, base, oracle_subset):
    """Repeat 1 uses the course folds: reuse the fold results of reproduce_course.py and
    temporal_window.py instead of refitting, and fit only the lookups."""
    cdir, tpath = ROOT / "results" / "course" / "cv", ROOT / "results" / "temporal" / "cv_folds.csv"
    if not all((cdir / f"{t}.csv").exists() for t in TASKS) or not tpath.exists():
        return None
    tf = pd.read_csv(tpath)
    parts = []
    for task, (target, kind, _, _) in TASKS.items():
        f = pd.read_csv(cdir / f"{task}.csv")
        g = tf[(tf.task == task) & (tf.features != "single")].copy()
        g["model"] = g["model"] + " + " + g["features"]
        f = pd.concat([f, g.drop(columns=["task", "features", "n_features"])])
        if task != "scenario":
            split = evaluate.folds("regression" if kind == "regression" else "classification",
                                   df[target], df["run_id"])
            f = pd.concat([f, lookup_rows(df, base, task, split, oracle_subset)])
        f["task"] = task
        parts.append(f)
    out = pd.concat(parts, ignore_index=True)
    out["repeat"] = 1
    log("seed 42: assembled from the course and temporal results")
    return out


def run_repeat(df, base, X_hist, seed, oracle_subset, only=None):
    if seed == SEEDS[0] and only is None:
        cached = repeat_from_caches(df, base, oracle_subset)
        if cached is not None:
            return cached
    parts = []
    for task, (target, kind, avg, _) in TASKS.items():
        if only and task not in only:
            continue
        split = evaluate.folds("regression" if kind == "regression" else "classification",
                               df[target], df["run_id"], seed=seed, strata=df["scenario_code"])
        mk = models.regressors() if kind == "regression" else models.classifiers()
        if task == "scenario":
            mk["KNN_unscaled"] = models.knn_unscaled()
        f = evaluate.run_cv(mk, df[base], df[target], split,
                            "regression" if kind == "regression" else "classification", avg or "binary")
        sets = {"window": base + [c for c in X_hist if not c.endswith("__mean_all")],
                "window_all": base + list(X_hist.columns)}
        X = pd.concat([df[base], X_hist], axis=1)
        for v, cols in sets.items():
            g = evaluate.run_cv({m: mk[m] for m in ["XGBoost", "LightGBM"]}, X[cols], df[target], split,
                                "regression" if kind == "regression" else "classification", avg or "binary")
            g["model"] = g["model"] + f" + {v}"
            f = pd.concat([f, g])
        if task != "scenario":
            f = pd.concat([f, lookup_rows(df, base, task, split, oracle_subset)])
        f["task"] = task
        parts.append(f)
        log(f"seed {seed} {task} done")
    out = pd.concat(parts, ignore_index=True)
    out["repeat"] = SEEDS.index(seed) + 1
    return out


def comparisons(task, best):
    """(a, b) pairs and (a, constant) checks named in the text, for one task."""
    others = {"severity": ["RandomForest", "XGBoost", "LinearRegression", "Ridge"],
              "scenario": ["LightGBM", "RandomForest", "LogisticRegression", "KNN"],
              "danger_per_timestamp": ["RandomForest", "LightGBM", "KNN", "LogisticRegression"]}[task]
    pairs = [(best, o, "best model vs another model") for o in others if o != best]
    for m in ["XGBoost", "LightGBM"]:
        pairs += [(f"{m} + window", m, "history vs single timestamp"),
                  (f"{m} + window_all", m, "history vs single timestamp"),
                  (f"{m} + window_all", f"{m} + window", "whole past vs fixed windows")]
    if task == "severity":
        pairs += [("LinearRegression", "Ridge", "linear vs ridge"),
                  ("scenario posterior x mean severity", best, "lookup vs direct model")]
    if task == "scenario":
        pairs += [("KNN", "KNN_unscaled", "scaler vs no scaler")]
    if task == "danger_per_timestamp":
        pairs += [("scenario classifier + lookup", best, "lookup vs direct model")]
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--refit-task", action="append", default=None,
                    help="refit only this task in the cached repeats (seeds other than 42)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    import json
    course = json.loads((ROOT / "results" / "course" / "summary.json").read_text())
    df, base = features.prepare(data.load(ROOT / data.DEFAULT_CSV))
    df["scenario_code"] = LabelEncoder().fit_transform(df["scenario_name"])
    X_hist = temporal.history_features(df, base, expanding=True)

    folds = []
    for seed in SEEDS[: args.repeats]:
        p = OUT / f"folds_seed{seed}.csv"
        if p.exists() and args.refit_task and seed != SEEDS[0]:
            old = pd.read_csv(p)
            new = run_repeat(df, base, X_hist, seed, course["oracle_subset"], only=args.refit_task)
            f = pd.concat([old[~old.task.isin(args.refit_task)], new], ignore_index=True)
            f.to_csv(p, index=False)
            folds.append(f)
            continue
        if p.exists() and not args.force:
            folds.append(pd.read_csv(p))
            log(f"seed {seed}: cached")
            continue
        f = run_repeat(df, base, X_hist, seed, course["oracle_subset"])
        f.to_csv(p, index=False)
        folds.append(f)
    allf = pd.concat(folds, ignore_index=True)
    allf.to_csv(OUT / "all_folds.csv", index=False)

    rows = []
    ceilings = {"severity": course["eta_squared"], "danger_per_timestamp": course["oracle_best_F1"]}
    for task, (_, kind, _, metric) in TASKS.items():
        t = allf[allf.task == task]
        r1 = t[t.repeat == 1]
        course_models = list(models.regressors() if kind == "regression" else models.classifiers())
        best = r1[r1.model.isin(course_models)].groupby("model")[metric].mean().idxmax()
        tests = []
        for a, b, kind_ in comparisons(task, best):
            for frame, tag in [(t, "all"), (r1, "course")]:
                r = paired_tests.compare(frame, a, b, metric)
                tests.append({"task": task, "comparison": kind_, **r, "resamples": tag})
        if task == "severity":
            for frame, tag in [(t, "all"), (r1, "course")]:
                r = paired_tests.compare(frame, "RandomForest", best, "MAE")
                tests.append({"task": task, "comparison": "MAE, RandomForest vs best R2 model", **r,
                              "resamples": tag})
        for const, what in [(BASELINE.get(task), "best vs published baseline"),
                            (ceilings.get(task), "best vs ceiling")]:
            if const is None:
                continue
            for frame, tag in [(t, "all"), (r1, "course")]:
                r = paired_tests.against_constant(frame, best, const, metric)
                tests.append({"task": task, "comparison": what, **r, "resamples": tag})
        tt = pd.DataFrame(tests)
        for tag in ["all", "course"]:
            m = tt.resamples == tag
            tt.loc[m, "p_holm"] = paired_tests.holm(tt.loc[m, "p"])
        rows.append(tt)
    res = pd.concat(rows, ignore_index=True)
    res.to_csv(OUT / "tests_long.csv", index=False)
    wide = res[res.resamples == "all"].drop(columns="resamples").merge(
        res[res.resamples == "course"][["task", "a", "b", "metric", "mean_diff", "p", "p_holm"]],
        on=["task", "a", "b", "metric"], suffixes=("", "_course_folds"))
    wide.to_csv(OUT / "tests.csv", index=False)
    pd.set_option("display.width", 250)
    print(wide[["task", "a", "b", "metric", "mean_diff", "ci95_low", "ci95_high", "p", "p_holm",
                "p_course_folds"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
