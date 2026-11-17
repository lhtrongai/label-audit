"""Robotic IoT benchmark: does the perfect anomaly score come from the per-run label or from
the calibration of the nominal scenario?

The archive holds the same 120,000 rows twice: the calibrated file used everywhere else,
where only the normal_navigation rows were aligned to the pilot recordings, and the
uncalibrated file before that step. Four checks, each run on both files where it applies:

1. single-feature rules: the exact best F1 of one threshold on one feature for the
   benchmark's anomaly label (nominal against every fault row), in sample and chosen on
   other runs, and of any rule that reads one feature through 100 quantile bins;
2. inactive rows: can a model tell nominal rows from emergency-stop and obstacle rows
   recorded outside the generator's fault windows, at the same steps, from channels on
   which neither fault acts? Run-grouped CV with a run-permutation null;
3. relabelling: the five pipeline classifiers on the pipeline folds, trained and scored with
   the per-run label and with a per-row label set from the generator windows;
4. the baseline reports shipped in the archive.

    python scripts/iot_provenance.py [--n-perm 100] [--force]

Writes results/iot_provenance/. Fold results of check 3 are cached unless --force.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from robotic_iot import data, evaluate, features, models, provenance, temporal  # noqa: E402

OUT = ROOT / "results" / "iot_provenance"
NOMINAL = temporal.NOMINAL
WINDOWED = list(temporal.GENERATOR_WINDOWS_S)
CLF_METRICS = ["Accuracy", "Precision", "Recall", "F1"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_both():
    raw_cal = data.load(ROOT / data.DEFAULT_CSV)
    raw_unc = data.load_uncalibrated(ROOT / data.UNCALIBRATED_CSV, like=raw_cal)
    cal, feats = features.prepare(raw_cal)
    unc, feats_u = features.prepare(raw_unc)
    assert feats == feats_u
    return raw_cal, raw_unc, cal, unc, feats


def calibrated_columns(raw_cal, raw_unc):
    """Columns whose values differ between the two files, and the scenarios where they do."""
    out = {}
    for c in raw_unc.columns:
        if c not in raw_cal.columns or not pd.api.types.is_numeric_dtype(raw_unc[c]):
            continue
        diff = ~np.isclose(raw_cal[c].to_numpy(float), raw_unc[c].to_numpy(float), rtol=0, atol=1e-9)
        if diff.any():
            out[c] = sorted(raw_cal.loc[diff, "scenario_name"].unique())
    return out


def row_groups(df, active):
    g = pd.Series("active fault", index=df.index)
    g[df.scenario_name == NOMINAL] = "nominal"
    g[(df.scenario_name != NOMINAL) & (active == 0)] = "inactive fault"
    return g


# ------------------------------------------------------------------ 1. single features


def single_feature_table(df, feats, groups, split, file_tag):
    y = df["anomaly_label"].to_numpy()
    rows = []
    for c in feats:
        x = df[c].to_numpy(float)
        r = provenance.best_threshold(x, y)
        pred = provenance.apply_threshold(x, r)
        rows.append({
            "file": file_tag, "feature": c,
            "calibrated": c in provenance.CALIBRATED + provenance.CALIBRATED_DERIVED,
            "f1_threshold_in_sample": r["f1"], "direction": r["direction"], "threshold": r["threshold"],
            "precision": r["precision"], "recall": r["recall"],
            "f1_threshold_out_of_fold": provenance.threshold_out_of_fold(x, y, split)["f1"],
            "f1_binned_out_of_run": provenance.binned_rule_out_of_group(x, y, df["run_id"]),
            **{f"flagged_share_{g.replace(' ', '_')}": float(pred[(groups == g).to_numpy()].mean())
               for g in ("nominal", "inactive fault", "active fault")},
            "nominal_min": float(x[df.scenario_name == NOMINAL].min()),
            "nominal_max": float(x[df.scenario_name == NOMINAL].max()),
            "fault_min": float(x[df.scenario_name != NOMINAL].min()),
            "fault_max": float(x[df.scenario_name != NOMINAL].max()),
        })
    return pd.DataFrame(rows).sort_values("f1_threshold_in_sample", ascending=False)


# ------------------------------------------------------------------ 2. inactive rows


def inactive_frame(df, step, scen):
    """Rows of one windowed fault outside its window, and nominal rows at the same steps."""
    lo, hi = temporal.GENERATOR_WINDOWS_S[scen]
    t = step / 2.0
    outside = ~((t > lo) & (t < hi))
    m = outside & df.scenario_name.isin([scen, NOMINAL])
    sub = df[m]
    return sub, (sub.scenario_name == scen).astype(int)


def balanced_folds(y, groups):
    """Five run-grouped folds with the same number of runs of each class in every fold."""
    return list(evaluate.balanced_group_folds(groups, y, n_splits=5, seed=42))


def cv_accuracy(X, y, groups, split, make):
    """Mean fold accuracy and pooled out-of-fold AUC of one classifier."""
    acc, proba = [], np.empty(len(y))
    for a, b in split:
        m = make().fit(X.iloc[a], y.iloc[a])
        p = m.predict_proba(X.iloc[b])[:, 1]
        proba[b] = p
        acc.append(float(((p >= 0.5).astype(int) == y.iloc[b].to_numpy()).mean()))
    return float(np.mean(acc)), float(np.std(acc)), float(roc_auc_score(y, proba))


def inactive_checks(cal, unc, feats, step, n_perm):
    signature_free = [c for c in feats if c not in provenance.WINDOW_SIGNATURE]
    calibrated = provenance.CALIBRATED + provenance.CALIBRATED_DERIVED
    sets = {
        "signature-free channels": signature_free,
        "signature-free, calibrated only": [c for c in signature_free if c in calibrated],
        "signature-free, uncalibrated only": [c for c in signature_free if c not in calibrated],
    }
    make = models.classifiers()["LightGBM"]
    rows = []
    for scen in WINDOWED:
        for file_tag, df in (("calibrated", cal), ("uncalibrated", unc)):
            sub, y = inactive_frame(df, step, scen)
            g = sub["run_id"].reset_index(drop=True)
            y = y.reset_index(drop=True)
            split = balanced_folds(y, g)
            for set_name, cols in sets.items():
                if file_tag == "uncalibrated" and set_name != "signature-free channels":
                    continue
                X = sub[cols].reset_index(drop=True)
                acc, sd, auc = cv_accuracy(X, y, g, split, make)

                # folds are rebuilt for every permuted labelling with the same rule, so each
                # test fold keeps two runs of each class; unbalanced folds pull a no-signal
                # classifier below chance (it predicts the training majority)
                def null_score(yp):
                    yp = pd.Series(yp)
                    return cv_accuracy(X, yp, g, balanced_folds(yp, g), make)[0]
                null = provenance.run_permutation_null(null_score, y.to_numpy(), g.to_numpy(), n_perm, seed=0)
                rows.append({"scenario": scen, "file": file_tag, "features": set_name, "n_features": len(cols),
                             "rows": len(sub), "fault_rows": int(y.sum()), "nominal_rows": int((1 - y).sum()),
                             "runs": int(g.nunique()), "chance_accuracy": float(max(y.mean(), 1 - y.mean())),
                             "accuracy": acc, "accuracy_sd": sd, "auc": auc,
                             "null_mean": float(null.mean()), "null_max": float(null.max()),
                             "null_q95": float(np.quantile(null, 0.95)), "n_perm": n_perm,
                             "p_permutation": provenance.permutation_p(acc, null)})
                log(f"inactive {scen} {file_tag} {set_name}: accuracy {acc:.4f}, null max {null.max():.4f}")
    return pd.DataFrame(rows), sets


# ------------------------------------------------------------------ 3. relabelling


def relabel_cv(cal, unc, feats, active, split, force):
    path = OUT / "relabel_folds.csv"
    if path.exists() and not force:
        log("relabel folds: cached")
        return pd.read_csv(path)
    parts = []
    inactive = ((cal.scenario_name != NOMINAL) & (active == 0)).to_numpy()
    for file_tag, df in (("calibrated", cal), ("uncalibrated", unc)):
        for label_tag, y in (("per run", df["anomaly_label"]), ("per row", active)):
            for name, make in models.classifiers().items():
                for k, (a, b) in enumerate(split):
                    t0 = time.time()
                    m = make().fit(df[feats].iloc[a], y.iloc[a])
                    p = m.predict(df[feats].iloc[b])
                    s = evaluate.classification_scores(y.iloc[b], p, "binary")
                    truth = evaluate.classification_scores(active.iloc[b], p, "binary")
                    parts.append({"file": file_tag, "label": label_tag, "model": name, "fold": k + 1,
                                  "n_train": len(a), "n_test": len(b), **s,
                                  "F1_against_per_row": truth["F1"],
                                  "flagged_share_inactive": float(p[inactive[b]].mean()),
                                  "flagged_share_nominal": float(p[(df.scenario_name.iloc[b] == NOMINAL).to_numpy()].mean()),
                                  "time_s": time.time() - t0})
                log(f"relabel {file_tag} / {label_tag} / {name}: done")
    out = pd.DataFrame(parts)
    out.to_csv(path, index=False)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-perm", type=int, default=100)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    raw_cal, raw_unc, cal, unc, feats = load_both()
    step = temporal.add_step(cal)
    active = temporal.fault_active(cal, step)
    groups = row_groups(cal, active)

    # what the calibration changed, and checks of the generator windows
    changed = calibrated_columns(raw_cal, raw_unc)
    assert set(changed) == set(provenance.CALIBRATED), changed
    assert all(v == [NOMINAL] for v in changed.values())
    stop = cal.scenario_name == "emergency_stop"
    assert (cal.loc[stop, "emergency_stop_event"] == active[stop]).all()
    onset = pd.read_csv(ROOT / "results" / "temporal" / "onset_profile.csv").set_index("scenario")
    for scen in WINDOWED:
        steps = np.flatnonzero(active[cal.scenario_name == scen].groupby(step[cal.scenario_name == scen]).max())
        assert steps.min() == onset.loc[scen, "first_active_step"] and steps.max() == onset.loc[scen, "last_active_step"]
    log("calibrated columns and generator windows checked")

    # the pipeline folds of the anomaly task (same rows and order in both files)
    split = evaluate.folds("classification", cal["anomaly_label"], cal["run_id"])

    # 1. single-feature rules
    sf = pd.concat([single_feature_table(cal, feats, groups, split, "calibrated"),
                    single_feature_table(unc, feats, groups, split, "uncalibrated")], ignore_index=True)
    sf.to_csv(OUT / "single_feature_sweep.csv", index=False)
    log("single-feature sweep written")

    # 2. inactive rows against nominal rows
    ina, sets = inactive_checks(cal, unc, feats, step, args.n_perm)
    ina.to_csv(OUT / "inactive_vs_nominal.csv", index=False)

    # 3. relabelling
    rf = relabel_cv(cal, unc, feats, active, split, args.force)
    metrics = CLF_METRICS + ["F1_against_per_row", "flagged_share_inactive", "flagged_share_nominal"]
    summ = rf.groupby(["file", "label", "model"], sort=False)[metrics].agg(["mean", "std"])
    summ.columns = [f"{m}_{s}" for m, s in summ.columns]
    # fold SD as in the pipeline tables (population SD over the five folds)
    for m in metrics:
        summ[f"{m}_std"] = rf.groupby(["file", "label", "model"], sort=False)[m].std(ddof=0).to_numpy()
    summ = summ.reset_index()
    summ.to_csv(OUT / "relabel_summary.csv", index=False)

    # 4. baseline reports shipped in the archive (generator stage, random row split)
    rep = ROOT / data.DEFAULT_ROOT / "extracted" / "robotic_iot_pilot_real_calibrated_with_jetson" / "reports"
    binrep = pd.read_csv(rep / "baseline_binary_results.csv").set_index("model")
    mc = pd.read_csv(rep / "baseline_multiclass_report.csv", index_col=0)

    cal_sf = sf[sf.file == "calibrated"].set_index("feature")
    unc_sf = sf[sf.file == "uncalibrated"].set_index("feature")
    perfect = cal_sf[cal_sf.f1_threshold_in_sample == 1.0].index.tolist()
    P = int(cal.anomaly_label.sum())
    out = {
        "n_rows": len(cal), "n_fault_rows": P, "n_nominal_rows": int((cal.anomaly_label == 0).sum()),
        "calibrated_columns": sorted(changed), "n_calibrated_columns": len(changed),
        "per_row_positive_rows": int(active.sum()),
        "inactive_fault_rows": int((groups == "inactive fault").sum()),
        "inactive_rows_by_scenario": {s: int(((groups == "inactive fault") & (cal.scenario_name == s)).sum())
                                      for s in WINDOWED},
        "flag_all_f1_per_run": 2 * P / (len(cal) + P),
        "single_feature": {
            "features_with_threshold_f1_one": perfect,
            "nominal_range": {c: [cal_sf.loc[c, "nominal_min"], cal_sf.loc[c, "nominal_max"]] for c in perfect},
            "fault_range": {c: [cal_sf.loc[c, "fault_min"], cal_sf.loc[c, "fault_max"]] for c in perfect},
            "best_uncalibrated_file": {"feature": unc_sf.f1_threshold_in_sample.idxmax(),
                                       "f1": float(unc_sf.f1_threshold_in_sample.max()),
                                       "f1_out_of_fold": float(unc_sf.loc[unc_sf.f1_threshold_in_sample.idxmax(),
                                                                          "f1_threshold_out_of_fold"])},
            "best_uncalibrated_file_binned": {"feature": unc_sf.f1_binned_out_of_run.idxmax(),
                                              "f1": float(unc_sf.f1_binned_out_of_run.max())},
            "calibrated_features_binned_f1": cal_sf.loc[cal_sf.calibrated, "f1_binned_out_of_run"].to_dict(),
        },
        "inactive_feature_sets": sets,
        "zenodo_reports_random_row_split": {
            "binary_random_forest": binrep.loc["Random Forest"].to_dict(),
            "binary_logistic_regression": binrep.loc["Logistic Regression"].to_dict(),
            "multiclass_macro_f1": float(mc.loc["macro avg", "f1-score"]),
            "multiclass_accuracy": float(mc.loc["accuracy", "f1-score"]),
            "multiclass_test_rows": int(mc.loc["macro avg", "support"]),
        },
    }
    (OUT / "summary.json").write_text(json.dumps(out, indent=1, default=float))
    pd.set_option("display.width", 250)
    print(sf[sf.file == "calibrated"].head(12).round(4).to_string(index=False))
    print(ina.round(4).to_string(index=False))
    print(summ[["file", "label", "model", "F1_mean", "F1_std", "F1_against_per_row_mean",
                "flagged_share_inactive_mean", "flagged_share_nominal_mean"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
