"""Robotic IoT benchmark: is the danger label informative within a scenario, and how do
the ceiling and the best model move with the danger threshold?

The generator draws severity as the scenario's default level plus N(0, 0.035), row by
row and independently of the telemetry, and danger is severity above a threshold
(0.7 in the pipeline). Two checks:

1. within-scenario test: in each of the four scenarios whose severity straddles 0.7, an
   XGBoost classifier predicts danger from the 29 single-row features under five-fold
   CV grouped by run; its pooled out-of-fold AUC is compared with a null in which the
   label is shuffled within each run (the per-run danger counts are kept);
2. threshold sweep: for thresholds 0.60 to 0.80 the sorted-sweep ceiling over scenario
   cells (in sample and chosen on other runs) and the flag-every-row score; at 0.60,
   0.65, 0.70, 0.75 and 0.80 the five pipeline classifiers under run-grouped CV.

    python scripts/iot_danger.py [--n-perm 100] [--force]

Writes results/iot_danger/. Fold results of the threshold sweep are cached unless --force.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from label_audit import oracle_f1_out_of_group, oracle_f1_sweep  # noqa: E402
from robotic_iot import analysis, data, evaluate, features, models, temporal  # noqa: E402

OUT = ROOT / "results" / "iot_danger"
GRID = np.round(np.arange(0.60, 0.8001, 0.01), 2)
MODEL_THRESHOLDS = (0.60, 0.65, 0.70, 0.75, 0.80)
WITHIN_MODEL = "XGBoost"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def oof_proba(X, y, split, make):
    p = np.empty(len(y))
    for a, b in split:
        m = make().fit(X.iloc[a], y.iloc[a])
        p[b] = m.predict_proba(X.iloc[b])[:, 1]
    return p


def shuffle_within(y: np.ndarray, groups: np.ndarray, rng) -> np.ndarray:
    out = y.copy()
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        out[idx] = y[rng.permutation(idx)]
    return out


def within_scenario(df, feats, n_perm):
    make = models.classifiers()[WITHIN_MODEL]
    rows = []
    for scen in analysis.BOUNDARY_SCENARIOS:
        sub = df[df.scenario_name == scen].reset_index(drop=True)
        y = sub["severity_high"]
        g = sub["run_id"]
        split = evaluate.folds("classification", y, g)
        X = sub[feats]
        p = oof_proba(X, y, split, make)
        auc = roc_auc_score(y, p)
        pred = (p >= 0.5).astype(int)
        rng = np.random.default_rng(0)
        null = np.empty(n_perm)
        for i in range(n_perm):
            yp = pd.Series(shuffle_within(y.to_numpy(), g.to_numpy(), rng))
            null[i] = roc_auc_score(yp, oof_proba(X, yp, split, make))
        rate = float(y.mean())
        rows.append({
            "scenario": scen, "rows": len(sub), "runs": int(g.nunique()), "danger_rate": rate,
            "auc": float(auc), "null_mean": float(null.mean()), "null_sd": float(null.std(ddof=1)),
            "null_q025": float(np.quantile(null, 0.025)), "null_q975": float(np.quantile(null, 0.975)),
            "n_perm": n_perm, "p_two_sided": float((1 + np.sum(np.abs(null - 0.5) >= abs(auc - 0.5))) / (1 + n_perm)),
            "f1_model": float(f1_score(y, pred, zero_division=0)),
            "f1_flag_all": 2 * rate / (1 + rate),
            "model_flags_share": float(pred.mean()),
        })
        log(f"within {scen}: AUC {auc:.4f}, null {null.mean():.4f} +- {null.std(ddof=1):.4f}")
    return pd.DataFrame(rows)


def ceiling_grid(df):
    """Scenario-cell ceiling per threshold, and the same with the emergency-stop and
    obstacle rows outside the generator windows pooled into one cell (a single row
    cannot tell those two apart, results/temporal/summary.json)."""
    active = temporal.fault_active(df)
    pair = df.scenario_name.isin(list(temporal.GENERATOR_WINDOWS_S)) & (active == 0)
    pooled = df["scenario_name"].where(~pair, "pair_inactive_pooled")
    rows = []
    for t in GRID:
        y = (df["anomaly_severity"] > t).astype(int)
        o = oracle_f1_sweep(y, df["scenario_name"])
        out = oracle_f1_out_of_group(y, df["scenario_name"], df["run_id"])
        op = oracle_f1_sweep(y, pooled)
        rate = float(y.mean())
        mixed = int((y.groupby(df["run_id"]).nunique() > 1).sum())
        rows.append({"threshold": float(t), "positive_rate": rate, "mixed_runs": mixed,
                     "ceiling_f1": o.best_f1, "ceiling_k": o.best_k,
                     "flagged": ",".join(o.flagged_levels), "ceiling_f1_out_of_run": out["f1"],
                     "ceiling_f1_pair_inactive_pooled": op.best_f1,
                     "flag_all_f1": 2 * rate / (1 + rate)})
    return pd.DataFrame(rows)


def models_by_threshold(df, feats, force):
    path = OUT / "threshold_folds.csv"
    if path.exists() and not force:
        log("threshold folds: cached")
        return pd.read_csv(path)
    parts = []
    for t in MODEL_THRESHOLDS:
        y = (df["anomaly_severity"] > t).astype(int)
        split = evaluate.folds("classification", y, df["run_id"])
        f = evaluate.run_cv(models.classifiers(), df[feats], y, split, "classification", "binary")
        f["threshold"] = t
        parts.append(f)
        log(f"threshold {t:.2f}: done")
    out = pd.concat(parts, ignore_index=True)
    out.to_csv(path, index=False)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-perm", type=int, default=100)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    df, feats = features.prepare(data.load(ROOT / data.DEFAULT_CSV))

    grid = ceiling_grid(df)
    grid.to_csv(OUT / "ceiling_by_threshold.csv", index=False)
    log("ceiling grid written")

    folds = models_by_threshold(df, feats, args.force)
    summ = (folds.groupby(["threshold", "model"])["F1"].agg(["mean", lambda s: s.std(ddof=0)])
            .rename(columns={"mean": "F1_mean", "<lambda_0>": "F1_sd"}).reset_index())
    summ.to_csv(OUT / "models_by_threshold.csv", index=False)
    best = summ.loc[summ.groupby("threshold")["F1_mean"].idxmax()].set_index("threshold")
    sweep = grid.set_index("threshold").loc[list(MODEL_THRESHOLDS)]
    table = pd.DataFrame({
        "positive_rate": sweep.positive_rate, "flag_all_f1": sweep.flag_all_f1,
        "ceiling_f1": sweep.ceiling_f1, "ceiling_k": sweep.ceiling_k, "flagged": sweep.flagged,
        "ceiling_f1_out_of_run": sweep.ceiling_f1_out_of_run,
        "ceiling_f1_pair_inactive_pooled": sweep.ceiling_f1_pair_inactive_pooled,
        "best_model": best.model, "best_f1": best.F1_mean, "best_f1_sd": best.F1_sd,
    })
    table["gap"] = table.ceiling_f1 - table.best_f1
    table["gap_to_pooled"] = table.ceiling_f1_pair_inactive_pooled - table.best_f1
    table.reset_index().to_csv(OUT / "threshold_sweep.csv", index=False)

    # check the pipeline numbers at 0.7
    pipe = pd.read_csv(ROOT / "results" / "iot_pipeline" / "cv_summary_danger_per_timestamp.csv").set_index("model")
    at07 = summ[summ.threshold == 0.70].set_index("model")
    assert (abs(at07.F1_mean - pipe.F1_mean.reindex(at07.index)) < 1e-9).all(), "0.7 does not reproduce"

    wpath = OUT / "within_scenario.csv"
    if wpath.exists() and not args.force and int(pd.read_csv(wpath).n_perm.iloc[0]) == args.n_perm:
        within = pd.read_csv(wpath)
        log("within-scenario test: cached")
    else:
        within = within_scenario(df, feats, args.n_perm)
        within.to_csv(wpath, index=False)

    out = {
        "model_within": WITHIN_MODEL, "n_perm": args.n_perm,
        "within_mean_auc": float(within.auc.mean()),
        "within_auc_range": [float(within.auc.min()), float(within.auc.max())],
        "within_min_p": float(within.p_two_sided.min()),
        "threshold_grid": [float(GRID.min()), float(GRID.max())],
        "max_gap_over_model_thresholds": float(table.gap.max()),
        "min_gap_over_model_thresholds": float(table.gap.min()),
        "best_below_ceiling_everywhere": bool((table.gap > 0).all()),
        "gap_to_pooled_range": [float(table.gap_to_pooled.min()), float(table.gap_to_pooled.max())],
    }
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))
    pd.set_option("display.width", 250)
    print(within.round(4).to_string(index=False))
    print(table.round(4).to_string())
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
