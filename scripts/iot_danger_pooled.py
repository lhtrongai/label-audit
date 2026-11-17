"""Robotic IoT danger label: pooled out-of-fold F1 against the pooled ceiling, and per-fold ceilings.

Usage: python scripts/iot_danger_pooled.py

The danger table reports the mean over five folds of each model's F1 beside a ceiling
computed once on all rows. F1 is not additive, so a fold mean and a pooled ceiling are not
on the same footing. This script refits the five pipeline classifiers on the pipeline folds,
pools their out-of-fold predictions and scores them once, and computes, for every fold,
the scenario oracle on that fold's test rows (in sample) and the oracle whose flagged
scenarios are chosen on the training folds (out of fold). It reports how often a model's
fold F1 passes its fold's ceilings.

Writes results/iot_danger_pooled.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from label_audit import oracle_f1_sweep  # noqa: E402
from robotic_iot import data, evaluate, features, models  # noqa: E402


def f1(y, p):
    return float(2 * (y & p).sum() / (y.sum() + p.sum()))


def main() -> dict:
    df, feats = features.prepare(data.load(ROOT / data.DEFAULT_CSV))
    y = df["severity_high"].to_numpy().astype(int)
    scen = df["scenario_name"]
    split = evaluate.folds("classification", df["severity_high"], df["run_id"])
    pooled_oracle = oracle_f1_sweep(y, scen)
    fold_in, fold_out, oof_oracle = [], [], np.zeros(len(y), dtype=int)
    for a, b in split:
        fold_in.append(oracle_f1_sweep(y[b], scen.iloc[b]).best_f1)
        chosen = oracle_f1_sweep(y[a], scen.iloc[a]).flagged_levels
        p = scen.iloc[b].isin(chosen).to_numpy().astype(int)
        oof_oracle[b] = p
        fold_out.append(f1(y[b], p))
    out = {"pooled_in_sample_ceiling": pooled_oracle.best_f1, "pooled_out_of_fold_oracle": f1(y, oof_oracle),
           "fold_in_sample_ceilings": fold_in, "fold_out_of_fold_oracle": fold_out, "models": {}}
    for name, make in models.classifiers().items():
        pred = np.zeros(len(y), dtype=int)
        per_fold = []
        for k, (a, b) in enumerate(split):
            p = make().fit(df[feats].iloc[a], y[a]).predict(df[feats].iloc[b]).astype(int)
            pred[b] = p
            per_fold.append(f1(y[b], p))
        out["models"][name] = {"pooled_oof_f1": f1(y, pred), "fold_mean_f1": float(np.mean(per_fold)), "fold_f1": per_fold,
                               "folds_above_in_sample_ceiling": int(sum(s > c for s, c in zip(per_fold, fold_in))),
                               "folds_above_out_of_fold_oracle": int(sum(s > c for s, c in zip(per_fold, fold_out)))}
        print(name, out["models"][name], flush=True)
    out["best_pooled_model"] = max(out["models"], key=lambda k: out["models"][k]["pooled_oof_f1"])
    (ROOT / "results" / "iot_danger_pooled.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


if __name__ == "__main__":
    r = main()
    print({k: r[k] for k in ("pooled_in_sample_ceiling", "pooled_out_of_fold_oracle", "fold_in_sample_ceilings", "best_pooled_model")})
