"""SKAB: tuned supervised baselines with windowed features, under the elapsed-time rule's protocol.

Usage: python -I scripts/skab_supervised_tuned.py SKAB_DIR

Protocol of the elapsed-time rule: test rows only (after the first 400 rows of each file),
leave one experiment out, predictions pooled over the 34 folds and scored once by F1.

Features, computed per file over all its rows in time order and causally (each row sees
itself and earlier rows only): the eight sensors; their changes over 1 and 5 rows; and
their rolling mean and standard deviation over 10, 30 and 120 rows. A second set adds the
elapsed time.

Models and tuning: two families, LightGBM and a random forest, each with a small grid.
Inside every outer fold, the 33 training experiments are split into three groups of
experiments (GroupKFold); every grid point is fitted on two and predicts the third, and
the grid point and decision threshold with the best pooled inner F1 are chosen. The chosen
configuration is refitted on the 33 experiments and applied to the held-out experiment at
the chosen threshold. Nothing is chosen on the held-out experiment.

Optional further arguments name the feature sets to run (each set can run in its own
process; its results go to results/skab_supervised_tuned_<set>.json and
merge_parts() joins them); an argument --families=RandomForest,LightGBM limits the model
families. The pooled predictions of every run are saved per row (experiment, row in
file) to results/skab_supervised_tuned_pred_<set>_<family>.csv, for paired comparisons.

Writes results/skab_supervised_tuned.json.
"""

from __future__ import annotations

import json
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from audit_skab import load  # noqa: E402
from skab_published_predictions import f1  # noqa: E402
from skab_sensor_clock import SENSORS  # noqa: E402

DIFFS, WINDOWS = (1, 5), (10, 30, 120)
GRID = {
    "LightGBM": [dict(n_estimators=150, num_leaves=l, learning_rate=0.1, min_child_samples=m)
                 for l, m in product((15, 63), (20, 200))],
    "RandomForest": [dict(n_estimators=100, max_depth=d, min_samples_leaf=s, max_features="sqrt", max_samples=0.5)
                     for d, s in product((None, 12), (1, 20))],
}
THRESHOLDS = np.round(np.arange(0.1, 0.91, 0.05), 2)


def make(family, params):
    if family == "LightGBM":
        return LGBMClassifier(random_state=0, verbose=-1, n_jobs=1, **params)
    return RandomForestClassifier(random_state=0, n_jobs=1, **params)


def windowed(d: pd.DataFrame) -> pd.DataFrame:
    g = d.groupby("experiment", sort=False)[SENSORS]
    parts = [d[SENSORS]]
    for k in DIFFS:
        parts.append(g.diff(k).fillna(0.0).add_suffix(f"__d{k}"))
    for w in WINDOWS:
        r = g.rolling(w, min_periods=1)
        parts.append(r.mean().reset_index(level=0, drop=True).add_suffix(f"__m{w}"))
        parts.append(r.std().reset_index(level=0, drop=True).fillna(0.0).add_suffix(f"__s{w}"))
    return pd.concat(parts, axis=1).loc[d.index]


def best_threshold(y, p):
    scores = [f1(y, (p >= t).astype(int)) for t in THRESHOLDS]
    k = int(np.argmax(scores))
    return float(THRESHOLDS[k]), float(scores[k])


def main(skab: str, only: list[str] | None = None, families: list[str] | None = None) -> dict:
    d = load(Path(skab) / "data")
    d = d.sort_values(["experiment", "elapsed_s"]).reset_index(drop=True)
    F = windowed(d)
    sets = {"sensors_windowed": F, "sensors_windowed_plus_time": F.assign(elapsed_s=d["elapsed_s"])}
    if only:
        sets = {k: v for k, v in sets.items() if k in only}
    test = d["test_part"].to_numpy()
    y_all = d["anomaly"].to_numpy().astype(int)
    exp_all = d["experiment"].astype(str).to_numpy()
    exps = np.unique(exp_all[test])
    out = {"n_test_rows": int(test.sum()), "experiments": int(len(exps)), "features": {k: v.shape[1] for k, v in sets.items()},
           "grid": GRID, "thresholds": [float(THRESHOLDS[0]), float(THRESHOLDS[-1])], "results": {}}
    for set_name, X_all in sets.items():
        X = X_all.to_numpy()[test]
        y, exp = y_all[test], exp_all[test]
        for family, grid in GRID.items():
            if families and family not in families:
                continue
            t0 = time.time()
            pred = np.zeros(len(y), dtype=int)
            chosen = []
            for e in exps:
                tr, te = exp != e, exp == e
                inner = GroupKFold(n_splits=3)
                oof = np.zeros((len(grid), tr.sum()))
                Xtr, ytr, gtr = X[tr], y[tr], exp[tr]
                for a, b in inner.split(Xtr, ytr, gtr):
                    for j, params in enumerate(grid):
                        oof[j, b] = make(family, params).fit(Xtr[a], ytr[a]).predict_proba(Xtr[b])[:, 1]
                fits = [best_threshold(ytr, oof[j]) for j in range(len(grid))]
                j = int(np.argmax([s for _, s in fits]))
                thr = fits[j][0]
                m = make(family, grid[j]).fit(Xtr, ytr)
                pred[te] = (m.predict_proba(X[te])[:, 1] >= thr).astype(int)
                chosen.append({"experiment": e, "grid_index": j, "threshold": thr, "inner_f1": fits[j][1]})
            res = {"pooled_f1": f1(y, pred), "minutes": round((time.time() - t0) / 60, 1),
                   "grid_index_counts": pd.Series([c["grid_index"] for c in chosen]).value_counts().sort_index().to_dict(),
                   "threshold_counts": pd.Series([c["threshold"] for c in chosen]).value_counts().sort_index().to_dict()}
            res["grid_index_counts"] = {int(k): int(v) for k, v in res["grid_index_counts"].items()}
            res["threshold_counts"] = {str(k): int(v) for k, v in res["threshold_counts"].items()}
            out["results"][f"{set_name}|{family}"] = res
            # keep the per-row predictions for paired comparisons (for example a bootstrap by experiment)
            keys = d.loc[test, ["experiment", "row_in_file"]].reset_index(drop=True)
            keys.assign(pred=pred).to_csv(ROOT / "results" / f"skab_supervised_tuned_pred_{set_name}_{family}.csv",
                                          index=False)
            print(set_name, family, res, flush=True)
            if not families:
                target = ROOT / "results" / ("skab_supervised_tuned.json" if not only
                                             else f"skab_supervised_tuned_{'_'.join(only)}.json")
                target.write_text(json.dumps(out, indent=1) + "\n")
    return out


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    fam = [a.split("=", 1)[1].split(",") for a in sys.argv[2:] if a.startswith("--families=")]
    sets = [a for a in sys.argv[2:] if not a.startswith("--")]
    main(sys.argv[1], sets or None, fam[0] if fam else None)


def merge_parts():
    """Join the per-set result files into results/skab_supervised_tuned.json."""
    out = None
    for f in sorted((ROOT / "results").glob("skab_supervised_tuned_*.json")):
        part = json.loads(f.read_text())
        if out is None:
            out = part
        else:
            out["features"].update(part["features"])
            out["results"].update(part["results"])
    (ROOT / "results" / "skab_supervised_tuned.json").write_text(json.dumps(out, indent=1) + "\n")
    return out
