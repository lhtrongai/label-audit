"""voraus-AD: do the sensor channels of normal samples identify the setting value?

Usage: python -I scripts/voraus_setting.py PATH/TO/voraus-ad-dataset-100hz.parquet

In voraus-AD the setting value alone separates anomalous from normal samples (the
normal samples carry settings that no anomalous sample carries; check_voraus_metadata.py
reports an oracle F1 of 1). If the channels also identify the setting among normal
samples, where no anomaly acts, a detector can read the setting instead of the anomaly.

Each sample (one recording) is described by the mean and standard deviation of every
channel. A gradient-boosting classifier predicts the setting of the normal samples,
five folds stratified by setting (every sample is its own group), scored by balanced
accuracy and macro-F1, against a null that shuffles the settings across samples and
refits. Two channel sets: every channel, and measured channels only (without the
target_* commands and the computed_* model outputs). The order of the settings along
the sample id is reported, since a setting recorded in one block of time is confounded
with whatever drifts over the recording session.

Writes results/voraus_setting.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
META = ["time", "sample", "anomaly", "category", "setting", "action", "active"]
N_PERM = 50
SEED = 0


def oof(X, y, seed):
    pred = np.empty(len(y), dtype=y.dtype)
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        m = HistGradientBoostingClassifier(max_iter=100, random_state=0).fit(X[a], y[a])
        pred[b] = m.predict(X[b])
    return balanced_accuracy_score(y, pred), f1_score(y, pred, average="macro")


def main(path: str) -> dict:
    f = pq.ParquetFile(path)
    channels = [c for c in f.schema_arrow.names if c not in META]
    meta = f.read(columns=["sample", "anomaly", "setting"]).to_pandas()
    normal_samples = meta.groupby("sample").agg(anomaly=("anomaly", "first"), setting=("setting", "first"),
                                                n_set=("setting", "nunique"))
    assert (normal_samples.n_set == 1).all()
    normal_samples = normal_samples[~normal_samples.anomaly.astype(bool)]
    keep = meta["sample"].isin(normal_samples.index).to_numpy()
    feats = {}
    for c in channels:
        v = f.read(columns=[c]).column(0).to_numpy()[keep].astype(np.float64)
        g = pd.Series(v).groupby(meta["sample"].to_numpy()[keep])
        feats[f"{c}__mean"], feats[f"{c}__std"] = g.mean(), g.std()
    F = pd.DataFrame(feats).loc[normal_samples.index]
    y = normal_samples["setting"].to_numpy()
    order = normal_samples.sort_index()["setting"].to_numpy()
    blocks = int(1 + (order[1:] != order[:-1]).sum())
    out = {"n_normal_samples": int(len(y)), "samples_per_setting": {int(k): int(v) for k, v in
                                                                     pd.Series(y).value_counts().sort_index().items()},
           "setting_blocks_along_sample_id": blocks, "n_permutations": N_PERM, "chance_balanced_accuracy": 1 / len(set(y))}
    measured = [c for c in F.columns if not c.startswith(("target_", "computed_"))]
    rng = np.random.default_rng(SEED)
    for name, cols in (("all_channels", list(F.columns)), ("measured_channels", measured)):
        X = F[cols].to_numpy()
        ba, mf1 = oof(X, y, SEED)
        null = np.array([oof(X, rng.permutation(y), SEED) for _ in range(N_PERM)])
        out[name] = {"n_features": len(cols), "balanced_accuracy": float(ba), "macro_f1": float(mf1),
                     "null_balanced_accuracy_mean": float(null[:, 0].mean()),
                     "null_balanced_accuracy_max": float(null[:, 0].max()),
                     "p_balanced_accuracy": float((1 + (null[:, 0] >= ba).sum()) / (1 + N_PERM)),
                     "null_macro_f1_max": float(null[:, 1].max())}
        print(name, out[name], flush=True)
    (ROOT / "results" / "voraus_setting.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
