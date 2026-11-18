"""Permutation tests whose p-value sat at the floor, rerun with 1,000 draws and a cheap model.

Usage: python -I scripts/perm_floor_1000.py - SHAD_REPO CWRU_12K CWRU_48K VORAUS_PARQUET

The event-free-row and path tests used gradient boosting with 20-100 draws, and every
observed score lay above every draw, so the p-value equals the floor 1/(B+1). Here the
same tests are rerun with 1,000 draws, with a standardized logistic regression (median
imputation for missing values) in place of gradient boosting to keep the cost low. The
observed score of the cheaper model is reported with its own null.

Two companions are run the same way so that every reported pair uses one model: the
robotic IoT test on the same rows before calibration, and the SHAD test restricted to
the series recorded in March and April.

Writes results/perm_floor_1000.json (each test as soon as it finishes).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from label_audit import event_free_test  # noqa: E402

B = 1000
OUT = ROOT / "results" / "perm_floor_1000.json"


def logit():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=2000))


def save(out):
    OUT.write_text(json.dumps(out, indent=1) + "\n")


def record(r):
    return {k: v for k, v in r.to_dict().items() if k != "null"} | {"null_max": float(max(r.null))}


def main(shad_repo, cwru12, cwru48, voraus):
    out = json.loads(OUT.read_text()) if OUT.exists() else {}
    out["n_permutations"] = B
    t0 = time.time()

    if "iot_calibrated_before_window" not in out:
        from robotic_iot import data, features, temporal
        df, feats = features.prepare(data.load(ROOT / data.DEFAULT_CSV))
        t = temporal.add_step(df).to_numpy() / 2.0
        start = min(v[0] for v in temporal.GENERATOR_WINDOWS_S.values())
        pool = df["scenario_name"].isin([temporal.NOMINAL, *temporal.GENERATOR_WINDOWS_S]).to_numpy() & (t <= start)
        r = event_free_test(df[feats].to_numpy(), df["anomaly_label"].to_numpy(), df["run_id"].to_numpy(), pool,
                            n_permutations=B, model=logit, random_state=0)
        out["iot_calibrated_before_window"] = record(r)
        save(out)
        print("iot", out["iot_calibrated_before_window"], f"{time.time() - t0:.0f}s", flush=True)

    if "cwru_path_resampled" not in out:
        import cwru_path
        from scipy.signal import resample_poly
        from audit_cwru import RECORDINGS
        raw = []
        for num, (cls, load) in RECORDINGS.items():
            raw.append((num, cls, int(cls == "normal"), cwru_path.de_signal(Path(cwru12) / f"{num}.mat", num)))
        for cls, first in cwru_path.FIRST_48K.items():
            for load in range(4):
                num = first + load
                if num not in cwru_path.SKIP_48K:
                    raw.append((num, cls, 1, cwru_path.de_signal(Path(cwru48) / f"{num}.mat", num)))
        F, num_, p48, fault = [], [], [], []
        for num, cls, p, x in raw:
            b = cwru_path.band_power(resample_poly(x, 1, 4) if p else x)
            F.append(b)
            num_ += [num] * len(b)
            p48 += [p] * len(b)
            fault += [cls != "normal"] * len(b)
        r = event_free_test(np.vstack(F), np.array(p48), np.array(num_), np.array(fault), n_permutations=B,
                            model=logit, random_state=0)
        out["cwru_path_resampled"] = record(r)
        save(out)
        print("cwru", out["cwru_path_resampled"], f"{time.time() - t0:.0f}s", flush=True)

    if "shad_first_30_minutes" not in out:
        import audit_shad
        frames = []
        for f in sorted((Path(shad_repo) / "Dataset").glob("*/*.csv")):
            d = audit_shad.read_series(f)
            d["series"], d["scenario"] = f.stem, f.parent.name
            frames.append(d[d["elapsed_min"] < 30])
        metrics = [c for c in frames[0].columns if c not in ("metric_timestamp", "label", "elapsed_min", "start_date",
                                                             "series", "scenario") and not c.startswith("label_")]
        import pandas as pd
        data_ = pd.concat([d[["series", "scenario", *metrics]] for d in frames], ignore_index=True)
        X = data_[metrics].to_numpy(dtype=float)
        X[:, np.all(np.isnan(X), axis=0)] = 0.0
        r = event_free_test(X, (data_["scenario"] != "Nominal").astype(int).to_numpy(), data_["series"].to_numpy(),
                            np.ones(len(data_), dtype=bool), n_permutations=B, model=logit, random_state=0)
        out["shad_first_30_minutes"] = record(r)
        save(out)
        print("shad", out["shad_first_30_minutes"], f"{time.time() - t0:.0f}s", flush=True)

    if "iot_uncalibrated_before_window" not in out:
        # same rows and same model as for the calibrated file, on the file before calibration
        from robotic_iot import data, features, temporal
        raw_c = data.load(ROOT / data.DEFAULT_CSV)
        df, feats = features.prepare(data.load_uncalibrated(ROOT / data.UNCALIBRATED_CSV, like=raw_c))
        t = temporal.add_step(df).to_numpy() / 2.0
        start = min(v[0] for v in temporal.GENERATOR_WINDOWS_S.values())
        pool = df["scenario_name"].isin([temporal.NOMINAL, *temporal.GENERATOR_WINDOWS_S]).to_numpy() & (t <= start)
        r = event_free_test(df[feats].to_numpy(), df["anomaly_label"].to_numpy(), df["run_id"].to_numpy(), pool,
                            n_permutations=B, model=logit, random_state=0)
        out["iot_uncalibrated_before_window"] = record(r)
        save(out)
        print("iot uncalibrated", out["iot_uncalibrated_before_window"], f"{time.time() - t0:.0f}s", flush=True)

    if "shad_first_30_minutes_march_april" not in out:
        # only the series recorded in March and April (the recording period of every failure series)
        import audit_shad
        import pandas as pd
        frames = []
        for f in sorted((Path(shad_repo) / "Dataset").glob("*/*.csv")):
            d = audit_shad.read_series(f)
            if d["start_date"].iloc[0] >= "2026-05-01":
                continue
            d["series"], d["scenario"] = f.stem, f.parent.name
            frames.append(d[d["elapsed_min"] < 30])
        metrics = [c for c in frames[0].columns if c not in ("metric_timestamp", "label", "elapsed_min", "start_date",
                                                             "series", "scenario") and not c.startswith("label_")]
        data_ = pd.concat([d[["series", "scenario", *metrics]] for d in frames], ignore_index=True)
        X = data_[metrics].to_numpy(dtype=float)
        X[:, np.all(np.isnan(X), axis=0)] = 0.0
        r = event_free_test(X, (data_["scenario"] != "Nominal").astype(int).to_numpy(), data_["series"].to_numpy(),
                            np.ones(len(data_), dtype=bool), n_permutations=B, model=logit, random_state=0)
        out["shad_first_30_minutes_march_april"] = record(r)
        save(out)
        print("shad march-april", out["shad_first_30_minutes_march_april"], f"{time.time() - t0:.0f}s", flush=True)

    if "voraus_setting_measured" not in out:
        import voraus_setting  # noqa: F401  (same features as the committed test)
        import pandas as pd
        import pyarrow.parquet as pq
        f = pq.ParquetFile(voraus)
        channels = [c for c in f.schema_arrow.names if c not in voraus_setting.META and not c.startswith(("target_", "computed_"))]
        meta = f.read(columns=["sample", "anomaly", "setting"]).to_pandas()
        ns = meta.groupby("sample").agg(anomaly=("anomaly", "first"), setting=("setting", "first"))
        ns = ns[~ns.anomaly.astype(bool)]
        keep = meta["sample"].isin(ns.index).to_numpy()
        feats = {}
        for c in channels:
            v = f.read(columns=[c]).column(0).to_numpy()[keep].astype(np.float64)
            g = pd.Series(v).groupby(meta["sample"].to_numpy()[keep])
            feats[f"{c}__mean"], feats[f"{c}__std"] = g.mean(), g.std()
        Xv = pd.DataFrame(feats).loc[ns.index].to_numpy()
        yv = ns["setting"].to_numpy()

        def ba(yy):
            pred = np.empty(len(yy), dtype=yy.dtype)
            for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(Xv, yy):
                pred[b] = logit().fit(Xv[a], yy[a]).predict(Xv[b])
            return balanced_accuracy_score(yy, pred)
        obs = ba(yv)
        rng = np.random.default_rng(0)
        null = np.array([ba(rng.permutation(yv)) for _ in range(B)])
        out["voraus_setting_measured"] = {"balanced_accuracy": float(obs), "null_mean": float(null.mean()),
                                          "null_max": float(null.max()),
                                          "p_value": float((1 + (null >= obs).sum()) / (1 + B))}
        save(out)
        print("voraus", out["voraus_setting_measured"], f"{time.time() - t0:.0f}s", flush=True)
    return out


if __name__ == "__main__":
    if len(sys.argv) != 6:
        sys.exit(__doc__)
    main(*sys.argv[2:])
