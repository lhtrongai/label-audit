"""SKAB: do the sensors carry the protocol clock, and what do sensors alone score?

Usage:
    python scripts/skab_sensor_clock.py PATH/TO/SKAB

The elapsed-time rule reads no sensor and is fitted on the labels of the other
experiments; the leaderboard detectors see neither labels nor elapsed time. This script
asks whether the sensors themselves encode elapsed time, so that a detector could key on
the schedule without reading a clock, and what a supervised model on sensors alone
scores under the rule's protocol.

1. channels and time, on normal rows: within each experiment the Spearman correlation of
   every channel with elapsed time; the same on the anomaly-free recording;
2. elapsed time from sensors, leave one experiment out, normal rows: LightGBM regression
   of elapsed time and classification of inside versus outside the scheduled window
   (600 s to 1020 s), from the raw channels and from the channels standardized on the
   first 400 rows of their own file (what a detector trained on those rows sees);
3. drift seen by a detector: Hotelling T2 fitted on the first 400 rows of a file, alarm
   when T2 exceeds the 99th percentile of its training rows; alarm rate by time segment
   on the anomaly-free recording and on the normal rows of the 34 experiments;
4. supervised sensors, no time: LightGBM trained on the test rows of 33 experiments,
   scored on the test rows of the 34th, pooled F1 as for the elapsed-time rule;
5. false alarms of the published predictions (skab_published_predictions.py) on normal
   test rows, before the window, inside it and after it, with counts, and by the seconds
   since the labelled anomaly ended;
6. pooled F1 of every published prediction set on the test rows that all of them predict.

Writes results/skab_sensor_clock.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from scipy.stats import spearmanr
from sklearn.metrics import r2_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from audit_skab import load  # noqa: E402
from skab_published_predictions import BIN_S, LEADERBOARD_FILES, clock_rule, read_predictions  # noqa: E402

SENSORS = ["Accelerometer1RMS", "Accelerometer2RMS", "Current", "Pressure", "Temperature",
           "Thermocouple", "Voltage", "Volume Flow RateRMS"]
TRAIN_ROWS = 400
WINDOW_S = (600, 1020)
SEGMENTS = [(0, 400), (400, 600), (600, 1020), (1020, 1200), (1200, 10**6)]


def relative(df: pd.DataFrame, by: str) -> pd.DataFrame:
    """Channels standardized on the first TRAIN_ROWS rows of their own file."""
    out = df[SENSORS].copy()
    for _, g in df.groupby(by):
        head = g.loc[g["row_in_file"] < TRAIN_ROWS, SENSORS]
        out.loc[g.index] = (g[SENSORS] - head.mean()) / head.std(ddof=0).replace(0, 1)
    return out


def model(kind):
    kw = dict(n_estimators=200, random_state=42, verbose=-1, n_jobs=-1)
    return LGBMRegressor(**kw) if kind == "reg" else LGBMClassifier(**kw)


def loeo(X, y, exp, kind):
    pred = np.empty(len(y))
    for e in np.unique(exp):
        tr, te = exp != e, exp == e
        m = model(kind).fit(X[tr], y[tr])
        pred[te] = m.predict(X[te]) if kind == "reg" else m.predict_proba(X[te])[:, 1]
    return pred


def t2_alarms(train: np.ndarray, x: np.ndarray, q: float = 0.99) -> np.ndarray:
    mu = train.mean(0)
    cov = np.cov(train, rowvar=False) + 1e-9 * np.eye(train.shape[1])
    inv = np.linalg.pinv(cov)
    t2 = lambda a: np.einsum("ij,jk,ik->i", a - mu, inv, a - mu)
    return t2(x) > np.quantile(t2(train), q)


def segment_rates(elapsed, alarm):
    return {f"{lo}-{hi if hi < 10**6 else 'end'}s": {
        "rows": int(((elapsed >= lo) & (elapsed < hi)).sum()),
        "alarm_rate": float(alarm[(elapsed >= lo) & (elapsed < hi)].mean()) if ((elapsed >= lo) & (elapsed < hi)).any() else None}
        for lo, hi in SEGMENTS}


def f1(y, p):
    tp = int((y & p).sum())
    return 2 * tp / int(p.sum() + y.sum())


def main(skab: str) -> dict:
    skab = Path(skab)
    d = load(skab / "data").reset_index(drop=True)
    rel = relative(d, "experiment")
    out = {}

    # 1. channels and time
    normal = d[d.anomaly == 0]
    rho = pd.DataFrame([{c: spearmanr(g[c], g.elapsed_s).statistic for c in SENSORS}
                        for _, g in normal.groupby("experiment")])
    af = pd.read_csv(skab / "data" / "anomaly-free" / "anomaly-free.csv", sep=";", parse_dates=["datetime"])
    af["elapsed_s"] = (af.datetime - af.datetime.iloc[0]).dt.total_seconds()
    out["spearman_with_elapsed_normal_rows"] = {
        c: {"median": float(rho[c].median()), "median_abs": float(rho[c].abs().median()),
            "experiments_abs_above_0.5": int((rho[c].abs() > 0.5).sum())} for c in SENSORS}
    out["spearman_with_elapsed_anomaly_free"] = {c: float(spearmanr(af[c], af.elapsed_s).statistic) for c in SENSORS}
    out["n_experiments"] = int(d.experiment.nunique())

    # 2. elapsed time from sensors on normal rows, leave one experiment out
    m = (d.anomaly == 0).to_numpy()
    exp = d.experiment.to_numpy()[m]
    el = d.elapsed_s.to_numpy()[m]
    inside = ((el >= WINDOW_S[0]) & (el < WINDOW_S[1])).astype(int)
    res = {}
    for name, X in (("raw", d[SENSORS].to_numpy()[m]), ("standardized_on_first_400_rows", rel.to_numpy()[m]),
                    ("thermocouple_standardized", rel[["Thermocouple"]].to_numpy()[m]),
                    ("without_temperatures_standardized", rel.drop(columns=["Temperature", "Thermocouple"]).to_numpy()[m])):
        p_el = loeo(X, el, exp, "reg")
        p_in = loeo(X, inside, exp, "clf")
        res[name] = {"elapsed_r2": float(r2_score(el, p_el)),
                     "elapsed_spearman": float(spearmanr(el, p_el).statistic),
                     "inside_window_auc": float(roc_auc_score(inside, p_in))}
    out["elapsed_from_sensors_normal_rows"] = {**res, "normal_rows": int(m.sum()),
                                               "normal_rows_inside_window": int(inside.sum())}

    # 3. drift seen by a detector trained on the first 400 rows
    a = af[SENSORS].to_numpy()
    out["t2_anomaly_free"] = segment_rates(af.elapsed_s.to_numpy(), t2_alarms(a[:TRAIN_ROWS], a))
    alarm = np.zeros(len(d), dtype=bool)
    for _, g in d.groupby("experiment"):
        x = g[SENSORS].to_numpy()
        alarm[g.index] = t2_alarms(x[g.row_in_file.to_numpy() < TRAIN_ROWS], x)
    nm = (d.anomaly == 0).to_numpy()
    out["t2_experiments_normal_rows"] = segment_rates(d.elapsed_s.to_numpy()[nm], alarm[nm])

    # 4. supervised sensors, no time, under the rule's protocol
    t = d[d.test_part].reset_index(drop=True)
    tr_rel = rel[d.test_part.to_numpy()].reset_index(drop=True)
    y = t.anomaly.to_numpy().astype(int)
    te_exp = t.experiment.to_numpy()
    sup, sup_pred = {}, {}
    for name, X in (("raw", t[SENSORS].to_numpy()), ("standardized_on_first_400_rows", tr_rel.to_numpy()),
                    ("without_temperatures_standardized", tr_rel.drop(columns=["Temperature", "Thermocouple"]).to_numpy())):
        p = (loeo(X, y, te_exp, "clf") >= 0.5).astype(int)
        sup[name] = {"pooled_f1": f1(y, p)}
        sup_pred[name] = p
    out["supervised_sensors_loeo_test_rows"] = sup

    # 5-6. published predictions: where the false alarms fall, and a common-row rescore
    stamps = {e: pd.Index(t.loc[te_exp == e, "datetime"]) for e in np.unique(te_exp)}
    preds = {}
    for f in sorted((skab / "results").glob("results-*.pkl")):
        col = pd.Series(np.nan, index=t.index)
        for sser in read_predictions(f):
            e = [k for k, idx in stamps.items() if sser.index.isin(idx).all()][0]
            rows = t.index[(te_exp == e) & t["datetime"].isin(sser.index).to_numpy()]
            col.loc[rows] = sser.reindex(t.loc[rows, "datetime"]).to_numpy()
        preds[f.stem.replace("results-", "")] = col
    end = t[t.anomaly == 1].groupby("experiment").elapsed_s.max()
    since_end = t.elapsed_s - t.experiment.map(end)
    el_t = t.elapsed_s.to_numpy()
    seg = {"before_600s": el_t < WINDOW_S[0], "inside_600_1020s": (el_t >= WINDOW_S[0]) & (el_t < WINDOW_S[1]),
           "after_1020s": el_t >= WINDOW_S[1]}
    fa = {}
    for name in ("MSET", "Conv_AE"):
        a = preds[name].to_numpy()
        ok = (~np.isnan(a)) & (y == 0)
        fa[name] = {k: {"normal_rows": int((ok & v).sum()), "false_alarms": int((a[ok & v] == 1).sum())}
                    for k, v in seg.items()}
        after = ok & (since_end.to_numpy() > 0)
        bins = pd.cut(since_end[after], [0, 10, 30, 60, 120, 400])
        fa[name]["after_label_end_by_seconds"] = {str(k): {"rows": int(n), "alarm_rate": float(r)} for k, (n, r) in
                                                  pd.DataFrame({"b": bins, "a": a[after]}).groupby("b", observed=True).a.agg(["size", "mean"]).iterrows()}
    out["published_false_alarms_normal_test_rows"] = fa
    common = np.logical_and.reduce([preds[v].notna().to_numpy() for v in LEADERBOARD_FILES.values() if v])
    out["published_common_rows"] = {"rows": int(common.sum()), "pooled_f1": {
        k: f1(y[common], preds[v][common].astype(int).to_numpy()) for k, v in LEADERBOARD_FILES.items() if v}}
    clock = clock_rule(t, BIN_S)
    out["published_common_rows"]["clock_rule_pooled_f1"] = f1(y[common], clock[common])
    out["published_common_rows"]["supervised_sensors_raw_pooled_f1"] = f1(y[common], sup_pred["raw"][common])
    # Conv-AE: rows at the end of each file that are never flagged (sliding-window padding)
    tails = []
    for sser in read_predictions(skab / "results" / "results-Conv_AE.pkl"):
        a = sser.to_numpy()
        hit = np.where(a == 1)[0]
        tails.append(int(len(a) - 1 - (hit.max() if len(hit) else -1)))
    out["conv_ae_unflagged_tail_rows"] = {"min": min(tails), "median": int(np.median(tails)), "max": max(tails)}
    (ROOT / "results" / "skab_sensor_clock.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
