"""SKAB: the elapsed-time rule against the detectors' published predictions, and the full
bin-width sweep.

Usage:
    python scripts/skab_published_predictions.py PATH/TO/SKAB

PATH/TO/SKAB is a checkout of github.com/waico/SKAB (data/ and results/). The
repository's results/*.pkl hold, for each detector, a list of 34 pandas Series: the
predicted label on the test rows of each experiment (the rows after the first 400). They
are read with an unpickler that only rebuilds pandas and numpy objects, and each Series
is matched to its experiment by its timestamps.

1. bin widths: the elapsed-time rule (bins chosen on the other 33 experiments, pooled F1
   on the test rows) for every integer width from 1 to 60 s;
2. pooled F1 of every published prediction set, on the rows it predicts;
3. paired comparison, experiment by experiment, of the rule (10 s bins) with Conv-AE,
   with MSET and with flagging every row on the same test rows: corrected resampled
   t-test over the 34 leave-one-experiment-out resamples, Wilcoxon signed-rank test, wins;
4. drift check: on test rows labelled normal, the alarm rate of each detector inside and
   outside the scheduled window (600 s to 1020 s after the recording starts).

Writes results/skab_published_predictions.json and results/skab_bin_width_sweep.csv.
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from audit_skab import load  # noqa: E402
from label_audit import oracle_f1_sweep  # noqa: E402
from robotic_iot.paired_tests import corrected_t  # noqa: E402

PAIRED = {"Conv_AE": "Conv-AE", "MSET": "MSET"}
# prediction files of the repository against the entries of its leaderboard table
LEADERBOARD_FILES = {"ConvAE": "Conv_AE", "MSET": "MSET", "TsqQ": "T2-q", "LSTMAE": "LSTM_AE", "Tsq": "T2",
                     "LSTMVAE": None, "VanillaLSTM": "Vanilla_LSTM", "VanillaAE": "Vanilla_AE",
                     "MSCRED": "MSCRED", "IForest": "Isolation_Forest"}
BIN_S = 10
WINDOW_S = (600, 1020)


class _PandasOnly(pickle.Unpickler):
    """Rebuild pandas and numpy objects only; any other global is refused."""

    def find_class(self, module, name):
        if module in ("numpy", "pandas") or module.startswith(("numpy.", "pandas.")) or \
                (module, name) == ("builtins", "slice"):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"refused global {module}.{name}")


def read_predictions(path: Path) -> list:
    with open(path, "rb") as f:
        return _PandasOnly(f).load()


def f1(y, p):
    tp = int((y & p).sum())
    d = int(p.sum() + y.sum())
    return 2 * tp / d if d else 0.0


def clock_rule(sub: pd.DataFrame, width: float) -> np.ndarray:
    """Leave-one-experiment-out predictions of the elapsed-time rule on the given rows."""
    bins = np.floor(sub["elapsed_s"] / width).astype(int).to_numpy()
    y = sub["anomaly"].to_numpy()
    exp = sub["experiment"].to_numpy()
    pred = np.zeros(len(sub), dtype=int)
    for e in np.unique(exp):
        tr, te = exp != e, exp == e
        chosen = oracle_f1_sweep(y[tr], bins[tr]).flagged_levels
        pred[te] = np.isin(bins[te], chosen)
    return pred


def main(skab: str) -> dict:
    skab = Path(skab)
    d = load(skab / "data")
    sub = d[d["test_part"]].reset_index(drop=True)
    y = sub["anomaly"].to_numpy()
    exp = sub["experiment"].to_numpy()

    # 1. every integer bin width
    sweep = pd.DataFrame([{"bin_width_s": w, "pooled_f1": f1(y, clock_rule(sub, w))} for w in range(1, 61)])
    sweep.to_csv(ROOT / "results" / "skab_bin_width_sweep.csv", index=False)

    # 2. published predictions, matched to experiments by timestamp
    stamps = {e: pd.Index(sub.loc[exp == e, "datetime"]) for e in np.unique(exp)}
    preds = {}
    for p in sorted((skab / "results").glob("results-*.pkl")):
        name = p.stem.replace("results-", "")
        col = pd.Series(np.nan, index=sub.index)
        for s in read_predictions(p):
            # some detectors predict only part of the test rows (windowed models)
            hit = [e for e, idx in stamps.items() if s.index.isin(idx).all()]
            if len(hit) != 1:
                raise ValueError(f"{name}: a prediction series matches {len(hit)} experiments")
            rows = sub.index[(exp == hit[0]) & sub["datetime"].isin(s.index).to_numpy()]
            col.loc[rows] = s.reindex(sub.loc[rows, "datetime"]).to_numpy()
        preds[name] = col
    published = {}
    for name, col in preds.items():
        m = col.notna().to_numpy()
        published[name] = {"rows_predicted": int(m.sum()),
                           "pooled_f1": f1(y[m], col[m].astype(int).to_numpy())}

    # 3. paired comparison on the same test rows
    clock = clock_rule(sub, BIN_S)
    tests = {}
    per_exp = []
    for e in np.unique(exp):
        te = exp == e
        r = {"experiment": e, "n_test": int(te.sum()), "n_train": int((~te).sum()), "f1_clock": f1(y[te], clock[te])}
        for name in PAIRED:
            r[f"f1_{name}"] = f1(y[te], preds[name][te].astype(int).to_numpy())
        r["f1_flag_all"] = f1(y[te], np.ones(int(te.sum()), dtype=int))
        per_exp.append(r)
    pe = pd.DataFrame(per_exp)
    for name, label in {**PAIRED, "flag_all": "flag every row"}.items():
        diff = pe["f1_clock"] - pe[f"f1_{name}"]
        t = corrected_t(diff, pe["n_train"], pe["n_test"])
        w = stats.wilcoxon(pe["f1_clock"], pe[f"f1_{name}"], alternative="two-sided")
        tests[label] = {**t, "wilcoxon_statistic": float(w.statistic), "wilcoxon_p": float(w.pvalue),
                        "rule_wins": int((diff > 0).sum()), "ties": int((diff == 0).sum()),
                        "n_experiments": int(len(pe))}

    # 4. alarms on normal test rows inside and outside the scheduled window
    inside = ((sub["elapsed_s"] >= WINDOW_S[0]) & (sub["elapsed_s"] < WINDOW_S[1])).to_numpy()
    normal = y == 0
    drift = {}
    for name, col in preds.items():
        a = col.to_numpy()
        ok = ~np.isnan(a)
        n_in, n_out = normal & inside & ok, normal & ~inside & ok
        drift[name] = {"normal_rows_inside": int(n_in.sum()), "normal_rows_outside": int(n_out.sum()),
                       "alarm_rate_inside": float(a[n_in].mean()) if n_in.any() else None,
                       "alarm_rate_outside": float(a[n_out].mean()) if n_out.any() else None}
    clock_drift = {"alarm_rate_inside": float(clock[normal & inside].mean()),
                   "alarm_rate_outside": float(clock[normal & ~inside].mean())}

    out = {
        "test_rows": int(len(sub)),
        "bin_width_sweep": {"min_f1": float(sweep.pooled_f1.min()),
                            "min_width_s": int(sweep.loc[sweep.pooled_f1.idxmin(), "bin_width_s"]),
                            "max_f1": float(sweep.pooled_f1.max()),
                            "max_width_s": int(sweep.loc[sweep.pooled_f1.idxmax(), "bin_width_s"]),
                            "median_f1": float(sweep.pooled_f1.median()),
                            "widths_below_leaderboard_best": int((sweep.pooled_f1 <= 0.78).sum())},
        "clock_rule_f1_10s": f1(y, clock),
        "leaderboard_entries": len(LEADERBOARD_FILES),
        "leaderboard_entries_with_predictions": sum(v is not None and v in preds for v in LEADERBOARD_FILES.values()),
        "prediction_files_not_on_leaderboard": sorted(set(preds) - set(v for v in LEADERBOARD_FILES.values() if v)),
        "published_predictions": published,
        "paired_with_published": tests,
        "per_experiment": pe.to_dict("records"),
        "drift_alarm_rate_normal_rows": drift, "drift_clock_rule": clock_drift,
    }
    (ROOT / "results" / "skab_published_predictions.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: v for k, v in out.items() if k != "per_experiment"}, indent=1, default=float))
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
