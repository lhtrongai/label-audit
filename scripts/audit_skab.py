"""Audit of the Skoltech Anomaly Benchmark (SKAB v0.9, github.com/waico/SKAB, GPL-3.0).

Usage:
    python scripts/audit_skab.py PATH/TO/SKAB/data

Groups are the 34 experiment files (valve1, valve2, other); the label is the row-level
``anomaly`` column. The benchmark's outlier-detection protocol fits on the first 400
rows of each file and scores pooled F1 on the remaining rows.

Design factor tested: the time elapsed since the start of the recording. The "clock
oracle" knows only that number (binned) and flags whole bins; it never reads a sensor.
Its F1 is reported in-sample and with the flagged bins chosen on other experiments
(leave-one-experiment-out), on the benchmark's test rows and on all rows.
eta squared does not apply: there is no continuous target.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from label_audit import label_mixed_groups, oracle_f1_sweep  # noqa: E402

TRAIN_ROWS = 400  # benchmark protocol: first 400 rows of each file are the training part
FOLDERS = ("valve1", "valve2", "other")
LEADERBOARD_BEST_F1 = 0.78  # Conv-AE and MSET, outlier detection table in the SKAB README
BIN_WIDTHS_S = (1, 10, 30, 60)
FIXED_RULE_S = (600, 1020)  # span picked by the 30 s and 60 s in-sample oracles


def load(data_dir: Path) -> pd.DataFrame:
    frames = []
    for folder in FOLDERS:
        files = sorted((data_dir / folder).glob("*.csv"), key=lambda p: int(p.stem))
        for p in files:
            df = pd.read_csv(p, sep=";", parse_dates=["datetime"])
            df = df.sort_values("datetime", kind="mergesort").reset_index(drop=True)
            df["experiment"] = f"{folder}/{p.name}"
            df["folder"] = folder
            df["elapsed_s"] = (df["datetime"] - df["datetime"].iloc[0]).dt.total_seconds()
            df["row_in_file"] = np.arange(len(df))
            frames.append(df)
    d = pd.concat(frames, ignore_index=True)
    d["anomaly"] = d["anomaly"].astype(int)
    d["test_part"] = d["row_in_file"] >= TRAIN_ROWS
    return d


def clock_oracle(d: pd.DataFrame, width: float, rows: pd.Series) -> dict:
    """F1 of flagging elapsed-time bins, in-sample and leave-one-experiment-out."""
    sub = d.loc[rows]
    bins = np.floor(sub["elapsed_s"] / width).astype(int)
    ins = oracle_f1_sweep(sub["anomaly"], bins)
    pred = np.zeros(len(sub), dtype=int)
    exp = sub["experiment"].values
    for e in np.unique(exp):
        tr, te = exp != e, exp == e
        chosen = oracle_f1_sweep(sub["anomaly"].values[tr], bins.values[tr]).flagged_levels
        pred[te] = np.isin(bins.values[te], chosen)
    y = sub["anomaly"].values
    tp = int((pred & y).sum())
    loo_f1 = 2 * tp / (pred.sum() + y.sum())
    lo, hi = ins.flagged_levels and (min(ins.flagged_levels), max(ins.flagged_levels))
    return {
        "bin_width_s": width,
        "in_sample_f1": ins.best_f1,
        "in_sample_flagged_bins": len(ins.flagged_levels),
        "in_sample_flagged_span_s": [lo * width, (hi + 1) * width],
        "leave_one_experiment_out_f1": float(loo_f1),
        "leave_one_experiment_out_precision": float(tp / pred.sum()) if pred.sum() else None,
        "leave_one_experiment_out_recall": float(tp / y.sum()),
    }


def main(data_dir: str) -> dict:
    d = load(Path(data_dir))
    per_exp = d.groupby("experiment", sort=False).apply(
        lambda g: pd.Series({
            "rows": len(g),
            "anomaly_onset_s": g.loc[g["anomaly"] == 1, "elapsed_s"].min(),
            "anomaly_end_s": g.loc[g["anomaly"] == 1, "elapsed_s"].max(),
            "anomaly_share": g["anomaly"].mean(),
        }), include_groups=False)
    onset = per_exp["anomaly_onset_s"]
    purity = label_mixed_groups(d["anomaly"], d["experiment"])
    folder_oracle = oracle_f1_sweep(d.loc[d["test_part"], "anomaly"],
                                    d.loc[d["test_part"], "folder"])
    test_rows = d["test_part"]
    y_test = d.loc[test_rows, "anomaly"]
    flag_all = 2 * y_test.mean() / (1 + y_test.mean())

    out = {
        "dataset": "SKAB v0.9 (github.com/waico/SKAB)",
        "n_rows": int(len(d)),
        "n_experiments": int(d["experiment"].nunique()),
        "label_by_experiment": purity.to_dict(include_tables=False),
        "anomaly_onset_s": {
            "median": float(onset.median()),
            "n_experiments_onset_within_2s_of_600": int(((onset - 600).abs() <= 2).sum()),
            "min": float(onset.min()), "max": float(onset.max()),
        },
        "anomaly_end_s_median": float(per_exp["anomaly_end_s"].median()),
        "per_experiment": per_exp.reset_index().to_dict("records"),
        "test_rows": int(test_rows.sum()),
        "test_anomaly_share": float(y_test.mean()),
        "f1_flag_every_test_row": float(flag_all),
        "folder_oracle_f1_test_rows": folder_oracle.best_f1,
        "clock_oracle_test_rows": [clock_oracle(d, w, test_rows) for w in BIN_WIDTHS_S],
        "clock_oracle_all_rows": [clock_oracle(d, w, pd.Series(True, index=d.index))
                                  for w in BIN_WIDTHS_S],
        "leaderboard_best_f1": LEADERBOARD_BEST_F1,
    }
    rule = (d["elapsed_s"] >= FIXED_RULE_S[0]) & (d["elapsed_s"] < FIXED_RULE_S[1])
    yt, pt = d.loc[test_rows, "anomaly"].values, rule[test_rows].values.astype(int)
    tp = int((yt & pt).sum())
    out["fixed_clock_rule"] = {
        "flag_elapsed_s": list(FIXED_RULE_S),
        "test_rows_f1": 2 * tp / (pt.sum() + yt.sum()),
        "test_rows_precision": tp / pt.sum(),
        "test_rows_recall": tp / yt.sum(),
    }
    res = ROOT / "results"
    res.mkdir(exist_ok=True)
    (res / "skab.json").write_text(json.dumps(out, indent=2, default=float))

    print(f"rows {len(d)}, experiments {out['n_experiments']}")
    print(f"label by experiment: {purity.n_pure} pure / {purity.n_mixed} mixed")
    print(f"anomaly onset: median {onset.median():.0f} s, "
          f"{out['anomaly_onset_s']['n_experiments_onset_within_2s_of_600']} of "
          f"{len(onset)} experiments within 2 s of 600 s (range {onset.min():.0f}-{onset.max():.0f} s); "
          f"median end {out['anomaly_end_s_median']:.0f} s")
    print(f"test rows {out['test_rows']}, anomaly share {y_test.mean():.4f}, "
          f"flag-every-row F1 {flag_all:.4f}, folder oracle F1 {folder_oracle.best_f1:.4f}")
    for name in ("clock_oracle_test_rows", "clock_oracle_all_rows"):
        for r in out[name]:
            print(f"{name} bin {r['bin_width_s']:>2} s: in-sample F1 {r['in_sample_f1']:.4f} "
                  f"(flags {r['in_sample_flagged_span_s'][0]:.0f}-{r['in_sample_flagged_span_s'][1]:.0f} s), "
                  f"leave-one-experiment-out F1 {r['leave_one_experiment_out_f1']:.4f} "
                  f"(P {r['leave_one_experiment_out_precision']:.3f}, "
                  f"R {r['leave_one_experiment_out_recall']:.3f})")
    fr = out["fixed_clock_rule"]
    print(f"fixed rule: flag {FIXED_RULE_S[0]}-{FIXED_RULE_S[1]} s after start -> test F1 "
          f"{fr['test_rows_f1']:.4f} (P {fr['test_rows_precision']:.3f}, R {fr['test_rows_recall']:.3f})")
    print(f"leaderboard best F1 (README) {LEADERBOARD_BEST_F1}")
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
