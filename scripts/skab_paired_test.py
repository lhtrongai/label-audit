"""Corrected resampled t-test for the SKAB comparisons (clock rule against baselines).

Usage:
    python scripts/skab_paired_test.py PATH/TO/SKAB/data

The clock rule flags elapsed-time bins (10 s) chosen on the other 33 experiments and is
applied to the held-out one (leave-one-experiment-out, 34 resamples). It is compared,
experiment by experiment on the benchmark's test rows, with flagging every row. Both
sides are scored on the same rows, so the comparison is paired; the variance is
corrected for the overlap between training sets (Nadeau and Bengio 2003) with
n_test / n_train taken from the row counts of each resample.

The leaderboard best F1 (0.78) is a pooled F1 over all test rows from the SKAB README,
with no per-experiment scores, so it cannot be paired. For it the script reports a 95 %
bootstrap interval of the clock rule's pooled F1, resampling whole experiments.
Writes results/skab_paired_test.json.
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from audit_skab import LEADERBOARD_BEST_F1, load  # noqa: E402
from label_audit import oracle_f1_sweep  # noqa: E402
from robotic_iot.paired_tests import corrected_t  # noqa: E402

BIN_S = 10
N_BOOT = 10_000


def f1(y, p):
    tp = int((y & p).sum())
    d = int(p.sum() + y.sum())
    return 2 * tp / d if d else 0.0


def main(data_dir: str) -> dict:
    d = load(Path(data_dir))
    sub = d[d["test_part"]].reset_index(drop=True)
    bins = np.floor(sub["elapsed_s"] / BIN_S).astype(int).to_numpy()
    y = sub["anomaly"].to_numpy()
    exp = sub["experiment"].to_numpy()
    rows = []
    pred = np.zeros(len(sub), dtype=int)
    for e in np.unique(exp):
        tr, te = exp != e, exp == e
        chosen = oracle_f1_sweep(y[tr], bins[tr]).flagged_levels
        p = np.isin(bins[te], chosen).astype(int)
        pred[te] = p
        rows.append({"experiment": e, "n_train": int(tr.sum()), "n_test": int(te.sum()),
                     "tp": int((p & y[te]).sum()), "n_pred": int(p.sum()), "n_pos": int(y[te].sum()),
                     "f1_clock": f1(y[te], p), "f1_flag_all": f1(y[te], np.ones(te.sum(), dtype=int))})
    diff = [r["f1_clock"] - r["f1_flag_all"] for r in rows]
    t = corrected_t(diff, [r["n_train"] for r in rows], [r["n_test"] for r in rows])

    rng = np.random.default_rng(0)
    tp = np.array([r["tp"] for r in rows])
    npred = np.array([r["n_pred"] for r in rows])
    npos = np.array([r["n_pos"] for r in rows])
    boot = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(rows), len(rows))
        boot.append(2 * tp[i].sum() / (npred[i].sum() + npos[i].sum()))
    lo, hi = np.percentile(boot, [2.5, 97.5])

    out = {
        "bin_width_s": BIN_S,
        "n_experiments": len(rows),
        "pooled_f1_clock_loeo": f1(y, pred),
        "pooled_f1_flag_every_row": f1(y, np.ones(len(y), dtype=int)),
        "mean_per_experiment_f1_clock": float(np.mean([r["f1_clock"] for r in rows])),
        "mean_per_experiment_f1_flag_all": float(np.mean([r["f1_flag_all"] for r in rows])),
        "clock_vs_flag_every_row_corrected_t": t,
        "leaderboard_best_f1": LEADERBOARD_BEST_F1,
        "pooled_f1_clock_bootstrap_95": [float(lo), float(hi)],
        "leaderboard_below_interval": bool(LEADERBOARD_BEST_F1 < lo),
        "per_experiment": rows,
    }
    (ROOT / "results" / "skab_paired_test.json").write_text(json.dumps(out, indent=2, default=float))
    print(f"pooled F1: clock rule {out['pooled_f1_clock_loeo']:.4f}, flag every row "
          f"{out['pooled_f1_flag_every_row']:.4f}")
    print(f"per-experiment mean F1: clock {out['mean_per_experiment_f1_clock']:.4f}, flag every row "
          f"{out['mean_per_experiment_f1_flag_all']:.4f}; difference {t['mean_diff']:.4f} "
          f"[{t['ci95_low']:.4f}, {t['ci95_high']:.4f}], t = {t['t']:.2f}, df = {t['df']}, p = {t['p']:.2e}")
    print(f"pooled F1 of the clock rule, bootstrap over experiments: [{lo:.4f}, {hi:.4f}]; "
          f"leaderboard best {LEADERBOARD_BEST_F1}")
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
