"""Negative control for the audit: what do the diagnostics conclude where the label is right?

Robotic IoT benchmark. Seven of the nine faults act on every row of their runs in the
generator, so for them the per-run anomaly label is also the per-row truth. The first
diagnostic cannot tell them apart from the two windowed faults (every run is pure in
both cases); the confirmation step compares the label, row by row, with the activity of
the fault: from the generator's documented windows, and from the data (the step-by-step
departure of a channel the fault acts on, robotic_iot.temporal.onset_profile, with
obstacle density for the multi-robot fault, whose latency shift is weaker). The five
pipeline classifiers are then scored on the nominal and the seven always-active scenarios
alone, on the calibrated and on the uncalibrated file.

SKAB. The label of each experiment's test rows is rotated by a random number of rows,
which keeps the length and shape of the anomaly but decouples its position from the
protocol clock (every test row is equally likely to be covered). The clock diagnostics
are then rerun: onsets near 600 s, the elapsed-time rule chosen on the other
experiments against flagging every row, and the corrected resampled t-test between them.

    python scripts/negative_control.py PATH/TO/SKAB [--draws 200]

Writes results/negative_control/.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from audit_skab import load as load_skab  # noqa: E402
from label_audit import label_mixed_groups, oracle_f1_sweep  # noqa: E402
from robotic_iot import data, evaluate, features, models, temporal  # noqa: E402
from robotic_iot.paired_tests import corrected_t  # noqa: E402

OUT = ROOT / "results" / "negative_control"
ALWAYS_ACTIVE = ["cpu_stress", "network_delay", "packet_loss", "multi_robot_interference",
                 "wheel_slip", "low_battery", "lidar_noise"]
CONFIRM_SIGNATURE = {**temporal.SIGNATURE, "multi_robot_interference": "obstacle_density"}
CONFIRM_ALSO = {**temporal.ALSO_ACT_ON, "obstacle_density": ["obstacle_near", "emergency_stop"]}
BIN_S = 10


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------ robotic IoT


def iot_part():
    raw_cal = data.load(ROOT / data.DEFAULT_CSV)
    cal, feats = features.prepare(raw_cal)
    unc, _ = features.prepare(data.load_uncalibrated(ROOT / data.UNCALIBRATED_CSV, like=raw_cal))
    step = temporal.add_step(cal)
    active = temporal.fault_active(cal, step)
    onset = temporal.onset_profile(cal, signature=CONFIRM_SIGNATURE, also_act_on=CONFIRM_ALSO).set_index("scenario")

    rows = []
    for scen in ALWAYS_ACTIVE + list(temporal.GENERATOR_WINDOWS_S):
        m = cal.scenario_name == scen
        pur = label_mixed_groups(cal.loc[m, "anomaly_label"], cal.loc[m, "run_id"])
        rows.append({
            "scenario": scen, "always_active": scen in ALWAYS_ACTIVE,
            "runs": pur.n_groups, "pure_runs": pur.n_pure,
            "labelled_rows": int(cal.loc[m, "anomaly_label"].sum()),
            "share_labelled_rows_fault_acts_generator": float(active[m].mean()),
            "confirm_channel": CONFIRM_SIGNATURE[scen],
            "share_steps_channel_departs": float(onset.loc[scen, "active_share"]),
            "first_departing_step": onset.loc[scen, "first_active_step"],
            "last_departing_step": onset.loc[scen, "last_active_step"],
        })
    conf = pd.DataFrame(rows)
    conf["audit_conclusion"] = np.where(conf.share_labelled_rows_fault_acts_generator == 1.0,
                                        "label right at row level", "label at the wrong unit")

    # the five classifiers on nominal + the seven always-active scenarios
    sub = cal.scenario_name.isin(["normal_navigation", *ALWAYS_ACTIVE]).to_numpy()
    idx = np.flatnonzero(sub)
    y = cal["anomaly_label"].iloc[idx].reset_index(drop=True)
    assert (y.to_numpy() == active.iloc[idx].to_numpy()).all()
    g = cal["run_id"].iloc[idx].reset_index(drop=True)
    split = evaluate.folds("classification", y, g)
    parts = []
    for tag, df in (("calibrated", cal), ("uncalibrated", unc)):
        X = df[feats].iloc[idx].reset_index(drop=True)
        f = evaluate.run_cv(models.classifiers(), X, y, split, "classification", "binary")
        f["file"] = tag
        parts.append(f)
        log(f"negative control subset, {tag}: done")
    folds = pd.concat(parts, ignore_index=True)
    folds.to_csv(OUT / "iot_subset_folds.csv", index=False)
    summ = folds.groupby(["file", "model"], sort=False).F1.agg(["mean", lambda s: s.std(ddof=0)])
    summ.columns = ["F1_mean", "F1_sd"]
    summ = summ.reset_index()
    pos = float(y.mean())
    return conf, summ, {"subset_rows": int(len(idx)), "subset_runs": int(g.nunique()),
                        "subset_flag_all_f1": 2 * pos / (1 + pos)}


# ------------------------------------------------------------------ SKAB


def f1(y, p):
    tp = int((y & p).sum())
    d = int(p.sum() + y.sum())
    return 2 * tp / d if d else 0.0


def clock_vs_flag_all(sub: pd.DataFrame, y: np.ndarray) -> dict:
    """Elapsed-time rule chosen on the other experiments against flagging every row."""
    bins = np.floor(sub["elapsed_s"] / BIN_S).astype(int).to_numpy()
    exp = sub["experiment"].to_numpy()
    pred = np.zeros(len(sub), dtype=int)
    diffs, ntr, nte = [], [], []
    for e in np.unique(exp):
        tr, te = exp != e, exp == e
        chosen = oracle_f1_sweep(y[tr], bins[tr]).flagged_levels
        p = np.isin(bins[te], chosen).astype(int)
        pred[te] = p
        diffs.append(f1(y[te], p) - f1(y[te], np.ones(te.sum(), dtype=int)))
        ntr.append(int(tr.sum()))
        nte.append(int(te.sum()))
    t = corrected_t(diffs, ntr, nte)
    return {"clock_f1": f1(y, pred), "flag_all_f1": f1(y, np.ones(len(y), dtype=int)),
            "mean_diff": t["mean_diff"], "p": t["p"]}


def onset_near_mark(sub: pd.DataFrame, y: np.ndarray, mark=600.0, tol=2.0) -> int:
    on = pd.Series(sub["elapsed_s"].to_numpy()[y == 1]).groupby(sub["experiment"].to_numpy()[y == 1]).min()
    return int(((on - mark).abs() <= tol).sum())


def skab_part(skab_root: Path, draws: int):
    d = load_skab(skab_root / "data")
    sub = d[d["test_part"]].reset_index(drop=True)
    y0 = sub["anomaly"].to_numpy()
    observed = {**clock_vs_flag_all(sub, y0), "onsets_within_2s_of_600_test_rows": onset_near_mark(sub, y0)}
    exp = sub["experiment"].to_numpy()
    blocks = {e: np.flatnonzero(exp == e) for e in np.unique(exp)}
    rng = np.random.default_rng(0)
    rows = []
    for r in range(draws):
        y = y0.copy()
        for e, ix in blocks.items():
            y[ix] = np.roll(y0[ix], rng.integers(0, len(ix)))
        rows.append({"draw": r, **clock_vs_flag_all(sub, y), "onsets_within_2s_of_600": onset_near_mark(sub, y)})
    sh = pd.DataFrame(rows)
    sh["clock_minus_flag_all_pooled"] = sh.clock_f1 - sh.flag_all_f1
    sh["audit_flags_clock"] = (sh.p < 0.05) & (sh.mean_diff > 0)
    return observed, sh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("skab", type=Path)
    ap.add_argument("--draws", type=int, default=200)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    conf, summ, sub_info = iot_part()
    conf.to_csv(OUT / "iot_confirmation.csv", index=False)
    summ.to_csv(OUT / "iot_subset_scores.csv", index=False)

    observed, sh = skab_part(args.skab, args.draws)
    sh.to_csv(OUT / "skab_shifted_draws.csv", index=False)
    q = lambda c: [float(sh[c].quantile(0.025)), float(sh[c].median()), float(sh[c].quantile(0.975))]
    out = {
        "iot": {
            **sub_info,
            "always_active_share_labelled_rows_fault_acts": float(conf[conf.always_active].share_labelled_rows_fault_acts_generator.min()),
            "always_active_min_share_steps_departing": float(conf[conf.always_active].share_steps_channel_departs.min()),
            "windowed_share_labelled_rows_fault_acts": conf[~conf.always_active].set_index("scenario")
            .share_labelled_rows_fault_acts_generator.to_dict(),
            "all_runs_pure": bool((conf.pure_runs == conf.runs).all()),
            "subset_f1_range": {tag: [float(g.F1_mean.min()), float(g.F1_mean.max())]
                                for tag, g in summ.groupby("file")},
        },
        "skab": {
            "observed": observed, "draws": args.draws, "bin_width_s": BIN_S,
            "shifted_clock_f1_q025_median_q975": q("clock_f1"),
            "shifted_flag_all_f1_q025_median_q975": q("flag_all_f1"),
            "shifted_mean_diff_q025_median_q975": q("mean_diff"),
            "shifted_onsets_near_mark_max": int(sh.onsets_within_2s_of_600.max()),
            "shifted_onsets_near_mark_median": float(sh.onsets_within_2s_of_600.median()),
            "share_draws_audit_flags_clock": float(sh.audit_flags_clock.mean()),
            "share_draws_clock_above_flag_all_pooled": float((sh.clock_minus_flag_all_pooled > 0).mean()),
        },
    }
    (OUT / "summary.json").write_text(json.dumps(out, indent=1, default=float))
    pd.set_option("display.width", 250)
    print(conf.round(4).to_string(index=False))
    print(summ.round(4).to_string(index=False))
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
