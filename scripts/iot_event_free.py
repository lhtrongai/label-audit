"""Robotic IoT: the event-free-row test of label_audit on both released files.

Usage: python scripts/iot_event_free.py [N_PERMUTATIONS]

The rows tested come from the nominal, obstacle_near and emergency_stop runs at elapsed
times where no fault window is open in any of them (t <= 90 s, before both windows, and
t >= 210 s, after both), so every class is compared at the same times; the label is the
run-level anomaly label; groups are runs. Rows before the window are drawn exactly like nominal rows in
the generator, so on the uncalibrated file no cue is expected there. Rows after the
window share the generator's draws too, except the integrated states (odometry x, y and
yaw), which carry the in-window change forward; the test is also run without them.

Writes results/iot_event_free.json.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from label_audit import event_free_test  # noqa: E402
from robotic_iot import data, features, temporal  # noqa: E402

INTEGRATED = ["odom_x_m", "odom_y_m", "yaw_rad"]
WINDOWED = list(temporal.GENERATOR_WINDOWS_S)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main(n_perm: int) -> dict:
    raw_cal = data.load(ROOT / data.DEFAULT_CSV)
    raw_unc = data.load_uncalibrated(ROOT / data.UNCALIBRATED_CSV, like=raw_cal)
    out = {"n_permutations": n_perm, "integrated_states": INTEGRATED}
    for name, raw in (("calibrated", raw_cal), ("uncalibrated", raw_unc)):
        df, feats = features.prepare(raw)
        step = temporal.add_step(df)
        active = temporal.fault_active(df, step).to_numpy().astype(bool)
        nominal = (df["scenario_name"] == temporal.NOMINAL).to_numpy()
        windowed = df["scenario_name"].isin(WINDOWED).to_numpy()
        t = step.to_numpy() / 2.0
        # compare rows at the same elapsed times in every class: battery voltage and the
        # integrated odometry change with time, so unmatched times would be a cue of their own
        start = min(v[0] for v in temporal.GENERATOR_WINDOWS_S.values())
        end = max(v[1] for v in temporal.GENERATOR_WINDOWS_S.values())
        pool = nominal | windowed
        before = pool & (t <= start)
        after = pool & (t >= end)
        assert not active[before | after].any()
        variants = {"before_window": (before, feats), "after_window": (after, feats),
                    "outside_window": (before | after, feats)}
        if name == "uncalibrated":
            no_int = [c for c in feats if c not in INTEGRATED]
            variants["after_window_without_integrated_states"] = (after, no_int)
        res = {}
        for v, (rows, cols) in variants.items():
            r = event_free_test(df[cols].to_numpy(), df["anomaly_label"].to_numpy(), df["run_id"].to_numpy(),
                                rows, n_permutations=n_perm, random_state=0)
            res[v] = {**r.to_dict(), "n_features": len(cols)}
            res[v].pop("null")
            log(f"{name} {v}: AUC {r.auc:.4f}, null mean {r.null_mean:.4f}, q95 {r.null_q95:.4f}, p {r.p_value:.4f}")
        out[name] = res
    (ROOT / "results" / "iot_event_free.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 50)
