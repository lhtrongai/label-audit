"""History features and the onset profile of each fault, for the temporal-window experiment.

A run holds two robot streams (robot_id) of 600 rows at 2 Hz. History features are
computed inside each stream, in parsed-time order, from past and current rows only, and
are returned in the original row order so the run-grouped folds of the course version
apply unchanged.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .analysis import time_order

STREAM = ["run_id", "robot_id"]
WINDOWS = (5, 20, 60)  # 2.5 s, 10 s, 30 s

# the channel each fault is documented to act on
SIGNATURE = {
    "cpu_stress": "cpu_usage_percent",
    "network_delay": "network_latency_ms",
    "packet_loss": "packet_loss_percent",
    "multi_robot_interference": "network_latency_ms",
    "wheel_slip": "cmd_odom_slip_ratio",
    "low_battery": "battery_voltage_v",
    "lidar_noise": "lidar_outlier_rate",
    "emergency_stop": "emergency_stop_event",
    "obstacle_near": "min_lidar_distance_m",
}


# scenarios that also move a channel, kept out of its reference group
ALSO_ACT_ON = {
    "network_latency_ms": ["network_delay", "multi_robot_interference", "packet_loss"],
    "packet_loss_percent": ["packet_loss", "multi_robot_interference"],
}


# Fault windows written in the generator script released with the data
# (scripts/generate_synthetic_robotic_iot_dataset_full.py in the Zenodo archive): the
# emergency stop acts for 135 s < t < 185 s and the obstacle for 90 s < t < 210 s, t being
# the elapsed time of the stream; every other fault acts on every row of its runs, and the
# nominal scenario has none. At 2 Hz, t = step / 2.
GENERATOR_WINDOWS_S = {"emergency_stop": (135.0, 185.0), "obstacle_near": (90.0, 210.0)}
NOMINAL = "normal_navigation"


def fault_active(df: pd.DataFrame, step: pd.Series | None = None) -> pd.Series:
    """Per-row anomaly label from the generator: 1 where a fault acts on the row."""
    step = add_step(df) if step is None else step
    t = step / 2.0
    active = (df["scenario_name"] != NOMINAL).astype(int)
    for scen, (lo, hi) in GENERATOR_WINDOWS_S.items():
        m = df["scenario_name"] == scen
        active[m & ~((t > lo) & (t < hi))] = 0
    return active


def add_step(df: pd.DataFrame) -> pd.Series:
    """Position of each row inside its stream (0..599), in the original row order."""
    o = time_order(df)
    return o.groupby(STREAM).cumcount().reindex(df.index)


def history_features(df: pd.DataFrame, cols: list[str], windows=WINDOWS,
                     expanding: bool = False) -> pd.DataFrame:
    """Causal per-stream features: change since the previous row, rolling mean and SD over
    each window, and optionally the mean over the whole past of the stream."""
    o = time_order(df)
    g = o.groupby(STREAM, sort=False)[cols]
    parts = {}
    d = g.diff().fillna(0.0)
    parts.update({f"{c}__diff1": d[c] for c in cols})
    for w in windows:
        r = g.rolling(w, min_periods=1)
        mean = r.mean().reset_index(level=[0, 1], drop=True)
        sd = r.std().reset_index(level=[0, 1], drop=True).fillna(0.0)
        parts.update({f"{c}__mean{w}": mean[c] for c in cols})
        parts.update({f"{c}__sd{w}": sd[c] for c in cols})
    if expanding:
        e = g.expanding().mean().reset_index(level=[0, 1], drop=True)
        parts.update({f"{c}__mean_all": e[c] for c in cols})
    return pd.DataFrame(parts).reindex(df.index)


def onset_profile(df: pd.DataFrame, z: float = 6.0, signature: dict | None = None,
                  also_act_on: dict | None = None) -> pd.DataFrame:
    """For each fault, the steps at which its signature channel departs from the other
    scenarios at the same step.

    At every step, the mean over the 20 streams of the fault is compared with the mean
    over the streams of all other synthetic scenarios (normal_navigation is excluded
    because only it is calibrated to the real pilot), in units of the pooled standard
    error. A step is active when |z| exceeds the threshold. ``signature`` and
    ``also_act_on`` replace the module defaults (one channel per fault, and the other
    scenarios that also move a channel).
    """
    signature = SIGNATURE if signature is None else signature
    also_act_on = ALSO_ACT_ON if also_act_on is None else also_act_on
    step = add_step(df)
    rows = []
    for scen, col in signature.items():
        # reference: synthetic scenarios that do not act on this channel
        ref_mask = ~df.scenario_name.isin([scen, "normal_navigation", *also_act_on.get(col, [])])
        a = df.loc[df.scenario_name == scen, col].groupby(step).agg(["mean", "var", "count"])
        b = df.loc[ref_mask, col].groupby(step).agg(["mean", "var", "count"])
        se = np.sqrt(a["var"] / a["count"] + b["var"] / b["count"]).replace(0, np.nan)
        zz = ((a["mean"] - b["mean"]) / se).fillna(0.0)
        # a channel that is constant in both groups but differs (e.g. a 0/1 event) is active
        const_diff = (a["var"] == 0) & (b["var"] == 0) & (a["mean"] != b["mean"])
        active = (zz.abs() > z) | const_diff
        steps = active[active].index.to_numpy()
        rows.append({"scenario": scen, "channel": col,
                     "first_active_step": int(steps.min()) if len(steps) else None,
                     "last_active_step": int(steps.max()) if len(steps) else None,
                     "n_active_steps": int(len(steps)),
                     "active_share": len(steps) / len(active)})
    return pd.DataFrame(rows)
