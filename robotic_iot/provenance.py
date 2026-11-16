"""Where the perfect anomaly score comes from: the per-run label or the calibration of the
nominal scenario.

Only the normal_navigation rows of the calibrated file were aligned to the pilot
recordings, on the 11 columns of CALIBRATED; the nine fault scenarios keep the
distributions of the generator. A row of a fault run can therefore be told from a nominal
row by its calibrated channels even where no fault acts on it. This module holds the
model-free tools used to separate the two explanations:

- ``best_threshold``: the exact best F1 of a one-feature rule ``x >= t`` or ``x <= t``,
  by a sorted sweep over the distinct values of the feature (the threshold counterpart of
  ``label_audit.oracle_f1_sweep``);
- ``threshold_out_of_fold``: the same rule chosen on training folds and scored on the
  held-out runs;
- ``binned_rule_out_of_group``: any rule that reads one feature through quantile bins,
  chosen on other runs (``label_audit.oracle_f1_out_of_group`` with bins as cells);
- ``run_permutation_null``: scores of the same pipeline with the labels of whole runs
  shuffled, for a permutation p-value that respects the grouping.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from label_audit import oracle_f1_out_of_group

# Columns of the nominal rows aligned to the pilot recordings (LD08 LiDAR and ROS topic
# rate; Jetson Nano edge metrics). scripts/iot_provenance.py checks this list against the
# uncalibrated file of the same archive.
CALIBRATED = [
    "min_lidar_distance_m", "mean_lidar_distance_m", "lidar_distance_std_m", "obstacle_density",
    "lidar_outlier_rate", "ros_topic_rate_hz", "cpu_usage_percent", "ram_usage_percent",
    "gpu_usage_percent", "device_temperature_c", "edge_processing_time_ms",
]
# engineered features computed from calibrated columns (robotic_iot.features)
CALIBRATED_DERIVED = ["lidar_instability", "compute_stress"]

# Channels on which the emergency stop or the obstacle acts inside its window in the
# generator script: commanded and odometry velocity, the stop event, LiDAR distances and
# obstacle density, the pose integrated from the velocities, and the engineered velocity
# error. Outside its window neither fault changes any other channel.
WINDOW_SIGNATURE = [
    "cmd_linear_velocity_mps", "cmd_angular_velocity_rps", "odom_linear_velocity_mps",
    "odom_x_m", "odom_y_m", "yaw_rad", "emergency_stop_event", "min_lidar_distance_m",
    "mean_lidar_distance_m", "obstacle_density", "velocity_tracking_error",
]


def _sweep(values: np.ndarray, y: np.ndarray, descending: bool) -> tuple[np.ndarray, ...]:
    """TP and flagged counts when flagging every row at or beyond each distinct value."""
    u, inv = np.unique(values, return_inverse=True)
    pos = np.bincount(inv, weights=y, minlength=len(u))
    cnt = np.bincount(inv, minlength=len(u)).astype(float)
    if descending:
        u, pos, cnt = u[::-1], pos[::-1], cnt[::-1]
    return u, np.cumsum(pos), np.cumsum(cnt)


def best_threshold(x, y) -> dict:
    """Exact best F1 over the rules ``flag x >= t`` and ``flag x <= t``.

    With P positives, flagging the rows at or above the j-th largest distinct value gives
    ``F1 = 2 TP_j / (n_j + P)``; the sweep evaluates every j in both directions, so the
    maximum is exact. The returned threshold is the midpoint between the last flagged and
    the first unflagged distinct value, so the rule can be applied to new rows.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    P = y.sum()
    if P == 0:
        raise ValueError("no positive rows; F1 is undefined")
    best = None
    for direction, desc in (("high", True), ("low", False)):
        u, tp, n = _sweep(x, y, desc)
        f1 = 2 * tp / (n + P)
        j = int(np.argmax(f1))
        nxt = u[j + 1] if j + 1 < len(u) else (u[j] - 1.0 if desc else u[j] + 1.0)
        cand = {"f1": float(f1[j]), "direction": direction, "threshold": float((u[j] + nxt) / 2),
                "tp": int(tp[j]), "fp": int(n[j] - tp[j]), "fn": int(P - tp[j]),
                "precision": float(tp[j] / n[j]), "recall": float(tp[j] / P)}
        if best is None or cand["f1"] > best["f1"]:
            best = cand
    return best


def apply_threshold(x, rule: dict) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if rule["direction"] == "high":
        return (x >= rule["threshold"]).astype(int)
    return (x <= rule["threshold"]).astype(int)


def pooled_f1(y, pred) -> float:
    y, pred = np.asarray(y), np.asarray(pred)
    tp = int(((pred == 1) & (y == 1)).sum())
    return 2 * tp / (int(pred.sum()) + int(y.sum()))


def threshold_out_of_fold(x, y, split) -> dict:
    """Threshold chosen on the training rows of each fold, applied to its test rows;
    predictions pooled over folds and scored once."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y)
    pred = np.zeros(len(y), dtype=int)
    for a, b in split:
        pred[b] = apply_threshold(x[b], best_threshold(x[a], y[a]))
    return {"f1": pooled_f1(y, pred), "pred": pred}


def binned_rule_out_of_group(x, y, groups, n_bins: int = 100, seed: int = 0) -> float:
    """Best rule that reads one feature through quantile bins, chosen on other runs.

    The bin edges use the feature values only (no labels), so computing them on all rows
    leaks nothing; the flagged bins are chosen on the training runs of each fold.
    """
    bins = pd.qcut(pd.Series(np.asarray(x, dtype=float)), q=n_bins, labels=False, duplicates="drop")
    return float(oracle_f1_out_of_group(np.asarray(y), bins.to_numpy(), np.asarray(groups),
                                        n_splits=5, random_state=seed)["f1"])


def run_permutation_null(score: Callable[[np.ndarray], float], y: np.ndarray, groups: np.ndarray,
                         n_perm: int, seed: int = 0) -> np.ndarray:
    """Scores of ``score(y_perm)`` where whole runs swap labels.

    ``y`` must be constant within each group; each permutation shuffles the run labels
    and gives every row the label of its run, so the null keeps the grouping and the
    class balance of the data.

    For a binary label, a draw that reproduces the observed split of the runs into two
    classes, or the same split with the class names swapped, is drawn again: a model
    refitted on swapped names scores exactly as on the observed labels, so such a draw
    is the observed configuration, which ``permutation_p`` already counts once.
    """
    g = pd.Series(np.asarray(groups))
    per_run = pd.Series(np.asarray(y)).groupby(g).agg(["min", "max"])
    if (per_run["min"] != per_run["max"]).any():
        raise ValueError("the label varies within a group; a run permutation is undefined")
    labels = per_run["min"]
    observed = labels.to_numpy()
    binary = set(np.unique(observed)) <= {0, 1}
    if binary and min(observed.sum(), len(observed) - observed.sum()) < 2:
        raise ValueError("too few runs per class for a permutation null")
    rng = np.random.default_rng(seed)
    out = np.empty(n_perm)
    for i in range(n_perm):
        while True:
            p = rng.permutation(observed)
            if not binary or not ((p == observed).all() or (p == 1 - observed).all()):
                break
        perm = pd.Series(p, index=labels.index)
        out[i] = score(g.map(perm).to_numpy())
    return out


def permutation_p(observed: float, null: np.ndarray) -> float:
    """One-sided p-value with the observed statistic counted in the null."""
    return float((1 + np.sum(null >= observed)) / (1 + len(null)))
