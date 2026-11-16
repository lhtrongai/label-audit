"""Course-version preprocessing: one drop, four single-timestamp features, three targets."""

from __future__ import annotations

import pandas as pd

DANGER_THRESHOLD = 0.7

# Identifiers, provenance and targets; never part of X. run_id is kept outside X as the
# grouping key for every split.
NON_FEATURES = [
    "timestamp", "run_id", "scenario_id", "scenario_name", "robot_id", "device_id",
    "edge_device_id", "network_device_id", "data_origin", "calibration_status",
    "anomaly_label", "anomaly_severity", "severity_high",
]
ENGINEERED = ["velocity_tracking_error", "network_health", "lidar_instability", "compute_stress"]


def prepare(raw: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Return the working frame and the 29 feature names.

    calibration_reference names the pilot source a row was calibrated against; it is
    provenance, not measurement, and 90 % empty, so it is dropped rather than imputed.
    Every engineered feature uses one timestamp only, so no run-level statistic can
    enter X.
    """
    # the uncalibrated file of the same archive has no provenance columns
    df = raw.drop(columns=["calibration_reference"], errors="ignore").copy()
    df["velocity_tracking_error"] = (df["cmd_linear_velocity_mps"] - df["odom_linear_velocity_mps"]).abs()
    # latency and jitter are delays and add; packet loss is a proportion and multiplies
    df["network_health"] = df["network_latency_ms"] * (1 + df["packet_loss_percent"] / 100) + df["jitter_ms"]
    df["lidar_instability"] = df["lidar_distance_std_m"] * df["lidar_outlier_rate"]
    df["compute_stress"] = df[["cpu_usage_percent", "ram_usage_percent", "gpu_usage_percent"]].mean(axis=1)
    df["severity_high"] = (df["anomaly_severity"] > DANGER_THRESHOLD).astype(int)
    features = [c for c in df.columns if c not in NON_FEATURES]
    if len(features) != 29 or df[features].isna().any().any():
        raise ValueError(f"expected 29 complete features, got {len(features)}")
    return df, features
