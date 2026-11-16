"""Two-table SQLite view of the benchmark and a runner for the queries in sql/."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

SENSOR_COLUMNS = [
    "run_id", "scenario_name", "timestamp", "anomaly_label", "anomaly_severity", "severity_high",
    "min_lidar_distance_m", "obstacle_density", "battery_voltage_v", "cpu_usage_percent",
    "network_latency_ms", "packet_loss_percent", "cmd_odom_slip_ratio",
]


def build_db(df: pd.DataFrame) -> sqlite3.Connection:
    con = sqlite3.connect(":memory:")
    df[SENSOR_COLUMNS].to_sql("sensors", con, index=False)
    (df.groupby("run_id").agg(scenario_name=("scenario_name", "first"), n_rows=("run_id", "size"))
       .reset_index().to_sql("run_info", con, index=False))
    return con


def run_all(df: pd.DataFrame, sql_dir: Path) -> dict[str, pd.DataFrame]:
    con = build_db(df)
    try:
        return {p.stem: pd.read_sql_query(p.read_text(), con) for p in sorted(Path(sql_dir).glob("*.sql"))}
    finally:
        con.close()
