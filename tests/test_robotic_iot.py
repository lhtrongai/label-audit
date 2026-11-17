"""Tests of the modelling pipeline on small synthetic frames with known answers (no dataset needed)."""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from robotic_iot import analysis, evaluate, features

RAW_COLUMNS = (
    "timestamp,run_id,scenario_id,scenario_name,robot_id,device_id,cmd_linear_velocity_mps,"
    "cmd_angular_velocity_rps,odom_linear_velocity_mps,odom_x_m,odom_y_m,yaw_rad,battery_voltage_v,"
    "cmd_odom_slip_ratio,emergency_stop_event,min_lidar_distance_m,mean_lidar_distance_m,"
    "lidar_distance_std_m,obstacle_density,lidar_outlier_rate,ros_topic_rate_hz,edge_device_id,"
    "cpu_usage_percent,ram_usage_percent,gpu_usage_percent,device_temperature_c,"
    "edge_processing_time_ms,network_device_id,network_latency_ms,packet_loss_percent,jitter_ms,"
    "dropped_message_count,synchronization_drift_ms,anomaly_label,anomaly_severity,data_origin,"
    "calibration_status,calibration_reference"
).split(",")
TEXT = {"timestamp", "run_id", "scenario_id", "scenario_name", "robot_id", "device_id",
        "edge_device_id", "network_device_id", "data_origin", "calibration_status",
        "calibration_reference"}


def synthetic(n_scen=4, runs_per=5, rows_per=20, seed=0):
    rng = np.random.default_rng(seed)
    n = n_scen * runs_per * rows_per
    df = pd.DataFrame({c: rng.random(n) for c in RAW_COLUMNS if c not in TEXT})
    scen = np.repeat(np.arange(n_scen), runs_per * rows_per)
    run = np.repeat(np.arange(n_scen * runs_per), rows_per)
    df["scenario_name"] = [f"s{i}" for i in scen]
    df["run_id"] = [f"r{i:03d}" for i in run]
    df["timestamp"] = np.tile(np.arange(rows_per), n_scen * runs_per)
    for c in TEXT - {"scenario_name", "run_id", "timestamp"}:
        df[c] = "x"
    mu = np.array([0.9, 0.7, 0.5, 0.1])[scen]
    df["anomaly_severity"] = rng.normal(mu, 0.03)
    df["anomaly_label"] = (scen > 0).astype(int)
    return df[RAW_COLUMNS]


def test_prepare_gives_29_single_timestamp_features():
    df, feats = features.prepare(synthetic())
    assert len(feats) == 29 and "calibration_reference" not in df
    assert not set(feats) & set(features.NON_FEATURES)
    r = df.iloc[0]
    assert r.velocity_tracking_error == pytest.approx(abs(r.cmd_linear_velocity_mps - r.odom_linear_velocity_mps))
    assert r.network_health == pytest.approx(r.network_latency_ms * (1 + r.packet_loss_percent / 100) + r.jitter_ms)
    assert set(df.severity_high) <= {0, 1}


@pytest.mark.parametrize("task", ["regression", "classification"])
def test_folds_keep_runs_whole_and_cover_every_row_once(task):
    df, _ = features.prepare(synthetic())
    y = df.anomaly_severity if task == "regression" else df.severity_high
    split = evaluate.folds(task, y, df.run_id)
    seen = np.concatenate([b for _, b in split])
    assert sorted(seen) == list(range(len(df)))
    for a, b in split:
        assert not set(df.run_id.iloc[a]) & set(df.run_id.iloc[b])


def test_folds_are_deterministic_and_do_not_depend_on_x():
    df, _ = features.prepare(synthetic())
    s1 = evaluate.folds("classification", df.severity_high, df.run_id)
    s2 = evaluate.folds("classification", df.severity_high, df.run_id)
    assert all((a1 == a2).all() for (a1, _), (a2, _) in zip(s1, s2))


def test_eta_squared_matches_definition():
    y = pd.Series([1.0, 1.2, 3.0, 3.4, 5.0, 5.0])
    f = pd.Series(list("aabbcc"))
    ss_w = 0.02 + 0.08 + 0.0
    ss_t = ((y - y.mean()) ** 2).sum()
    eta2, sd = analysis.eta_squared(y, f)
    assert eta2 == pytest.approx(1 - ss_w / ss_t)
    assert sd == pytest.approx(np.sqrt(ss_w / 3))


def test_oracle_sweep_on_hand_case():
    # scenario A: 10 rows all positive; B: 10 rows, 4 positive; C: 10 rows none positive
    df = pd.DataFrame({"scenario_name": list("A" * 10 + "B" * 10 + "C" * 10),
                       "severity_high": [1] * 10 + [1] * 4 + [0] * 6 + [0] * 10})
    o = analysis.oracle_sweep(df)
    # k=1: TP 10, FP 0, FN 4 -> F1 = 20/24; k=2: TP 14, FP 6, FN 0 -> 28/34
    assert o.F1.tolist()[:2] == pytest.approx([20 / 24, 28 / 34])
    assert o.loc[o.F1.idxmax(), "k"] == 1


def test_closed_form_danger_rate_on_large_gaussian_sample():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"scenario_name": ["s"] * 200_000,
                       "anomaly_severity": rng.normal(0.7, 0.035, 200_000)})
    df["severity_high"] = (df.anomaly_severity > 0.7).astype(int)
    g = analysis.generator_table(df)
    assert g.danger_pct_theory.iloc[0] == pytest.approx(g.danger_pct_observed.iloc[0], abs=0.5)


def test_run_purity_counts_mixed_runs():
    df, _ = features.prepare(synthetic())
    p = analysis.run_purity(df).set_index("target")
    assert p.loc["anomaly_label", "mixed_runs"] == 0
    assert p.loc["severity_high"].sum() == df.run_id.nunique()


def test_history_features_are_causal_and_stay_inside_a_stream():
    from robotic_iot import temporal
    df = pd.DataFrame({
        "run_id": ["r1"] * 6 + ["r2"] * 3,
        "robot_id": ["a", "a", "a", "b", "b", "b", "a", "a", "a"],
        "timestamp": ["2026-01-01T00:00:01Z", "2026-01-01T00:00:00Z", "2026-01-01T00:00:00.500000Z"] * 3,
        "x": [3.0, 1.0, 2.0, 30.0, 10.0, 20.0, 300.0, 100.0, 200.0],
    })
    h = temporal.history_features(df, ["x"], windows=(2,), expanding=True)
    # row 0 is the latest row (t = 1 s) of stream r1/a: previous rows are 1 then 2
    assert h.loc[0, "x__diff1"] == 1.0
    assert h.loc[0, "x__mean2"] == 2.5
    assert h.loc[0, "x__mean_all"] == 2.0
    # first row in time of each stream sees only itself
    assert h.loc[1, "x__mean_all"] == 1.0 and h.loc[4, "x__mean_all"] == 10.0 and h.loc[7, "x__mean_all"] == 100.0
    assert h.loc[1, "x__sd2"] == 0.0


def test_corrected_t_matches_hand_computation():
    from robotic_iot import paired_tests
    d = np.array([0.01, 0.02, 0.015, 0.005, 0.02])
    r = paired_tests.corrected_t(d, [80] * 5, [20] * 5)
    se = np.sqrt((1 / 5 + 0.25) * d.var(ddof=1))
    assert r["t"] == pytest.approx(d.mean() / se)
    from scipy import stats
    assert r["p"] == pytest.approx(2 * stats.t.sf(d.mean() / se, 4))
    # the correction makes the test more conservative than the plain paired t-test
    assert r["p"] > stats.ttest_1samp(d, 0).pvalue


def test_holm_adjustment():
    from robotic_iot import paired_tests
    p = pd.Series({"a": 0.01, "b": 0.04, "c": 0.03})
    adj = paired_tests.holm(p)
    assert adj["a"] == pytest.approx(0.03) and adj["c"] == pytest.approx(0.06) and adj["b"] == pytest.approx(0.06)


def test_balanced_group_folds_give_equal_groups_per_stratum():
    groups = pd.Series(np.repeat([f"r{i}" for i in range(20)], 3))
    strata = pd.Series(np.repeat(np.arange(20) % 4, 3))
    split = list(evaluate.balanced_group_folds(groups, strata, 5, seed=1))
    for a, b in split:
        assert not set(groups.iloc[a]) & set(groups.iloc[b])
        assert pd.Series(strata.iloc[b].to_numpy()).groupby(groups.iloc[b].to_numpy()).first().value_counts().tolist() == [1, 1, 1, 1]
    assert sorted(np.concatenate([b for _, b in split])) == list(range(60))


@pytest.mark.parametrize("seed", range(20))
def test_best_threshold_equals_brute_force(seed):
    from robotic_iot import provenance
    rng = np.random.default_rng(seed)
    n = 40
    x = rng.integers(0, 12, n).astype(float)  # ties on purpose
    y = (rng.random(n) < 0.4 + 0.04 * x).astype(int)
    if y.sum() == 0:
        y[0] = 1
    best = 0.0
    for t in np.unique(x):
        for pred in ((x >= t).astype(int), (x <= t).astype(int)):
            tp = int(((pred == 1) & (y == 1)).sum())
            best = max(best, 2 * tp / (pred.sum() + y.sum()))
    r = provenance.best_threshold(x, y)
    assert r["f1"] == pytest.approx(best)
    # the returned rule reproduces its own score
    assert provenance.pooled_f1(y, provenance.apply_threshold(x, r)) == pytest.approx(r["f1"])


def test_best_threshold_separable_feature_reaches_one():
    from robotic_iot import provenance
    x = np.array([7.8] * 5 + [2.0, 1.9, 2.1, 1.7, 2.3])
    y = np.array([0] * 5 + [1] * 5)
    r = provenance.best_threshold(x, y)
    assert r["f1"] == 1.0 and r["direction"] == "low" and 2.3 < r["threshold"] < 7.8


def test_fault_active_follows_the_generator_windows():
    from robotic_iot import temporal
    steps = np.arange(600)
    df = pd.DataFrame({"scenario_name": ["emergency_stop"] * 600 + ["obstacle_near"] * 600
                       + ["normal_navigation"] * 600 + ["wheel_slip"] * 600})
    a = temporal.fault_active(df, step=pd.Series(np.tile(steps, 4)))
    stop, obst, nom, slip = (a.iloc[i * 600:(i + 1) * 600].to_numpy() for i in range(4))
    assert np.flatnonzero(stop).tolist() == list(range(271, 370))     # 135 s < t < 185 s
    assert np.flatnonzero(obst).tolist() == list(range(181, 420))     # 90 s < t < 210 s
    assert nom.sum() == 0 and slip.sum() == 600


def test_run_permutation_keeps_runs_whole():
    from robotic_iot import provenance
    groups = np.repeat(np.arange(6), 4)
    y = np.repeat([0, 0, 0, 1, 1, 1], 4)
    seen = []
    provenance.run_permutation_null(lambda yp: seen.append(yp.copy()) or 0.0, y, groups, 5, seed=3)
    for yp in seen:
        assert yp.sum() == y.sum()
        assert (pd.Series(yp).groupby(groups).nunique() == 1).all()
        # the observed split of runs and its swapped version are never drawn
        assert not (yp == y).all() and not (yp == 1 - y).all()
    with pytest.raises(ValueError):
        provenance.run_permutation_null(lambda yp: 0.0, np.r_[1, y[1:]], groups, 1)


def test_generator_window_rows_and_bounds():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from iot_generator_audit import f1, window_rows

    assert window_rows(90, 210) == {"before": 181, "inside": 239, "after": 180}
    assert window_rows(135, 185) == {"before": 271, "inside": 99, "after": 230}
    # nine fault scenarios of 600 rows against 600 nominal rows: flag-every-row F1 is 18/19
    assert abs(f1(5400, 600, 0) - 18 / 19) < 1e-15


def test_provenance_columns_never_features():
    from robotic_iot import features

    raw = pd.DataFrame({c: [0.0, 1.0] for c in [
        "cmd_linear_velocity_mps", "cmd_angular_velocity_rps", "odom_linear_velocity_mps", "odom_x_m", "odom_y_m",
        "yaw_rad", "battery_voltage_v", "cmd_odom_slip_ratio", "emergency_stop_event", "min_lidar_distance_m",
        "mean_lidar_distance_m", "lidar_distance_std_m", "obstacle_density", "lidar_outlier_rate", "ros_topic_rate_hz",
        "cpu_usage_percent", "ram_usage_percent", "gpu_usage_percent", "device_temperature_c", "edge_processing_time_ms",
        "network_latency_ms", "packet_loss_percent", "jitter_ms", "dropped_message_count", "synchronization_drift_ms",
        "anomaly_label", "anomaly_severity"]})
    for c in ["timestamp", "run_id", "scenario_id", "scenario_name", "robot_id", "device_id", "edge_device_id",
              "network_device_id", "data_origin", "calibration_status", "calibration_reference"]:
        raw[c] = ["a", "b"]
    _, feats = features.prepare(raw)
    assert len(feats) == 29
    assert not {"data_origin", "calibration_status", "calibration_reference"} & set(feats)
