"""Model-free analyses of the course version: label structure, the severity generator,
the two ceilings, the mutual-information check and the substitution experiments."""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.stats import norm
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import f1_score, r2_score
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

from label_audit import eta_squared as _eta_squared
from label_audit import label_mixed_groups, oracle_f1_sweep

from .features import DANGER_THRESHOLD

SEED = 42
DESCRIPTIVE_FEATURES = [
    "cmd_linear_velocity_mps", "odom_linear_velocity_mps", "cmd_odom_slip_ratio",
    "battery_voltage_v", "min_lidar_distance_m", "lidar_distance_std_m", "lidar_outlier_rate",
    "cpu_usage_percent", "device_temperature_c", "edge_processing_time_ms",
    "network_latency_ms", "packet_loss_percent",
]
BOUNDARY_SCENARIOS = ["wheel_slip", "low_battery", "cpu_stress", "packet_loss"]


def run_purity(df: pd.DataFrame) -> pd.DataFrame:
    """Pure and mixed runs for the per-run and the per-timestamp label."""
    rows = []
    for col in ["anomaly_label", "severity_high"]:
        r = label_mixed_groups(df[col], df["run_id"])
        rows.append({"target": col, "pure_runs": r.n_pure, "mixed_runs": r.n_mixed})
    return pd.DataFrame(rows)


def time_order(df: pd.DataFrame) -> pd.DataFrame:
    """Rows in true time order inside each stream.

    Every run holds two robots (robot_id), 600 rows each over the same 300 s at 2 Hz, so a
    run is two streams with identical timestamps. Timestamps also mix two string formats
    ("...:00Z" and "...:00.500000Z"), which do not sort correctly as text. Sorting by the
    timestamp string, as the course notebook did, interleaves the two robots and misorders
    half-second rows; the stream key is (run_id, robot_id) and time must be parsed.
    """
    t = pd.to_datetime(df["timestamp"], format="ISO8601")
    return df.assign(_t=t).sort_values(["run_id", "robot_id", "_t"], kind="stable").drop(columns="_t")


def label_transitions(df: pd.DataFrame) -> pd.Series:
    """Number of severity_high changes along time, summed over the two streams of each run."""
    def n_changes(s: pd.Series) -> int:
        v = s.to_numpy()
        return int((v[1:] != v[:-1]).sum())
    per_stream = time_order(df).groupby(["run_id", "robot_id"])["severity_high"].apply(n_changes)
    return per_stream.groupby(level="run_id").sum()


def generator_table(df: pd.DataFrame) -> pd.DataFrame:
    """Per-scenario mean and SD of severity, and the danger rate predicted in closed form,
    1 - Phi((0.7 - mu) / sigma), from the unrounded mu and sigma."""
    g = df.groupby("scenario_name")["anomaly_severity"]
    t = pd.DataFrame({"mu": g.mean(), "sigma": g.std()})
    t["danger_pct_theory"] = 100 * (1 - norm.cdf((DANGER_THRESHOLD - t["mu"]) / t["sigma"]))
    t["danger_pct_observed"] = 100 * df.groupby("scenario_name")["severity_high"].mean()
    t["abs_error_pp"] = (t["danger_pct_theory"] - t["danger_pct_observed"]).abs()
    return t.sort_values("mu", ascending=False).reset_index()


def eta_squared(y: pd.Series, factor: pd.Series) -> tuple[float, float]:
    """Share of the variance of y explained by the factor, and the pooled within-level SD
    (label_audit.eta_squared)."""
    r = _eta_squared(y, factor)
    return r.eta_squared, r.pooled_within_sd


def oracle_sweep(df: pd.DataFrame, factor: str = "scenario_name") -> pd.DataFrame:
    """F1 of flagging every row of the k levels with the highest danger rate, k = 1..10
    (label_audit.oracle_f1_sweep).

    Inside a scenario the label carries no sensor signal, so a perfect scenario classifier
    can only make one decision per scenario; the maximum over k is the per-timestamp
    ceiling.
    """
    c = oracle_f1_sweep(df["severity_high"], df[factor]).curve
    return pd.DataFrame({"k": c["k"], "scenario_added": c["level_added"], "TP": c["tp"],
                         "FP": c["fp"], "FN": c["fn"], "precision": c["precision"],
                         "F1": c["f1"]}).reset_index(drop=True)


def residual_r2(df: pd.DataFrame, features: list[str], tr: np.ndarray, te: np.ndarray) -> float:
    """R2 of LightGBM fitted to the within-scenario residual y - mean_s(y), on the hold-out."""
    resid = df["anomaly_severity"] - df.groupby("scenario_name")["anomaly_severity"].transform("mean")
    m = LGBMRegressor(n_estimators=100, random_state=SEED, verbose=-1)
    m.fit(df[features].iloc[tr], resid.iloc[tr])
    return float(r2_score(resid.iloc[te], m.predict(df[features].iloc[te])))


def mutual_information(df: pd.DataFrame, features: list[str]) -> dict:
    """Summed MI between X and severity_high, globally and inside each boundary scenario."""
    per = []
    for s in BOUNDARY_SCENARIOS:
        g = df[df.scenario_name == s].sample(8000, random_state=SEED)
        mi = mutual_info_classif(g[features], g.severity_high, random_state=SEED)
        per.append({"scenario": s, "sum_MI": float(mi.sum()),
                    "top_feature": features[int(np.argmax(mi))]})
    g = df.sample(20000, random_state=SEED)
    glob = float(mutual_info_classif(g[features], g.severity_high, random_state=SEED).sum())
    cond = float(np.mean([p["sum_MI"] for p in per]))
    return {"global_sum_MI": glob, "conditioned_mean_sum_MI": cond, "ratio": cond / glob,
            "per_scenario": per}


def within_scenario_contrast(df: pd.DataFrame) -> pd.DataFrame:
    """Mean sensor values of safe vs dangerous rows inside the three largest boundary scenarios."""
    sub = df[df.scenario_name.isin(["low_battery", "wheel_slip", "cpu_stress"])]
    return (sub.groupby(["scenario_name", "severity_high"])
            .agg(n=("run_id", "size"), battery=("battery_voltage_v", "mean"),
                 slip=("cmd_odom_slip_ratio", "mean"), cpu=("cpu_usage_percent", "mean"))
            .reset_index())


def substitution(df: pd.DataFrame, features: list[str], tr: np.ndarray, te: np.ndarray,
                 oracle_subset: list[str]) -> dict:
    """Replace the danger and severity models by the scenario classifier plus a lookup.

    All numbers are on the single grouped hold-out, so the direct model and the lookup are
    scored on the same rows.
    """
    train, test = df.iloc[tr], df.iloc[te]
    le = LabelEncoder().fit(df["scenario_name"])
    clf = XGBClassifier(n_estimators=100, random_state=SEED, tree_method="hist", verbosity=0)
    clf.fit(train[features], le.transform(train["scenario_name"]))
    proba = clf.predict_proba(test[features])
    pred_s = le.inverse_transform(proba.argmax(axis=1))

    direct_danger = XGBClassifier(n_estimators=100, random_state=SEED, tree_method="hist",
                                  verbosity=0).fit(train[features], train["severity_high"])
    mu_train = train.groupby("scenario_name")["anomaly_severity"].mean()
    direct_reg = LGBMRegressor(n_estimators=100, random_state=SEED, verbose=-1)
    sev_direct = direct_reg.fit(train[features], train["anomaly_severity"]).predict(test[features])
    sev_soft = proba @ mu_train.reindex(le.classes_).to_numpy()

    y_d, y_s = test["severity_high"], test["anomaly_severity"]
    return {
        "danger_F1_direct": float(f1_score(y_d, direct_danger.predict(test[features]))),
        "danger_F1_lookup_predicted_scenario": float(f1_score(y_d, np.isin(pred_s, oracle_subset))),
        "danger_F1_lookup_true_scenario": float(f1_score(y_d, test["scenario_name"].isin(oracle_subset))),
        "severity_R2_direct": float(r2_score(y_s, sev_direct)),
        "severity_R2_hard_lookup": float(r2_score(y_s, mu_train.reindex(pred_s).to_numpy())),
        "severity_R2_soft_lookup": float(r2_score(y_s, sev_soft)),
        "corr_soft_lookup_vs_direct": float(np.corrcoef(sev_soft, sev_direct)[0, 1]),
    }


def descriptive(df: pd.DataFrame) -> pd.DataFrame:
    d = df[DESCRIPTIVE_FEATURES].agg(["mean", "std", "min", "median", "max"]).T
    return d.reset_index(names="feature")


def outliers_by_scenario(df: pd.DataFrame, latency_ms: float = 100) -> pd.Series:
    """Rows with network latency above 100 ms, by scenario: the extremes are the faults."""
    return df.loc[df["network_latency_ms"] > latency_ms, "scenario_name"].value_counts()
