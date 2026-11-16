"""Run-grouped splits and the CV harness that produces every course-version table.

All reported results are five-fold StratifiedGroupKFold(shuffle=True, random_state=42)
grouped by run_id; severity regression uses GroupKFold(5) because its target is
continuous. The single GroupShuffleSplit hold-out is kept for the appendix comparison.
Fold assignment depends only on (y, groups), so two feature sets scored on the same
target see identical folds and can be compared fold by fold.
"""

from __future__ import annotations

import time
from typing import Callable, Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, StratifiedGroupKFold

SEED = 42
N_FOLDS = 5


def folds(task: str, y: pd.Series, groups: pd.Series, n_splits: int = N_FOLDS,
          seed: int = SEED, strata: pd.Series | None = None) -> list[tuple[np.ndarray, np.ndarray]]:
    """Fold indices for a task; asserts that no run appears on both sides.

    The course version used unshuffled GroupKFold for regression. On this benchmark that
    happens to put exactly two runs of every scenario in each fold, because run ids cycle
    through the scenarios. Shuffled GroupKFold does not, and R2 then swings with the
    scenario mix of the test fold (0.52 to 0.90 per fold for the same model). Extra
    repeats (any seed other than 42) therefore stratify the run assignment by scenario
    (pass strata) exactly, which keeps the course balance.
    """
    if task == "regression":
        if seed == SEED:
            it = GroupKFold(n_splits=n_splits).split(np.zeros(len(y)), y, groups=groups)
        else:
            if strata is None:
                raise ValueError("regression repeats need strata (the scenario of each row)")
            it = balanced_group_folds(groups, strata, n_splits, seed)
    else:
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        it = cv.split(np.zeros(len(y)), y, groups=groups)
    out = []
    for a, b in it:
        if set(groups.iloc[a]) & set(groups.iloc[b]):
            raise AssertionError("a run appears in both train and test")
        out.append((a, b))
    return out


def balanced_group_folds(groups: pd.Series, strata: pd.Series, n_splits: int, seed: int):
    """Shuffle the groups of each stratum and deal them to the folds in turn, so every fold
    gets the same number of groups per stratum (when the counts divide evenly)."""
    rng = np.random.default_rng(seed)
    g = pd.DataFrame({"group": groups.to_numpy(), "stratum": np.asarray(strata)}).drop_duplicates("group")
    fold_of = {}
    for _, members in g.groupby("stratum", sort=True):
        order = rng.permutation(members["group"].to_numpy())
        fold_of.update({grp: i % n_splits for i, grp in enumerate(order)})
    f = groups.map(fold_of).to_numpy()
    idx = np.arange(len(groups))
    for k in range(n_splits):
        yield idx[f != k], idx[f == k]


def holdout(groups: pd.Series, test_size: float = 0.2, seed: int = SEED):
    a, b = next(GroupShuffleSplit(test_size=test_size, random_state=seed)
                .split(np.zeros(len(groups)), groups=groups))
    if set(groups.iloc[a]) & set(groups.iloc[b]):
        raise AssertionError("a run appears in both train and test")
    return a, b


def regression_scores(y, p) -> dict:
    mse = mean_squared_error(y, p)
    return {"MAE": mean_absolute_error(y, p), "MSE": mse, "RMSE": float(np.sqrt(mse)),
            "R2": r2_score(y, p)}


def classification_scores(y, p, average: str) -> dict:
    return {"Accuracy": accuracy_score(y, p),
            "Precision": precision_score(y, p, average=average, zero_division=0),
            "Recall": recall_score(y, p, average=average, zero_division=0),
            "F1": f1_score(y, p, average=average, zero_division=0)}


def run_cv(models: dict[str, Callable], X: pd.DataFrame, y: pd.Series,
           split: Iterable[tuple[np.ndarray, np.ndarray]], task: str,
           average: str = "binary") -> pd.DataFrame:
    """Fit every model on every fold; one row per (model, fold) with n_train and n_test,
    which the corrected resampled t-test needs."""
    split = list(split)
    rows = []
    for name, make in models.items():
        for k, (a, b) in enumerate(split):
            t0 = time.time()
            m = make()
            m.fit(X.iloc[a], y.iloc[a])
            p = m.predict(X.iloc[b])
            s = (regression_scores(y.iloc[b], p) if task == "regression"
                 else classification_scores(y.iloc[b], p, average))
            rows.append({"model": name, "fold": k + 1, "n_train": len(a), "n_test": len(b),
                         **s, "time_s": time.time() - t0})
    return pd.DataFrame(rows)


def summarize(fold_df: pd.DataFrame, metrics: list[str], sort_by: str) -> pd.DataFrame:
    """Mean and population SD over folds (np.std, ddof=0, as in the course tables);
    time is the total over folds."""
    g = fold_df.groupby("model", sort=False)
    parts = {}
    for m in metrics:
        parts[f"{m}_mean"] = g[m].mean()
        parts[f"{m}_sd"] = g[m].std(ddof=0)
    parts["time_s"] = g["time_s"].sum()
    out = pd.DataFrame(parts).reset_index()
    return out.sort_values(f"{sort_by}_mean", ascending=False).reset_index(drop=True)
