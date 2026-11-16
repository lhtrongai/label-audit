"""The five regressors and five classifiers of the course version, all seeded with 42.

Forests run at n_estimators=50, max_depth=20 (the full configuration was too slow on the
course runtime); hyperparameters are otherwise library defaults and untuned. Logistic
regression and KNN sit behind a StandardScaler; tree ensembles are left unscaled.
"""

from __future__ import annotations

from typing import Callable

from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

SEED = 42
N_JOBS = -1


def regressors() -> dict[str, Callable]:
    return {
        "LinearRegression": lambda: LinearRegression(),
        "Ridge": lambda: Ridge(alpha=1.0, random_state=SEED),
        "RandomForest": lambda: RandomForestRegressor(
            n_estimators=50, max_depth=20, random_state=SEED, n_jobs=N_JOBS),
        "XGBoost": lambda: XGBRegressor(
            n_estimators=100, random_state=SEED, tree_method="hist", verbosity=0, n_jobs=N_JOBS),
        "LightGBM": lambda: LGBMRegressor(
            n_estimators=100, random_state=SEED, verbose=-1, n_jobs=N_JOBS),
    }


def classifiers() -> dict[str, Callable]:
    return {
        "LogisticRegression": lambda: make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, random_state=SEED)),
        "RandomForest": lambda: RandomForestClassifier(
            n_estimators=50, max_depth=20, random_state=SEED, n_jobs=N_JOBS),
        "XGBoost": lambda: XGBClassifier(
            n_estimators=100, random_state=SEED, tree_method="hist", verbosity=0, n_jobs=N_JOBS),
        "LightGBM": lambda: LGBMClassifier(
            n_estimators=100, random_state=SEED, verbose=-1, n_jobs=N_JOBS),
        "KNN": lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5, n_jobs=N_JOBS)),
    }


def knn_unscaled() -> Callable:
    """The earlier-iteration KNN without a scaler, kept as a controlled contrast."""
    return lambda: KNeighborsClassifier(n_neighbors=5, n_jobs=N_JOBS)
