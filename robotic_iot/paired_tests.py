"""Corrected resampled t-test (Nadeau and Bengio 2003) for scores from cross-validation.

Folds share most of their training data, so fold scores are positively correlated and a
plain paired t-test understates the variance. For J resamples with n_train and n_test
rows, the variance of the mean difference is inflated from s^2 / J to
(1 / J + n_test / n_train) s^2, and t has J - 1 degrees of freedom. With r repeats of
k-fold CV, J = r k and n_test / n_train is about 1 / (k - 1) (Bouckaert and Frank 2004).
With five folds and no repeats, a Wilcoxon signed-rank test cannot reach p < 0.0625;
this test can, but it has only 4 degrees of freedom.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def corrected_t(diff, n_train, n_test) -> dict:
    """Two-sided test of mean(diff) = 0, diff being one score difference per resample."""
    d = np.asarray(diff, dtype=float)
    j = len(d)
    ratio = float(np.mean(np.asarray(n_test) / np.asarray(n_train)))
    var = d.var(ddof=1)
    mean = d.mean()
    if var == 0:
        t = 0.0 if mean == 0 else np.copysign(np.inf, mean)
        p = 1.0 if mean == 0 else 0.0
    else:
        se = np.sqrt((1 / j + ratio) * var)
        t = mean / se
        p = 2 * stats.t.sf(abs(t), df=j - 1)
    se_c = np.sqrt((1 / j + ratio) * var) if var > 0 else 0.0
    half = stats.t.ppf(0.975, df=j - 1) * se_c
    return {"mean_diff": mean, "ci95_low": mean - half, "ci95_high": mean + half,
            "t": t, "df": j - 1, "p": p, "n_resamples": j}


def compare(folds: pd.DataFrame, a: str, b: str, metric: str, key: str = "model",
            on: tuple[str, ...] = ("repeat", "fold")) -> dict:
    """Paired comparison of a against b on the same resamples (a minus b)."""
    on = [c for c in on if c in folds.columns]
    x = folds[folds[key] == a].set_index(on)
    y = folds[folds[key] == b].set_index(on)
    idx = x.index.intersection(y.index)
    if len(idx) != len(x) or len(idx) != len(y):
        raise ValueError("the two sets of folds do not match")
    r = corrected_t(x.loc[idx, metric] - y.loc[idx, metric], x.loc[idx, "n_train"], x.loc[idx, "n_test"])
    return {"a": a, "b": b, "metric": metric, "mean_a": float(x.loc[idx, metric].mean()),
            "mean_b": float(y.loc[idx, metric].mean()), **r}


def against_constant(folds: pd.DataFrame, a: str, value: float, metric: str, key: str = "model") -> dict:
    """One-sample version: is the CV mean of a different from a fixed number (a published
    baseline or a ceiling)? Uses the same variance correction."""
    x = folds[folds[key] == a]
    r = corrected_t(x[metric] - value, x["n_train"], x["n_test"])
    return {"a": a, "b": f"constant {value}", "metric": metric, "mean_a": float(x[metric].mean()),
            "mean_b": value, **r}


def holm(p: pd.Series) -> pd.Series:
    """Holm step-down adjustment over a family of p-values."""
    p = p.astype(float)
    order = p.sort_values().index
    m = len(p)
    adj, running = pd.Series(index=p.index, dtype=float), 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * p[k]))
        adj[k] = running
    return adj
