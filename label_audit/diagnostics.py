"""Three cheap checks to run on a grouped or semi-synthetic benchmark before modelling.

1. ``label_mixed_groups``  - is the label constant inside each group (run, recording,
   experiment)? If every group is pure, the label is a property of the group, and any
   model that can recognise the group scores perfectly on a row-level split.
2. ``eta_squared``         - share of the target's variance explained by a design factor
   (scenario, fault type). It equals the R2 of an oracle that knows the factor and
   predicts the factor mean; it is an upper bound on R2 whenever the within-factor
   residual carries no signal the features can see.
3. ``oracle_f1_sweep``     - best F1 reachable by an oracle that knows the design factor
   and must give every row of a level the same binary prediction. The sweep over levels
   sorted by positive rate is exact (see the docstring), so the result is the F1
   ceiling under the same condition as above.

All three functions take plain arrays (or pandas Series) and return frozen dataclasses
with a ``to_dict`` method, so results can be written to JSON and read back by the
script that produces the paper's numbers.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Hashable, Iterable, Optional

import numpy as np
import pandas as pd

__all__ = [
    "GroupPurity",
    "EtaSquared",
    "OracleSweep",
    "label_mixed_groups",
    "eta_squared",
    "oracle_f1_sweep",
    "oracle_f1_out_of_group",
]


# --------------------------------------------------------------------------- helpers


def _as_series(x: Iterable, name: str) -> pd.Series:
    s = x if isinstance(x, pd.Series) else pd.Series(np.asarray(x))
    s = s.reset_index(drop=True)
    if s.isna().any():
        raise ValueError(f"{name} contains missing values; drop or impute them first")
    return s.rename(name)


def _check_same_length(**series: pd.Series) -> None:
    lengths = {k: len(v) for k, v in series.items()}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"inputs must have the same length, got {lengths}")
    if next(iter(lengths.values())) == 0:
        raise ValueError("inputs are empty")


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, pd.DataFrame):
        return [{k: _jsonable(v) for k, v in r.items()} for r in obj.to_dict("records")]
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


class _Result:
    def to_dict(self, include_tables: bool = True) -> dict:
        out = {}
        for k, v in asdict(self).items():
            if isinstance(v, pd.DataFrame) and not include_tables:
                continue
            out[k] = _jsonable(v)
        return out


# ------------------------------------------------------------- 1. label-mixed groups


@dataclass(frozen=True)
class GroupPurity(_Result):
    n_groups: int
    n_pure: int
    n_mixed: int
    row_share_in_mixed: float
    group_majority_accuracy: float
    groups_per_label: dict
    labels_with_single_group: tuple
    table: pd.DataFrame = field(repr=False)


def label_mixed_groups(labels: Iterable, groups: Iterable) -> GroupPurity:
    """Count groups whose rows carry more than one label value.

    Parameters
    ----------
    labels : array-like
        Row label (binary or multi-class).
    groups : array-like
        Group id of each row (run, recording, experiment file).

    Returns
    -------
    GroupPurity
        ``n_pure`` / ``n_mixed`` groups; ``row_share_in_mixed`` = share of rows that sit
        in mixed groups; ``group_majority_accuracy`` = accuracy of predicting each
        group's majority label (the accuracy ceiling of an oracle that only knows the
        group); ``groups_per_label`` = number of groups whose majority label is each
        label value. A label value backed by a single group cannot be evaluated with
        grouped cross-validation at all, so those values are listed in
        ``labels_with_single_group``.
    """
    y = _as_series(labels, "label")
    g = _as_series(groups, "group")
    _check_same_length(label=y, group=g)

    frame = pd.DataFrame({"group": g, "label": y})
    counts = frame.groupby(["group", "label"], sort=True).size().rename("n").reset_index()
    per_group = counts.groupby("group", sort=True).agg(
        n_rows=("n", "sum"), n_labels=("label", "nunique"), majority_n=("n", "max")
    )
    # majority label: largest count, ties broken by the sorted label order
    idx = counts.sort_values(["group", "n", "label"], ascending=[True, False, True]) \
        .drop_duplicates("group").set_index("group")["label"]
    per_group["majority_label"] = idx
    per_group["majority_share"] = per_group["majority_n"] / per_group["n_rows"]
    per_group["mixed"] = per_group["n_labels"] > 1
    per_group = per_group.reset_index()

    n_rows = int(per_group["n_rows"].sum())
    gpl = per_group.groupby("majority_label").size().sort_index()
    groups_per_label = {k: int(v) for k, v in gpl.items()}
    return GroupPurity(
        n_groups=int(len(per_group)),
        n_pure=int((~per_group["mixed"]).sum()),
        n_mixed=int(per_group["mixed"].sum()),
        row_share_in_mixed=float(per_group.loc[per_group["mixed"], "n_rows"].sum() / n_rows),
        group_majority_accuracy=float(per_group["majority_n"].sum() / n_rows),
        groups_per_label=groups_per_label,
        labels_with_single_group=tuple(k for k, v in groups_per_label.items() if v == 1),
        table=per_group[["group", "n_rows", "n_labels", "majority_label",
                         "majority_share", "mixed"]],
    )


# -------------------------------------------------------------------- 2. eta squared


@dataclass(frozen=True)
class EtaSquared(_Result):
    eta_squared: float
    ss_between: float
    ss_within: float
    ss_total: float
    pooled_within_sd: float
    n_levels: int
    n_rows: int
    table: pd.DataFrame = field(repr=False)


def eta_squared(target: Iterable, factor: Iterable) -> EtaSquared:
    """One-way variance decomposition of a continuous target by a design factor.

    ``eta^2 = SS_between / SS_total`` with
    ``SS_between = sum_s n_s (mean_s - mean)^2`` and ``SS_total = sum_i (y_i - mean)^2``.

    This is exactly the in-sample R2 of the predictor ``y_hat_i = mean_{s(i)}``, i.e. of
    an oracle that knows the factor level. It is a ceiling on R2 only if the residual
    ``y_i - mean_{s(i)}`` is unpredictable from the features; test that separately
    (for example, R2 of a model fitted to the residual under grouped CV).

    ``pooled_within_sd = sqrt(SS_within / (n - k))``.
    """
    y = _as_series(target, "target").astype(float)
    f = _as_series(factor, "factor")
    _check_same_length(target=y, factor=f)
    n = len(y)
    grand = float(y.mean())
    stats = pd.DataFrame({"y": y, "level": f}).groupby("level", sort=True)["y"].agg(
        n="size", mean="mean", sd="std"
    )
    ss_total = float(((y - grand) ** 2).sum())
    if ss_total == 0:
        raise ValueError("target is constant; eta squared is undefined")
    ss_between = float((stats["n"] * (stats["mean"] - grand) ** 2).sum())
    level_mean = f.map(stats["mean"])
    ss_within = float(((y - level_mean) ** 2).sum())
    k = int(len(stats))
    dof = n - k
    pooled = float(np.sqrt(ss_within / dof)) if dof > 0 else float("nan")
    return EtaSquared(
        eta_squared=ss_between / ss_total,
        ss_between=ss_between,
        ss_within=ss_within,
        ss_total=ss_total,
        pooled_within_sd=pooled,
        n_levels=k,
        n_rows=n,
        table=stats.reset_index(),
    )


# ---------------------------------------------------------------- 3. oracle F1 sweep


@dataclass(frozen=True)
class OracleSweep(_Result):
    best_f1: float
    best_k: int
    best_precision: float
    best_recall: float
    flagged_levels: tuple
    n_levels: int
    n_positive: int
    n_rows: int
    curve: pd.DataFrame = field(repr=False)


def _level_counts(y: pd.Series, f: pd.Series) -> pd.DataFrame:
    t = pd.DataFrame({"pos": y.astype(int), "level": f}).groupby("level", sort=True)["pos"] \
        .agg(n="size", pos="sum").reset_index()
    t["positive_rate"] = t["pos"] / t["n"]
    # highest rate first; ties broken by the level's sort order so results are stable
    return t.sort_values(["positive_rate", "level"], ascending=[False, True],
                         kind="mergesort").reset_index(drop=True)


def _binary(y_true: Iterable, positive: Hashable) -> pd.Series:
    y = _as_series(y_true, "label")
    return (y == positive).astype(int)


def oracle_f1_sweep(y_true: Iterable, factor: Iterable, positive: Hashable = 1) -> OracleSweep:
    """Best F1 of an oracle that knows each row's factor level and flags whole levels.

    The oracle predicts "positive" for every row of a chosen set S of levels and
    "negative" elsewhere. With P positives, ``F1(S) = 2 TP(S) / (n(S) + P)``. Maximising
    this ratio over S is solved exactly by taking the k levels with the highest
    positive rate, for some k (Dinkelbach's argument: at the optimum value lambda, the
    best S maximises ``sum_{s in S} (pos_s - lambda * n_s)``, i.e. contains every level
    with ``pos_s / n_s > lambda``). The function returns the whole curve over k.

    The value is in-sample: with many small levels it is optimistic, so compare it with
    ``oracle_f1_out_of_group`` when the factor has many levels.
    """
    y = _binary(y_true, positive)
    f = _as_series(factor, "factor")
    _check_same_length(label=y, factor=f)
    P = int(y.sum())
    if P == 0:
        raise ValueError("no positive rows; F1 is undefined")
    t = _level_counts(y, f)
    tp = t["pos"].cumsum()
    flagged = t["n"].cumsum()
    fp = flagged - tp
    fn = P - tp
    precision = tp / flagged
    recall = tp / P
    f1 = 2 * tp / (flagged + P)
    curve = pd.DataFrame({
        "k": np.arange(1, len(t) + 1),
        "level_added": t["level"],
        "level_rows": t["n"],
        "level_positive_rate": t["positive_rate"],
        "tp": tp, "fp": fp, "fn": fn,
        "precision": precision, "recall": recall, "f1": f1,
    })
    best = int(curve["f1"].values.argmax())  # first maximum = smallest k
    return OracleSweep(
        best_f1=float(curve.at[best, "f1"]),
        best_k=int(curve.at[best, "k"]),
        best_precision=float(curve.at[best, "precision"]),
        best_recall=float(curve.at[best, "recall"]),
        flagged_levels=tuple(curve["level_added"].iloc[: best + 1].tolist()),
        n_levels=int(len(t)),
        n_positive=P,
        n_rows=int(len(y)),
        curve=curve,
    )


def oracle_f1_out_of_group(
    y_true: Iterable,
    factor: Iterable,
    groups: Iterable,
    n_splits: int = 5,
    positive: Hashable = 1,
    random_state: Optional[int] = 0,
) -> dict:
    """Out-of-group version of ``oracle_f1_sweep``.

    The flagged set is chosen on the training groups of each fold and applied to the
    held-out groups; predictions are pooled over folds and scored once. A factor level
    unseen in training is predicted negative. Use it to check that the in-sample
    ceiling is not inflated by many small levels.
    """
    from sklearn.model_selection import GroupKFold

    y = _binary(y_true, positive)
    f = _as_series(factor, "factor")
    g = _as_series(groups, "group")
    _check_same_length(label=y, factor=f, group=g)
    # GroupKFold(shuffle=...) needs scikit-learn >= 1.6
    kf = GroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    pred = np.zeros(len(y), dtype=int)
    for tr, te in kf.split(np.zeros(len(y)), y, g):
        sweep = oracle_f1_sweep(y.iloc[tr], f.iloc[tr], positive=1)
        pred[te] = f.iloc[te].isin(sweep.flagged_levels).astype(int).values
    tp = int(((pred == 1) & (y.values == 1)).sum())
    n_flag = int(pred.sum())
    P = int(y.sum())
    return {
        "f1": 2 * tp / (n_flag + P),
        "precision": tp / n_flag if n_flag else float("nan"),
        "recall": tp / P,
        "n_splits": n_splits,
    }
