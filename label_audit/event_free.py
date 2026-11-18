"""Event-free-row test and a record of how each audit finding was reached.

``event_free_test`` asks whether the label can be predicted on rows where, by the
benchmark's own generator or protocol, no event acts. On such rows a label that is set
per run (or per recording) has nothing physical to read: a classifier that still beats
chance there is reading how the runs of each class were produced, which is a design cue.

The test trains a classifier on the event-free rows only, out of group (every row of a
run lies in one fold), and scores the pooled out-of-fold predictions by ROC AUC. The
null swaps whole runs between the classes and refits; the folds are rebuilt for every
draw so that each fold keeps the same number of runs per class under the null as under
the observed labels (folds that follow the observed labels would give the permuted
labels unbalanced folds and bias the null below chance). Even with balanced folds the
null can sit somewhat below 0.5 when there are few groups, because the rows are a fixed
pool and holding out a group shifts the training class means away from it; observed
and null share the procedure, so the permutation p-value, not 0.5, is the reference.

The event-free rows of the two classes should be taken at the same positions in their
runs (the same elapsed times, the same phase of a cycle): a quantity that drifts along a
run, such as a battery voltage or an integrated position, makes rows at different
positions differ for reasons that have nothing to do with how the classes were produced.

``Finding`` records, for one result of an audit, which step flagged it, what the
auditor chose to do about it, and which model or rule confirmed it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional

import numpy as np
import pandas as pd

from .diagnostics import _Result, _as_series, _check_same_length

__all__ = ["EventFreeTest", "event_free_test", "Finding", "findings_table"]


OUTCOMES = ("design artifact", "documented", "worked example", "observation", "partial",
            "none confirmed", "no artifact found")


@dataclass(frozen=True)
class EventFreeTest(_Result):
    auc: float
    null_mean: float
    null_q95: float
    p_value: float
    n_permutations: int
    n_rows: int
    n_groups: int
    groups_per_class: dict
    design_cue: bool
    alpha: float
    null: tuple = field(repr=False)


def _balanced_folds(group_label: pd.Series, n_splits: int, rng: np.random.Generator) -> dict:
    """Deal the groups of each class to the folds in turn after a shuffle."""
    fold_of = {}
    for _, members in group_label.groupby(group_label, sort=True):
        order = rng.permutation(members.index.to_numpy())
        fold_of.update({g: i % n_splits for i, g in enumerate(order)})
    return fold_of


def _default_model():
    from sklearn.ensemble import HistGradientBoostingClassifier

    return HistGradientBoostingClassifier(max_iter=100, random_state=0)


def _oof_auc(X: np.ndarray, y: np.ndarray, groups: pd.Series, group_label: pd.Series, n_splits: int,
             make_model: Callable[[], Any], rng: np.random.Generator) -> float:
    from sklearn.metrics import roc_auc_score

    fold_of = _balanced_folds(group_label, n_splits, rng)
    f = groups.map(fold_of).to_numpy()
    score = np.empty(len(y))
    for k in range(n_splits):
        tr, te = f != k, f == k
        if not te.any():
            continue
        m = make_model().fit(X[tr], y[tr])
        score[te] = m.predict_proba(X[te])[:, 1]
    return float(roc_auc_score(y, score))


def event_free_test(
    X: Any,
    label: Iterable,
    groups: Iterable,
    event_free: Iterable,
    n_permutations: int = 200,
    n_splits: int = 5,
    model: Optional[Callable[[], Any]] = None,
    alpha: float = 0.05,
    random_state: int = 0,
) -> EventFreeTest:
    """Predict a binary group-level label on the rows where no event acts.

    Parameters
    ----------
    X : array-like of shape (n_rows, n_features), the features a model would see.
    label : binary label per row, constant within each group on the event-free rows.
    groups : run or recording of each row; folds and the null both move whole groups.
    event_free : boolean per row, True where the generator or protocol says no event
        acts (for example the rows of a fault run outside its fault window).
    model : a callable returning an unfitted classifier with ``fit`` and
        ``predict_proba``; a 100-iteration histogram gradient boosting by default.

    A ``design_cue`` is reported when the permutation p-value is below ``alpha``. The
    smallest p-value the test can return is 1 / (n_permutations + 1).
    """
    y_all = _as_series(label, "label")
    g_all = _as_series(groups, "group")
    keep = _as_series(event_free, "event_free").astype(bool)
    X_all = np.asarray(X, dtype=float)
    if X_all.ndim != 2:
        raise ValueError("X must be two-dimensional")
    _check_same_length(label=y_all, group=g_all, event_free=keep, X=pd.Series(np.arange(len(X_all))))
    if not keep.any():
        raise ValueError("no event-free rows")
    if not set(np.unique(y_all[keep])) <= {0, 1}:
        raise ValueError("label must be binary (0/1)")
    X_ = X_all[keep.to_numpy()]
    y = y_all[keep].reset_index(drop=True).astype(int)
    g = g_all[keep].reset_index(drop=True)
    per_group = y.groupby(g).agg(["min", "max"])
    if (per_group["min"] != per_group["max"]).any():
        raise ValueError("the label varies within a group on the event-free rows")
    group_label = per_group["min"]
    counts = group_label.value_counts().to_dict()
    if len(counts) < 2 or min(counts.values()) < n_splits:
        raise ValueError(f"need at least n_splits={n_splits} groups per class, got {counts}")

    make_model = model or _default_model
    rng = np.random.default_rng(random_state)
    observed = _oof_auc(X_, y.to_numpy(), g, group_label, n_splits, make_model, rng)
    obs = group_label.to_numpy()
    null = np.empty(n_permutations)
    for i in range(n_permutations):
        while True:
            p = rng.permutation(obs)
            # a draw that reproduces the observed split, or its complement, is the observed configuration
            if not ((p == obs).all() or (p == 1 - obs).all()):
                break
        perm = pd.Series(p, index=group_label.index)
        null[i] = _oof_auc(X_, g.map(perm).to_numpy(), g, perm, n_splits, make_model, rng)
    p_value = float((1 + np.sum(null >= observed)) / (1 + n_permutations))
    return EventFreeTest(
        auc=observed, null_mean=float(null.mean()), null_q95=float(np.quantile(null, 0.95)), p_value=p_value,
        n_permutations=int(n_permutations), n_rows=int(len(y)), n_groups=int(len(group_label)),
        groups_per_class={int(k): int(v) for k, v in sorted(counts.items())}, design_cue=bool(p_value < alpha),
        alpha=float(alpha), null=tuple(float(v) for v in null),
    )


@dataclass(frozen=True)
class Finding(_Result):
    """One audit result and how it was reached.

    benchmark : dataset audited.
    finding : the result in one sentence.
    flagged_by : the audit step that raised it (for example ``label_mixed_groups``).
    auditor_choice : what the auditor decided to do with it (relabel, report a ceiling,
        compare with a rule, leave as is), in one sentence.
    confirmed_by : the model or rule that confirmed it, with its score.
    outcome : ``design artifact`` (confirmed, with a stated consequence for the scores: a
        label that covers rows on which no event acts caps what a model of the event can
        score, or a rule that reads only a confirmed cue reaches the reported scores),
        ``documented`` (the documentation, not a test, supplies the fact), ``worked example``
        (a target built by the auditor), ``observation`` (not tested), ``partial`` (a cue
        that is found but not shown to account for the reported scores), ``none confirmed``
        (no candidate passed a test) or ``no artifact found``.
    """

    benchmark: str
    finding: str
    flagged_by: str
    auditor_choice: str
    confirmed_by: str
    outcome: str
    evidence: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.outcome not in OUTCOMES:
            raise ValueError(f"unknown outcome {self.outcome!r}")


def findings_table(findings: Iterable[Finding]) -> pd.DataFrame:
    rows = [f.to_dict() for f in findings]
    if not rows:
        raise ValueError("no findings")
    return pd.DataFrame(rows)
