import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from label_audit import Finding, event_free_test, findings_table


def make(n_groups=20, rows=40, offset=0.0, seed=0):
    """Half the groups in each class; event rows of class 1 carry a large shift, the
    event-free rows of class 1 carry ``offset``."""
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(n_groups), rows)
    y = (g % 2).astype(int)
    event = np.tile(np.arange(rows) >= rows // 2, n_groups) & (y == 1)
    X = rng.normal(size=(len(g), 3))
    X[event] += 3.0
    X[(y == 1) & ~event] += offset
    return X, y, g, ~event


def logit():
    return LogisticRegression(max_iter=200)


def test_no_cue_on_exchangeable_event_free_rows():
    X, y, g, free = make()
    r = event_free_test(X, y, g, free, n_permutations=49, model=logit)
    assert not r.design_cue
    assert r.p_value > 0.05
    assert abs(r.null_mean - 0.5) < 0.05
    assert r.n_rows == free.sum() and r.groups_per_class == {0: 10, 1: 10}


def test_cue_when_event_free_rows_differ_by_class():
    X, y, g, free = make(offset=0.8)
    r = event_free_test(X, y, g, free, n_permutations=49, model=logit)
    assert r.design_cue
    assert r.auc > 0.8
    assert r.p_value == pytest.approx(1 / 50)


def test_event_rows_alone_do_not_trigger_a_cue():
    # the shift on event rows is what a detector should find; it must not leak into the test
    X, y, g, free = make(offset=0.0, seed=3)
    r_all = event_free_test(X, y, g, np.ones_like(free), n_permutations=39, model=logit)
    r_free = event_free_test(X, y, g, free, n_permutations=39, model=logit)
    assert r_all.design_cue and not r_free.design_cue


def test_folds_stay_balanced_under_permuted_labels():
    from label_audit.event_free import _balanced_folds

    rng = np.random.default_rng(0)
    for _ in range(20):
        lab = pd.Series(rng.permutation(np.r_[np.zeros(10), np.ones(10)]).astype(int), index=np.arange(20))
        fold = pd.Series(_balanced_folds(lab, 5, rng))
        per_fold = pd.crosstab(fold, lab.loc[fold.index])
        assert (per_fold.to_numpy() == 2).all()


def test_p_value_is_valid_on_null_data():
    # observed and null share one procedure, so on exchangeable rows the p-value is not
    # small; the null need not centre on 0.5 (with few groups the fixed pool of rows makes
    # out-of-group AUC lean below chance), which is why the p-value is the reference
    ps = [event_free_test(*make(seed=s), n_permutations=19, model=logit, random_state=s).p_value for s in range(6)]
    assert sum(p < 0.05 for p in ps) <= 1


def test_default_model_runs():
    X, y, g, free = make(offset=0.8, rows=20)
    r = event_free_test(X, y, g, free, n_permutations=9)
    assert r.auc > 0.7


@pytest.mark.parametrize("bad", ["mixed", "one_class", "few_groups", "not_binary"])
def test_rejects_invalid_input(bad):
    X, y, g, free = make()
    if bad == "mixed":
        y = y.copy()
        y[0] = 1 - y[0]
    if bad == "one_class":
        free = free & (y == 0)
    if bad == "few_groups":
        free = free & (g < 6)
    if bad == "not_binary":
        y = y * 2
    with pytest.raises(ValueError):
        event_free_test(X, y, g, free, n_permutations=5, model=logit)


def test_finding_record():
    f = Finding(benchmark="toy", finding="label set per run", flagged_by="label_mixed_groups",
                auditor_choice="relabel per row", confirmed_by="LightGBM F1 0.5", outcome="design artifact",
                evidence={"f1": 0.5})
    t = findings_table([f])
    assert list(t.columns[:6]) == ["benchmark", "finding", "flagged_by", "auditor_choice", "confirmed_by", "outcome"]
    with pytest.raises(ValueError):
        Finding(benchmark="toy", finding="x", flagged_by="x", auditor_choice="x", confirmed_by="x", outcome="maybe")
