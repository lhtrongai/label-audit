"""Tests on synthetic data whose answers are known in closed form or by hand."""

import itertools

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from label_audit import (
    eta_squared,
    label_mixed_groups,
    oracle_f1_out_of_group,
    oracle_f1_sweep,
)


# ----------------------------------------------------------- 1. label-mixed groups


def test_mixed_groups_hand_example():
    # g1 pure 0 (2 rows), g2 pure 1 (3 rows), g3 mixed 3:1 (4 rows), g4 pure 1 (1 row)
    groups = ["g1"] * 2 + ["g2"] * 3 + ["g3"] * 4 + ["g4"]
    labels = [0, 0, 1, 1, 1, 1, 1, 1, 0, 1]
    r = label_mixed_groups(labels, groups)
    assert (r.n_groups, r.n_pure, r.n_mixed) == (4, 3, 1)
    assert r.row_share_in_mixed == pytest.approx(4 / 10)
    # majority counts 2 + 3 + 3 + 1 = 9 of 10 rows
    assert r.group_majority_accuracy == pytest.approx(0.9)
    assert r.groups_per_label == {0: 1, 1: 3}
    assert r.labels_with_single_group == (0,)


def test_per_run_label_is_always_pure():
    # label assigned once per run, as in a per-run anomaly flag
    rng = np.random.default_rng(1)
    run_label = rng.integers(0, 2, size=50)
    groups = np.repeat(np.arange(50), 30)
    labels = run_label[groups]
    r = label_mixed_groups(labels, groups)
    assert (r.n_pure, r.n_mixed) == (50, 0)
    assert r.group_majority_accuracy == 1.0
    assert r.row_share_in_mixed == 0.0


def test_row_level_label_gives_mixed_groups():
    rng = np.random.default_rng(2)
    groups = np.repeat(np.arange(20), 200)
    labels = rng.integers(0, 2, size=groups.size)
    r = label_mixed_groups(labels, groups)
    assert r.n_mixed == 20 and r.n_pure == 0
    assert 0.5 < r.group_majority_accuracy < 0.6


def test_multiclass_label_and_string_ids():
    groups = ["a", "a", "b", "b", "c"]
    labels = ["x", "x", "y", "z", "z"]
    r = label_mixed_groups(labels, groups)
    assert (r.n_pure, r.n_mixed) == (2, 1)
    # group b is a 1:1 tie; ties go to the first label in sort order ("y")
    assert r.table.set_index("group").at["b", "majority_label"] == "y"


# -------------------------------------------------------------------- 2. eta squared


def test_eta_squared_hand_example():
    # levels A: 1, 3 (mean 2); B: 5, 7 (mean 6); grand mean 4
    # SS_between = 2*4 + 2*4 = 16 ; SS_total = 9 + 1 + 1 + 9 = 20
    r = eta_squared([1, 3, 5, 7], ["A", "A", "B", "B"])
    assert r.ss_between == pytest.approx(16)
    assert r.ss_total == pytest.approx(20)
    assert r.ss_within == pytest.approx(4)
    assert r.eta_squared == pytest.approx(0.8)
    assert r.pooled_within_sd == pytest.approx(np.sqrt(4 / 2))


def test_eta_squared_bounds():
    assert eta_squared([1, 1, 5, 5], ["A", "A", "B", "B"]).eta_squared == pytest.approx(1.0)
    assert eta_squared([1, 5, 1, 5], ["A", "A", "B", "B"]).eta_squared == pytest.approx(0.0)
    with pytest.raises(ValueError):
        eta_squared([2, 2, 2], ["A", "B", "C"])


def test_eta_squared_matches_generator():
    # target ~ N(mu_level, sigma^2), equal level sizes:
    # population eta^2 = var(mu) / (var(mu) + sigma^2)
    rng = np.random.default_rng(3)
    mus = np.array([0.0, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.9])
    sigma, n = 0.035, 20_000
    f = np.repeat(np.arange(mus.size), n)
    y = rng.normal(mus[f], sigma)
    expected = mus.var() / (mus.var() + sigma**2)
    r = eta_squared(y, f)
    assert r.eta_squared == pytest.approx(expected, abs=2e-4)
    assert r.pooled_within_sd == pytest.approx(sigma, rel=0.01)


def test_eta_squared_equals_r2_of_level_mean_predictor():
    rng = np.random.default_rng(4)
    f = rng.integers(0, 7, size=3000)
    y = rng.normal(f * 0.3, 1.0)
    level_mean = pd.Series(y).groupby(f).transform("mean").values
    r2 = 1 - ((y - level_mean) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    assert eta_squared(y, f).eta_squared == pytest.approx(r2)


# ---------------------------------------------------------------- 3. oracle F1 sweep


def test_oracle_hand_example():
    # A: 10/10 positive, B: 5/10, C: 0/10 ; P = 15
    # k=1: F1 = 2*10/(10+15) = 0.8 ; k=2: 2*15/(20+15) = 6/7 ; k=3: 2*15/(30+15) = 2/3
    f = ["A"] * 10 + ["B"] * 10 + ["C"] * 10
    y = [1] * 10 + [1] * 5 + [0] * 5 + [0] * 10
    r = oracle_f1_sweep(y, f)
    assert r.curve["f1"].tolist() == pytest.approx([0.8, 6 / 7, 2 / 3])
    assert r.best_k == 2 and r.flagged_levels == ("A", "B")
    assert r.best_f1 == pytest.approx(6 / 7)
    assert (r.best_precision, r.best_recall) == pytest.approx((0.75, 1.0))


def test_oracle_pure_levels_reach_one():
    f = np.repeat(["n", "x", "y"], 100)
    y = (f != "n").astype(int)
    assert oracle_f1_sweep(y, f).best_f1 == pytest.approx(1.0)


@pytest.mark.parametrize("seed", range(20))
def test_oracle_sweep_equals_brute_force(seed):
    # the sorted-by-rate sweep must find the best subset among all 2^L - 1
    rng = np.random.default_rng(seed)
    L = int(rng.integers(2, 9))
    sizes = rng.integers(1, 40, size=L)
    rates = rng.random(L)
    f = np.repeat(np.arange(L), sizes)
    y = (rng.random(f.size) < rates[f]).astype(int)
    if y.sum() == 0:
        y[0] = 1
    P = y.sum()
    best = 0.0
    for k in range(1, L + 1):
        for S in itertools.combinations(range(L), k):
            m = np.isin(f, S)
            best = max(best, 2 * y[m].sum() / (m.sum() + P))
    assert oracle_f1_sweep(y, f).best_f1 == pytest.approx(best)


def test_oracle_matches_gaussian_threshold_generator():
    # severity ~ N(mu_level, sigma^2), label = severity > 0.7, equal level sizes;
    # positive rate per level is 1 - Phi((0.7 - mu) / sigma), so the curve is known
    rng = np.random.default_rng(5)
    mus = np.array([0.9, 0.75, 0.7, 0.65, 0.6, 0.0])
    sigma, n, thr = 0.035, 50_000, 0.7
    f = np.repeat(np.arange(mus.size), n)
    y = (rng.normal(mus[f], sigma) > thr).astype(int)
    p = 1 - norm.cdf((thr - mus) / sigma)  # already sorted by rate
    P = n * p.sum()
    expected = max(2 * n * p[:k].sum() / (n * k + P) for k in range(1, mus.size + 1))
    r = oracle_f1_sweep(y, f)
    assert r.best_f1 == pytest.approx(expected, abs=2e-3)
    assert r.best_k == 3  # the level centred on the threshold is still worth flagging


def test_oracle_out_of_group_close_to_in_sample_for_few_large_levels():
    rng = np.random.default_rng(6)
    runs = np.repeat(np.arange(60), 200)
    level = runs % 6
    rate = np.array([0.95, 0.6, 0.5, 0.1, 0.05, 0.0])
    y = (rng.random(runs.size) < rate[level]).astype(int)
    ins = oracle_f1_sweep(y, level).best_f1
    oog = oracle_f1_out_of_group(y, level, runs)["f1"]
    assert oog == pytest.approx(ins, abs=0.01)


def test_oracle_out_of_group_deflates_when_levels_are_runs():
    # every run is its own level and labels are pure noise: in-sample oracle is
    # optimistic, out-of-group oracle never sees the held-out level and flags nothing
    rng = np.random.default_rng(7)
    runs = np.repeat(np.arange(100), 20)
    y = (rng.random(runs.size) < 0.3).astype(int)
    assert oracle_f1_sweep(y, runs).best_f1 > 0.46
    assert oracle_f1_out_of_group(y, runs, runs)["f1"] == 0.0


# --------------------------------------------------------------------- input checks


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        label_mixed_groups([0, 1], ["a"])
    with pytest.raises(ValueError):
        eta_squared([0.1, np.nan], ["a", "b"])
    with pytest.raises(ValueError):
        oracle_f1_sweep([0, 0, 0], ["a", "b", "c"])
    with pytest.raises(ValueError):
        label_mixed_groups([], [])


def test_to_dict_is_json_serialisable():
    import json

    r = oracle_f1_sweep([1, 0, 1, 0], ["a", "a", "b", "c"])
    json.dumps(r.to_dict())
    json.dumps(label_mixed_groups([1, 0], ["a", "a"]).to_dict())
    json.dumps(eta_squared([1.0, 2.0], ["a", "b"]).to_dict(include_tables=False))


# ----------------------------------------------------------------- row fingerprints


def test_fingerprint_finds_conflicting_duplicates():
    from label_audit import row_fingerprint

    x1 = np.array([0.5, 0.5, 1.0, 0.5, -0.0, 0.0], dtype=np.float32)
    x2 = np.array([2.0, 2.0, 2.0, 2.0, 3.0, 3.0], dtype=np.float32)
    h = row_fingerprint([x1, x2])
    assert h[0] == h[1] == h[3]       # identical rows
    assert h[0] != h[2]               # differ in one column
    assert h[4] == h[5]               # -0.0 and +0.0 treated as equal
    labels = [0, 1, 0, 2, 1, 1]
    r = label_mixed_groups(labels, h)
    # inputs: {0,1,3} with labels 0,1,2 (conflict); {2}; {4,5} labels 1,1
    assert (r.n_groups, r.n_mixed) == (3, 1)
    assert r.row_share_in_mixed == pytest.approx(3 / 6)
    # best any function of the input can do: 1 of 3, 1 of 1, 2 of 2 -> 4 / 6
    assert r.group_majority_accuracy == pytest.approx(4 / 6)


def test_fingerprint_column_order_matters_and_no_collisions_on_random_rows():
    from label_audit import row_fingerprint

    rng = np.random.default_rng(8)
    a, b = rng.random(50_000), rng.random(50_000)
    assert len(np.unique(row_fingerprint([a, b]))) == 50_000
    assert not np.array_equal(row_fingerprint([a, b]), row_fingerprint([b, a]))
