import numpy as np
import pytest

from vlm_budget.stats import mean_std, paired_bootstrap


def test_mean_std_by_hand():
    m, s = mean_std([1.0, 2.0, 3.0])
    assert m == 2.0 and s == pytest.approx(1.0)
    assert mean_std([0.5]) == (0.5, 0.0)


def test_bootstrap_of_identical_and_opposite_vectors():
    a = [np.ones(100, bool), np.ones(100, bool)]
    b = [np.zeros(100, bool), np.zeros(100, bool)]
    assert paired_bootstrap(a, b) == (1.0, 1.0, 1.0)
    assert paired_bootstrap(a, a) == (0.0, 0.0, 0.0)


def test_bootstrap_interval_covers_the_mean_and_is_reproducible():
    rng = np.random.default_rng(0)
    a = [rng.random(4000) < 0.8 for _ in range(3)]
    b = [rng.random(4000) < 0.7 for _ in range(3)]
    first = paired_bootstrap(a, b, n_boot=500, seed=1)
    second = paired_bootstrap(a, b, n_boot=500, seed=1)
    assert first == second
    mean, lo, hi = first
    assert lo < mean < hi
    assert 0.06 < mean < 0.14
    assert hi - lo < 0.04
