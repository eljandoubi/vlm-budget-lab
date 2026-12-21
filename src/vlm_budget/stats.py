"""Mean with spread over seeds, and a paired bootstrap on test examples."""

from __future__ import annotations

import numpy as np


def mean_std(values) -> tuple[float, float]:
    """Mean and sample standard deviation (0 for a single value)."""
    v = np.asarray(values, dtype=float)
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0


def paired_bootstrap(a, b, n_boot: int = 2000, seed: int = 0):
    """Mean of a - b over seeds with a 95% bootstrap interval over test examples."""
    # a and b hold one boolean correctness vector per seed, aligned by example
    rng = np.random.default_rng(seed)
    diffs = [x.astype(float) - y.astype(float) for x, y in zip(a, b, strict=True)]
    draws = np.zeros(n_boot)
    for d in diffs:
        draws += d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    draws /= len(diffs)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return float(np.mean([d.mean() for d in diffs])), float(lo), float(hi)
