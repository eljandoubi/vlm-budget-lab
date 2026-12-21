"""Choice of token budget, width and bits under a cost limit, from a table of scores."""

from __future__ import annotations

from itertools import permutations

import numpy as np

from .cost import Config

KNOBS = ("k", "d", "bits")
ORDERS = tuple(permutations(KNOBS))


def ladders_of(costs: dict[Config, float]) -> dict[str, tuple[int, ...]]:
    """Sorted values each knob takes in the grid."""
    return {k: tuple(sorted({getattr(c, k) for c in costs})) for k in KNOBS}


def _config(ladders: dict[str, tuple[int, ...]], level: dict[str, int]) -> Config:
    return Config(**{k: ladders[k][level[k]] for k in KNOBS})


def budget_levels(costs: dict[Config, float], quantiles=(0.25, 0.5, 0.75)):
    """Cost limits at quantiles of the grid's cost distribution."""
    return [float(q) for q in np.quantile(list(costs.values()), quantiles)]


def joint_best(score, costs, budget) -> Config | None:
    """Exhaustive search: highest score among the configurations within budget."""
    feasible = [c for c in costs if costs[c] <= budget]
    if not feasible:
        return None
    return max(feasible, key=lambda c: (score[c], -costs[c]))


def squeeze(order, costs, budget) -> Config | None:
    """Start from the largest configuration, then shrink knobs one after another."""
    ladders = ladders_of(costs)
    level = {k: len(ladders[k]) - 1 for k in KNOBS}
    for knob in order:
        while costs[_config(ladders, level)] > budget and level[knob] > 0:
            level[knob] -= 1
    cfg = _config(ladders, level)
    return cfg if costs[cfg] <= budget else None


def best_order(score, costs, budget):
    """The squeeze order whose result scores highest, with that configuration."""
    picks = [(o, squeeze(o, costs, budget)) for o in ORDERS]
    picks = [(o, c) for o, c in picks if c is not None]
    if not picks:
        return None, None
    return max(picks, key=lambda p: score[p[1]])


def uniform(costs, budget, steps: int = 21) -> Config | None:
    """Same relative position on every knob: the largest one that fits."""
    ladders = ladders_of(costs)
    best = None
    for u in np.linspace(0, 1, steps):
        level = {k: int(np.floor(u * (len(ladders[k]) - 1) + 0.5)) for k in KNOBS}
        cfg = _config(ladders, level)
        if costs[cfg] <= budget:
            best = cfg
    return best


def greedy(score, costs, budget) -> Config | None:
    """From the largest configuration, take the best-scoring single-knob step down."""
    ladders = ladders_of(costs)
    level = {k: len(ladders[k]) - 1 for k in KNOBS}
    while costs[_config(ladders, level)] > budget:
        here = costs[_config(ladders, level)]
        options = []
        for knob in KNOBS:
            if level[knob] > 0:
                trial = {**level, knob: level[knob] - 1}
                cfg = _config(ladders, trial)
                options.append((score[cfg], here - costs[cfg], knob))
        if not options:
            return None
        level[max(options)[2]] -= 1
    return _config(ladders, level)


def pareto(score, costs) -> list[Config]:
    """Configurations that no cheaper-or-equal configuration beats on score."""
    ranked = sorted(costs, key=lambda c: (costs[c], -score[c]))
    front, top = [], -np.inf
    for cfg in ranked:
        if score[cfg] > top:
            front.append(cfg)
            top = score[cfg]
    return front
