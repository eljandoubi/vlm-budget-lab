import pytest

from vlm_budget import alloc
from vlm_budget.cost import Config


def toy_costs(ks, ds, bs, total):
    return {Config(k, d, b): (k + d + b) / total for k in ks for d in ds for b in bs}


def toy_two_level():
    costs = {
        Config(k, d, b): (k / 16 + d / 64 + b / 8) / 3
        for k in (8, 16)
        for d in (32, 64)
        for b in (4, 8)
    }
    score = {
        Config(8, 32, 4): 0.90,
        Config(8, 32, 8): 0.70,
        Config(8, 64, 4): 0.75,
        Config(8, 64, 8): 0.72,
        Config(16, 32, 4): 0.80,
        Config(16, 32, 8): 0.78,
        Config(16, 64, 4): 0.74,
        Config(16, 64, 8): 0.85,
    }
    return score, costs


def test_joint_search_finds_the_known_argmax_within_budget():
    score, costs = toy_two_level()
    assert alloc.joint_best(score, costs, 0.7) == Config(8, 32, 4)
    assert alloc.joint_best(score, costs, 1.0) == Config(8, 32, 4)
    assert alloc.joint_best(score, costs, 0.4) is None


def test_squeeze_follows_the_order_of_the_knobs():
    _, costs = toy_two_level()
    assert alloc.squeeze(("k", "d", "bits"), costs, 0.7) == Config(8, 32, 8)
    assert alloc.squeeze(("bits", "d", "k"), costs, 0.7) == Config(16, 32, 4)
    assert alloc.squeeze(("bits", "k", "d"), costs, 0.7) == Config(8, 64, 4)
    assert alloc.squeeze(("k", "d", "bits"), costs, 1.0) == Config(16, 64, 8)
    assert alloc.squeeze(("k", "d", "bits"), costs, 0.1) is None


def test_best_order_picks_the_highest_scoring_order_result():
    score, costs = toy_two_level()
    order, cfg = alloc.best_order(score, costs, 0.7)
    assert cfg == Config(16, 32, 4) and score[cfg] == 0.80
    assert order in alloc.ORDERS and len(alloc.ORDERS) == 6
    assert score[cfg] < score[alloc.joint_best(score, costs, 0.7)]


def test_greedy_walk_by_hand():
    score, costs = toy_two_level()
    assert alloc.greedy(score, costs, 0.7) == Config(16, 32, 4)
    assert alloc.greedy(score, costs, 1.0) == Config(16, 64, 8)


def test_uniform_takes_the_same_relative_level_everywhere():
    costs = toy_costs((1, 2, 3), (1, 2, 3), (1, 2, 3), 9)
    assert alloc.uniform(costs, 0.7) == Config(2, 2, 2)
    assert alloc.uniform(costs, 1.0) == Config(3, 3, 3)
    assert alloc.uniform(costs, 0.2) is None


def test_budget_levels_are_quantiles_of_the_grid():
    costs = {Config(i, 1, 1): float(i) for i in range(1, 6)}
    assert alloc.budget_levels(costs) == [2.0, 3.0, 4.0]


def test_pareto_front_keeps_only_improving_points():
    costs = {Config(1, 1, 1): 1.0, Config(2, 1, 1): 2.0, Config(3, 1, 1): 3.0}
    score = {Config(1, 1, 1): 0.5, Config(2, 1, 1): 0.4, Config(3, 1, 1): 0.9}
    assert alloc.pareto(score, costs) == [Config(1, 1, 1), Config(3, 1, 1)]


@pytest.mark.parametrize("order", alloc.ORDERS)
def test_every_order_fits_the_budget_it_was_given(order):
    _, costs = toy_two_level()
    cfg = alloc.squeeze(order, costs, 0.7)
    assert costs[cfg] <= 0.7
