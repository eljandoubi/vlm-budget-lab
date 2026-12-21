import dataclasses

import pytest
import torch
from torch.utils.flop_counter import FlopCounterMode

from vlm_budget import cost as cs
from vlm_budget.cost import Config
from vlm_budget.model import BudgetNet, n_parameters

LADDERS = {"k": cs.KS, "d": cs.WIDTHS, "bits": cs.BITS}


def test_weight_bytes_equal_four_times_the_parameters_in_fp32():
    for k, d in [(8, 32), (64, 32), (16, 64), (64, 128)]:
        assert cs.weight_bytes(Config(k, d, 32)) == 4 * n_parameters(BudgetNet(d, k))
    saliency = BudgetNet(64, 16, selector="saliency")
    expected = 4 * n_parameters(saliency)
    assert cs.weight_bytes(Config(16, 64, 32), scored=False) == expected


def test_weight_bytes_by_hand():
    # 18496 matrix weights, 498 output rows, 3008 fp32 embedding and norm values
    assert cs.weight_bytes(Config(64, 32, 8)) == 18496 + 4 * 498 + 4 * 498 + 4 * 3008


def test_activation_bytes_by_hand():
    # (67 * 32) + (65 * 16 + 64) + 2 * (8 * 12 * 32 + 12 * 64 + 4 * 144) + 32 + 18
    assert cs.activation_bytes(Config(8, 32, 32)) == 4 * 12130


def test_flops_by_hand():
    macs = 64 * 48 * 32 + (65 * 32 * 16 + 64 * 16) + 2 * 107520 + 32 * 18
    assert cs.flops(Config(8, 32, 32)) == 2 * macs == 696448


def test_scorer_is_charged_only_when_tokens_are_dropped():
    full = Config(64, 32, 32)
    assert cs.cost(full) == cs.cost(full, scored=False)
    part = Config(32, 32, 32)
    assert cs.flops(part) > cs.flops(part, scored=False)
    jump = cs.weight_bytes(part) - cs.weight_bytes(full)
    assert jump == 2 * (16 * 32 * 4 + 16 * 4) + 4


@pytest.mark.parametrize("definition", list(cs.COST_DEFINITIONS))
def test_cost_never_decreases_with_a_knob(definition):
    c = cs.grid_costs(definition)
    # the scorer adds weights below 64 tokens, so weight bytes are not monotone in k
    knobs = ("d", "bits") if definition == "weights" else ("k", "d", "bits")
    for cfg in c:
        for knob in knobs:
            ladder = LADDERS[knob]
            i = ladder.index(getattr(cfg, knob))
            if i + 1 < len(ladder):
                bigger = dataclasses.replace(cfg, **{knob: ladder[i + 1]})
                assert c[bigger] >= c[cfg] - 1e-12


def test_balanced_cost_grows_strictly_with_each_knob():
    c = cs.grid_costs("balanced")
    for knob, ladder in LADDERS.items():
        for cfg in c:
            i = ladder.index(getattr(cfg, knob))
            if i + 1 < len(ladder):
                bigger = dataclasses.replace(cfg, **{knob: ladder[i + 1]})
                assert c[bigger] > c[cfg]


def test_reference_is_the_largest_configuration():
    ref = cs.reference_cost()
    assert cs.scalar_cost(ref, ref) == pytest.approx(1.0)
    costs = cs.grid_costs()
    assert max(costs.values()) == pytest.approx(1.0)
    assert len(costs) == 72


def test_flops_match_the_framework_count():
    for k, d in [(8, 32), (64, 32), (16, 128)]:
        model = BudgetNet(d, k).eval()
        patches, q = torch.rand(1, 64, 48), torch.tensor([[1, 9, 0]])
        with FlopCounterMode(display=False) as counter, torch.no_grad():
            model(patches, q)
        products = 2 * 64 * 16 if k < 64 else 0
        assert cs.flops(Config(k, d, 32)) == counter.get_total_flops() + products
