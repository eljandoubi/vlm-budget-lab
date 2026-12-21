from pathlib import Path

import numpy as np
import pytest

from vlm_budget import cli
from vlm_budget import cost as cs
from vlm_budget.cost import Config
from vlm_budget.tables import read_csv

RESULTS = Path(__file__).resolve().parents[1] / "results"
TERMS = ("weight_bytes", "activation_bytes", "flops")


def grid_file() -> dict[tuple[int, int, int], dict]:
    rows = read_csv(RESULTS / "cost_grid.csv")
    return {(int(r["k"]), int(r["d"]), int(r["bits"])): r for r in rows}


def test_cost_terms_are_whole_numbers():
    for cfg in cs.grid_configs():
        c = cs.cost(cfg)
        assert all(t == round(t) for t in (c.weight_bytes, c.activation_bytes, c.flops))


def test_file_holds_the_hand_counted_worked_rows():
    # (8, 32, 4): 19520 matrix weights at 4 bits, 530 rows with a scale and a bias,
    # 3008 embedding and norm values, 4 bytes for the saliency weight
    # (64, 128, 32): 270592 matrix weights, 1938 biases, 12032 embedding and norms
    rows = grid_file()
    small = [int(rows[(8, 32, 4)][t]) for t in TERMS]
    assert small == [19520 // 2 + 2 * 4 * 530 + 4 * 3008 + 4, 4 * 12130, 696448]
    large = [int(rows[(64, 128, 32)][t]) for t in TERMS]
    assert large == [4 * (270592 + 1938 + 12032), 4 * 219794, 2 * 20588800]


@pytest.mark.parametrize(
    "cfg", [Config(8, 32, 4), Config(16, 64, 8), Config(64, 128, 32)]
)
def test_file_rows_match_cost_py(cfg):
    row = grid_file()[(cfg.k, cfg.d, cfg.bits)]
    c = cs.cost(cfg)
    expected = [c.weight_bytes, c.activation_bytes, c.flops]
    assert [float(row[t]) for t in TERMS] == expected
    assert float(row["scalar_cost"]) == pytest.approx(cs.grid_costs()[cfg], rel=1e-5)


def test_file_is_what_the_grid_command_writes(tmp_path, capsys):
    fresh = tmp_path / "cost_grid.csv"
    assert cli.main(["grid", "--write", str(fresh)]) == 0
    assert fresh.read_text() == (RESULTS / "cost_grid.csv").read_text()
    assert capsys.readouterr().out.strip().endswith(f"cost terms in {fresh}")


def test_e2_budgets_are_quantiles_of_the_cost_file():
    costs = [float(r["scalar_cost"]) for r in read_csv(RESULTS / "cost_grid.csv")]
    budgets = {
        float(r["budget_q"]): float(r["budget"])
        for r in read_csv(RESULTS / "e2_allocation.csv")
        if r["definition"] == "balanced"
    }
    expected = np.quantile(costs, [0.25, 0.5, 0.75])
    assert [budgets[q] for q in (0.25, 0.5, 0.75)] == pytest.approx(expected, rel=1e-4)


def test_e4_cost_columns_come_from_the_cost_file():
    grid = grid_file()
    for r in read_csv(RESULTS / "e4_latency.csv"):
        row = grid[(int(r["k"]), int(r["d"]), 32)]
        for term in (*TERMS, "scalar_cost"):
            assert float(r[term]) == pytest.approx(float(row[term]), rel=1e-5)
