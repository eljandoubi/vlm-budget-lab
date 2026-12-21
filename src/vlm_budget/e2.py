"""E2: allocation at equal cost, joint search against one-at-a-time rules."""

from __future__ import annotations

import numpy as np

from . import alloc
from .cost import COST_DEFINITIONS, Config, grid_costs
from .plots import plot_frontier
from .results import Cell, accuracy_table, correct_vector
from .runner import common_parser, load_cells, settings
from .stats import mean_std, paired_bootstrap
from .tables import write_csv

QUANTILES = (0.25, 0.5, 0.75)
ORDER_METHODS = tuple(">".join(o) for o in alloc.ORDERS)
METHODS = ("joint", "best_order", "greedy", "uniform", *ORDER_METHODS)
COMPARISONS = (
    ("joint", "best_order"),
    ("joint", "greedy"),
    ("joint", "uniform"),
    ("joint", "k>d>bits"),
)


def pick(method: str, val: dict, costs: dict, budget: float) -> Config | None:
    """Configuration a method selects within budget; only validation scores are used."""
    if method == "joint":
        return alloc.joint_best(val, costs, budget)
    if method == "best_order":
        return alloc.best_order(val, costs, budget)[1]
    if method == "greedy":
        return alloc.greedy(val, costs, budget)
    if method == "uniform":
        return alloc.uniform(costs, budget)
    return alloc.squeeze(tuple(method.split(">")), costs, budget)


def allocation(
    regime: str,
    cells: dict[int, Cell],
    definition: str = "balanced",
    low_bit: str = "qat",
    quantiles=QUANTILES,
    n_boot: int = 2000,
    pick_on: str = "own",
):
    """Choices per seed, summary per method and paired gaps, for each cost budget."""
    seeds = sorted(cells)
    val = {s: accuracy_table(cells[s], "val", low_bit) for s in seeds}
    test = {s: accuracy_table(cells[s], "test", low_bit) for s in seeds}
    # "other": a seed's picks read the mean validation accuracy of the other seeds
    seen = {
        s: {c: float(np.mean([val[t][c] for t in seeds if t != s])) for c in val[s]}
        if pick_on == "other"
        else val[s]
        for s in seeds
    }
    costs = grid_costs(definition, configs=list(test[seeds[0]]))
    budgets = alloc.budget_levels(costs, quantiles)
    base = dict(regime=regime, definition=definition, low_bit=low_bit, pick=pick_on)
    choices, summary, gaps = [], [], []
    for q, budget in zip(quantiles, budgets, strict=True):
        chosen = {
            m: {s: pick(m, seen[s], costs, budget) for s in seeds} for m in METHODS
        }
        for m in METHODS:
            for s in seeds:
                c = chosen[m][s]
                choices.append(
                    dict(
                        base,
                        budget_q=q,
                        budget=budget,
                        seed=s,
                        method=m,
                        k=c.k,
                        d=c.d,
                        bits=c.bits,
                        cost=costs[c],
                        val_acc=seen[s][c],
                        test_acc=test[s][c],
                    )
                )
            accs = [test[s][chosen[m][s]] for s in seeds]
            mean, std = mean_std(accs)
            modal = max(
                {chosen[m][s] for s in seeds},
                key=lambda c, m=m: sum(chosen[m][s] == c for s in seeds),
            )
            summary.append(
                dict(
                    base,
                    budget_q=q,
                    budget=budget,
                    method=m,
                    n_seeds=len(seeds),
                    mean=mean,
                    std=std,
                    mean_cost=float(np.mean([costs[chosen[m][s]] for s in seeds])),
                    common_k=modal.k,
                    common_d=modal.d,
                    common_bits=modal.bits,
                )
            )
        for a, b in COMPARISONS:
            va = [correct_vector(cells[s], chosen[a][s], low_bit) for s in seeds]
            vb = [correct_vector(cells[s], chosen[b][s], low_bit) for s in seeds]
            mean, lo, hi = paired_bootstrap(va, vb, n_boot=n_boot)
            per_seed = [test[s][chosen[a][s]] - test[s][chosen[b][s]] for s in seeds]
            gaps.append(
                dict(
                    base,
                    budget_q=q,
                    comparison=f"{a} - {b}",
                    mean_gap=mean,
                    ci_lo=lo,
                    ci_hi=hi,
                    seed_gaps=";".join(f"{g:.4f}" for g in per_seed),
                )
            )
    return choices, summary, gaps


def compensation(
    regime: str,
    cells: dict[int, Cell],
    definition: str = "balanced",
    low_bit: str = "qat",
    tol: float = 0.05,
) -> list[dict]:
    """Accuracy difference between pairs of configurations of nearly equal cost."""
    seeds = sorted(cells)
    tables = [accuracy_table(cells[s], "test", low_bit) for s in seeds]
    mean = {c: float(np.mean([t[c] for t in tables])) for c in tables[0]}
    costs = grid_costs(definition, configs=list(mean))
    kinds = {
        "more tokens, fewer bits": lambda a, b: (
            a.d == b.d and a.k > b.k and a.bits < b.bits
        ),
        "more tokens, narrower": lambda a, b: (
            a.bits == b.bits and a.k > b.k and a.d < b.d
        ),
        "wider, fewer bits": lambda a, b: a.k == b.k and a.d > b.d and a.bits < b.bits,
    }
    rows = []
    for name, rule in kinds.items():
        diffs = [
            mean[a] - mean[b]
            for a in mean
            for b in mean
            if rule(a, b) and abs(costs[a] - costs[b]) <= tol * costs[b]
        ]
        rows.append(
            dict(
                regime=regime,
                definition=definition,
                low_bit=low_bit,
                trade=name,
                n_pairs=len(diffs),
                mean_diff=float(np.mean(diffs)) if diffs else float("nan"),
                share_first_wins=float(np.mean([d > 0 for d in diffs]))
                if diffs
                else float("nan"),
            )
        )
    return rows


def frontier_rows(
    regime: str,
    cells: dict[int, Cell],
    definition: str = "balanced",
    low_bit: str = "qat",
) -> list[dict]:
    """Mean test accuracy and cost of every configuration, marking the Pareto front."""
    tables = [accuracy_table(cells[s], "test", low_bit) for s in sorted(cells)]
    mean = {c: float(np.mean([t[c] for t in tables])) for c in tables[0]}
    costs = grid_costs(definition, configs=list(mean))
    front = set(alloc.pareto(mean, costs))
    return [
        dict(
            regime=regime,
            k=c.k,
            d=c.d,
            bits=c.bits,
            cost=costs[c],
            mean_test=mean[c],
            on_frontier=c in front,
        )
        for c in mean
    ]


def main(argv=None) -> None:
    args = common_parser(__doc__).parse_args(argv)
    _, regimes, seeds, root, _ = settings(args)
    tables = {name: [] for name in ("choices", "summary", "gaps", "comp", "front")}
    for regime in regimes:
        ce = load_cells(root, regime, seeds, "ce")
        variants = [(d, "qat", "own") for d in COST_DEFINITIONS]
        variants += [("balanced", "ptq", "own"), ("balanced", "qat", "other")]
        for definition, low_bit, pick_on in variants:
            choices, summary, gaps = allocation(
                regime, ce, definition, low_bit, pick_on=pick_on
            )
            if (definition, low_bit, pick_on) == ("balanced", "qat", "own"):
                tables["choices"] += choices
            tables["summary"] += summary
            tables["gaps"] += gaps
        tables["comp"] += compensation(regime, ce)
        tables["front"] += frontier_rows(regime, ce)
    names = {
        "choices": "e2_choices",
        "summary": "e2_allocation",
        "gaps": "e2_gaps",
        "comp": "e2_trades",
        "front": "e2_frontier",
    }
    for key, name in names.items():
        write_csv(root / f"{name}.csv", tables[key])
    plot_frontier(tables["front"], root / "e2_frontier.png")
    print(f"E2 tables in {root}")
