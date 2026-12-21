import numpy as np

from vlm_budget import e2
from vlm_budget.cost import BITS, Config
from vlm_budget.results import Cell, array_key, mode_for

KS, WIDTHS = (8, 16, 32), (16, 32)


def fake_cell(score, n=300, seed=0):
    rng = np.random.default_rng(seed)
    rows, correct = [], {}
    for k in KS:
        for d in WIDTHS:
            for bits in BITS:
                mode, acc = mode_for(bits), score(Config(k, d, bits))
                rows.append(
                    dict(
                        selector="learned",
                        k=k,
                        d=d,
                        mode=mode,
                        bits=bits,
                        val_acc=acc,
                        test_acc=acc,
                    )
                )
                correct[array_key("learned", k, d, mode, bits)] = rng.random(n) < acc
    return Cell({"n_test": n}, rows, correct)


def test_more_tokens_for_fewer_bits_wins_when_tokens_are_what_matters():
    def score(c):
        return 0.5 + 0.004 * c.k - 0.001 * c.bits

    cells = {s: fake_cell(score, seed=s) for s in (0, 1)}
    rows = e2.compensation("R1", cells, tol=0.5)
    first = next(r for r in rows if r["trade"] == "more tokens, fewer bits")
    assert first["n_pairs"] > 0
    assert first["share_first_wins"] == 1.0 and first["mean_diff"] > 0


def test_joint_search_takes_the_best_configuration_that_fits():
    def score(c):
        return 0.5 + 0.0002 * c.k + 0.0003 * c.d - 0.0001 * c.bits

    cells = {s: fake_cell(score, seed=s) for s in (0, 1)}
    choices, summary, gaps = e2.allocation("R1", cells, n_boot=50)
    for row in (r for r in choices if r["method"] == "joint"):
        within = [
            score(Config(k, d, b))
            for k in KS
            for d in WIDTHS
            for b in BITS
            if e2.grid_costs(configs=[Config(k, d, b), Config(32, 32, 32)])[
                Config(k, d, b)
            ]
            <= row["budget"]
        ]
        assert abs(row["val_acc"] - max(within)) < 1e-12
    assert {r["method"] for r in summary} == set(e2.METHODS)
    for row in (r for r in summary if r["method"] == "joint"):
        assert len(row["picks"].split(";")) == row["n_seeds"] == 2
    assert len(gaps) == 3 * len(e2.COMPARISONS)


def test_picking_on_the_other_seeds_ignores_a_lucky_run():
    lucky = Config(8, 16, 2)

    def base(c):
        return 0.5 + 0.0002 * c.k + 0.0003 * c.d - 0.0001 * c.bits

    def with_luck(c):
        return base(c) + (0.3 if c == lucky else 0.0)

    cells = {
        0: fake_cell(with_luck, seed=0),
        1: fake_cell(base, seed=1),
        2: fake_cell(base, seed=2),
    }
    own = e2.allocation("R1", cells, n_boot=20)[0]
    other = e2.allocation("R1", cells, n_boot=20, pick_on="other")[0]

    def seed0_joint(choices):
        return {
            (r["k"], r["d"], r["bits"])
            for r in choices
            if r["method"] == "joint" and r["seed"] == 0
        }

    assert seed0_joint(own) == {(8, 16, 2)}
    assert (8, 16, 2) not in seed0_joint(other)
