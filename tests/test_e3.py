import pytest

from vlm_budget import e3


def joint(q, seed, k, d, bits, test_acc):
    return dict(
        regime="R1",
        budget_q=q,
        seed=seed,
        method="joint",
        k=k,
        d=d,
        bits=bits,
        test_acc=test_acc,
    )


def test_split_rows_list_the_picks_of_each_seed():
    ce = [joint(0.5, 0, 8, 32, 4, 0.70), joint(0.5, 1, 16, 32, 4, 0.80)]
    kd = [joint(0.5, 0, 8, 32, 4, 0.75), joint(0.5, 1, 32, 64, 3, 0.85)]
    (row,) = e3.split_rows(ce, kd)
    assert row["ce_picks"] == "8/32/4;16/32/4"
    assert row["kd_picks"] == "8/32/4;32/64/3"
    assert row["share_same_choice"] == 0.5
    assert row["ce_test"] == pytest.approx(0.75)
    assert row["kd_test"] == pytest.approx(0.80)
