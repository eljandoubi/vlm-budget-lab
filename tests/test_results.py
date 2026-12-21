import numpy as np

from vlm_budget import results as rs
from vlm_budget.cost import Config


def fake_cell():
    rows = []
    for mode, bits, val, test in [
        ("fp32", 32, 0.9, 0.8),
        ("ptq", 4, 0.5, 0.4),
        ("qat", 4, 0.7, 0.6),
        ("ptq", 8, 0.88, 0.78),
    ]:
        rows.append(
            dict(
                selector="learned",
                k=8,
                d=32,
                mode=mode,
                bits=bits,
                val_acc=val,
                test_acc=test,
            )
        )
    rows.append(
        dict(
            selector="saliency",
            k=8,
            d=32,
            mode="fp32",
            bits=32,
            val_acc=0.1,
            test_acc=0.1,
        )
    )
    return rows


def test_cell_round_trip_keeps_rows_and_correctness(tmp_path):
    rng = np.random.default_rng(0)
    vec = rng.random(37) < 0.5
    key = rs.array_key("learned", 8, 32, "fp32", 32)
    prefix = rs.cell_prefix(tmp_path, "R1", 0, "ce")
    rs.save_cell(prefix, {"n_test": 37}, fake_cell(), {key: vec})
    cell = rs.load_cell(prefix)
    assert cell.meta == {"n_test": 37}
    assert cell.rows == fake_cell()
    assert np.array_equal(cell.correct[key], vec)
    assert cell.correct[key].dtype == bool


def test_accuracy_table_picks_qat_or_ptq_for_low_bits():
    cell = rs.Cell({}, fake_cell(), {})
    qat = rs.accuracy_table(cell, "test", "qat")
    ptq = rs.accuracy_table(cell, "test", "ptq")
    assert qat[Config(8, 32, 4)] == 0.6 and ptq[Config(8, 32, 4)] == 0.4
    assert qat[Config(8, 32, 8)] == ptq[Config(8, 32, 8)] == 0.78
    assert qat[Config(8, 32, 32)] == 0.8
    assert rs.accuracy_table(cell, "val")[Config(8, 32, 4)] == 0.7
    assert len(qat) == 3


def test_mode_for():
    assert rs.mode_for(32) == "fp32"
    assert rs.mode_for(3) == "qat" and rs.mode_for(3, "ptq") == "ptq"
    assert rs.mode_for(6) == "ptq"
