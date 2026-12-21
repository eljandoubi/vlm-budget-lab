from dataclasses import replace

from vlm_budget.grid import QUICK, plan, run_cell, train_spec

SMALL = replace(QUICK, widths=(16,), ptq_bits=(4,), qat_bits=(4,))


def quiet(_message: str) -> None:
    return None


def test_distillation_settings_reach_the_training_spec():
    spec = replace(SMALL, kd_weight=0.3, kd_temperature=1.5)
    assert train_spec(spec, "kd", 16).kd_weight == 0.3
    assert train_spec(spec, "kd", 16).temperature == 1.5
    assert train_spec(spec, "ce", 16).kd_weight == 0.0


def test_extra_recipe_trains_only_the_largest_model():
    assert plan("extra", SMALL) == [("learned", 64, 16)]


def test_a_finished_cell_is_not_trained_again(tmp_path):
    raw, work = tmp_path / "raw", tmp_path / "work"
    first = run_cell("R1", 0, "ce", SMALL, raw, work, log=quiet)
    stamp = (raw / "R1_s0_ce.json").stat().st_mtime_ns
    again = run_cell("R1", 0, "ce", SMALL, raw, work, log=quiet)
    assert (raw / "R1_s0_ce.json").stat().st_mtime_ns == stamp
    assert again.rows == first.rows


def test_extra_control_continues_the_saved_teacher_without_rounding(tmp_path):
    raw, work = tmp_path / "raw", tmp_path / "work"
    run_cell("R1", 0, "ce", SMALL, raw, work, log=quiet)
    cell = run_cell("R1", 0, "extra", SMALL, raw, work, log=quiet)
    assert [(r["k"], r["d"], r["mode"], r["bits"]) for r in cell.rows] == [
        (64, 16, "fp32", 32)
    ]
