from vlm_budget import e1, e2, e3, e4, report
from vlm_budget.tables import read_csv


def test_quick_pipeline_runs_every_experiment(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    flags = ["--quick", "--regimes", "R1", "--seeds", "0,1"]
    e1.main(flags)
    e2.main(flags)
    e3.main(flags)
    e4.main(["--quick"])
    root = tmp_path / "runs" / "quick"

    knobs = read_csv(root / "e1_knobs.csv")
    assert {r["knob"] for r in knobs} == {"tokens", "width", "bits"}
    modes = {r["mode"] for r in knobs if r["knob"] == "bits"}
    assert modes == {"fp32", "ptq", "qat", "extra"}
    assert all(0.0 <= float(r["mean"]) <= 1.0 for r in knobs)
    controls = read_csv(root / "e1_controls.csv")
    assert {r["selector"] for r in controls} == {
        "learned",
        "saliency",
        "random",
        "all tokens",
    }
    baselines = read_csv(root / "baselines.csv")
    assert len(baselines) == 2 and float(baselines[0]["chance"]) < 0.5

    choices = read_csv(root / "e2_choices.csv")
    for q in {r["budget_q"] for r in choices}:
        for seed in {r["seed"] for r in choices}:
            part = [r for r in choices if r["budget_q"] == q and r["seed"] == seed]
            best = max(float(r["val_acc"]) for r in part)
            joint = next(r for r in part if r["method"] == "joint")
            assert float(joint["val_acc"]) == best
            assert all(float(r["cost"]) <= float(r["budget"]) + 1e-9 for r in part)
    gaps = read_csv(root / "e2_gaps.csv")
    assert all(
        float(r["ci_lo"]) <= float(r["mean_gap"]) <= float(r["ci_hi"]) for r in gaps
    )

    gain = read_csv(root / "e3_gain.csv")
    assert gain and all(
        float(r["ci_lo"]) <= float(r["gain"]) <= float(r["ci_hi"]) for r in gain
    )
    assert read_csv(root / "e3_split.csv")
    assert len(read_csv(root / "e4_latency.csv")) == 12
    assert len(read_csv(root / "cost_grid.csv")) == 72
    assert {r["predictor"] for r in read_csv(root / "e4_fit.csv")} == set(e4.PREDICTORS)
    assert (root / "e1_knobs.png").exists() and (root / "e4_latency.png").exists()
    capsys.readouterr()
    report.main(["--root", str(root)])
    printed = capsys.readouterr().out
    assert all(f"## {name}" in printed for name in report.SECTIONS)
    assert printed.count("| regime") >= 8
    assert "| $(8, 32, 4)$ | 26,036 | 48,520 | 696,448 | 0.0317 |" in printed
    assert "fp32, fine-tuned like QAT" in printed and "32 bits" not in printed
