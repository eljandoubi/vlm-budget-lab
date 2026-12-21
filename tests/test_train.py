from vlm_budget.data import make_split
from vlm_budget.grid import GridSpec, train_spec
from vlm_budget.model import BudgetNet
from vlm_budget.train import QAT_FRACTION, TrainSpec, finetune_quantized, fit


def recorded_batch_sizes(model: BudgetNet) -> list[int]:
    sizes: list[int] = []
    model.register_forward_pre_hook(lambda _module, args: sizes.append(len(args[0])))
    return sizes


def test_fit_runs_whole_batches_only():
    train = make_split("R1", 0, "train", 200)
    model = BudgetNet(16, 8)
    sizes = recorded_batch_sizes(model)
    fit(model, train, TrainSpec(samples=1000, batch=64), seed=0)
    # 1000 // 64 = 15 batches, 960 examples: the last 40 are not trained on
    assert sizes == [64] * 15


def test_fine_tuning_runs_a_quarter_of_the_requested_samples_in_whole_batches():
    train = make_split("R1", 0, "train", 200)
    model = BudgetNet(16, 8)
    sizes = recorded_batch_sizes(model)
    finetune_quantized(model, train, TrainSpec(samples=1000, batch=64), 4, seed=0)
    # 250 requested, 250 // 64 = 3 batches, 192 examples
    assert sizes == [64] * 3


def test_default_budgets_are_the_requested_counts_of_the_readme():
    spec = train_spec(GridSpec(), "ce", 32)
    assert (spec.samples, spec.batch) == (100000, 64)
    assert int(spec.samples * QAT_FRACTION) == 25000
