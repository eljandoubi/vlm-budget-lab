"""E1: train the grid and the selection controls, then tabulate each knob alone."""

from __future__ import annotations

from pathlib import Path

from .data import chance_accuracy, make_split, question_only_accuracy
from .grid import GridSpec, run_cell
from .plots import plot_knobs
from .results import Cell, index_rows
from .runner import common_parser, load_cells, settings
from .stats import mean_std
from .tables import write_csv


def _stat(cells: list[Cell], key: tuple) -> tuple[float, float, int]:
    mean, std = mean_std([index_rows(c)[key]["test_acc"] for c in cells])
    return mean, std, len(cells)


def knob_rows(
    regime: str, cells: list[Cell], spec: GridSpec, extra: list[Cell] | None = None
) -> list[dict]:
    """Test accuracy against tokens, width and bits, the other two knobs at maximum."""
    k_max, d_max = max(spec.ks), max(spec.widths)
    rows = []

    def add(knob: str, value: int, mode: str, k: int, d: int, bits: int) -> None:
        mean, std, n = _stat(cells, ("learned", k, d, mode, bits))
        rows.append(
            dict(
                regime=regime,
                knob=knob,
                value=value,
                mode=mode,
                n_seeds=n,
                mean=mean,
                std=std,
            )
        )

    for k in spec.ks:
        add("tokens", k, "fp32", k, d_max, 32)
    for d in spec.widths:
        add("width", d, "fp32", k_max, d, 32)
    add("bits", 32, "fp32", k_max, d_max, 32)
    for bits in spec.ptq_bits:
        add("bits", bits, "ptq", k_max, d_max, bits)
    for bits in spec.qat_bits:
        add("bits", bits, "qat", k_max, d_max, bits)
    if extra:
        mean, std, n = _stat(extra, ("learned", k_max, d_max, "fp32", 32))
        rows.append(
            dict(
                regime=regime,
                knob="bits",
                value=32,
                mode="extra",
                n_seeds=n,
                mean=mean,
                std=std,
            )
        )
    return rows


def control_rows(
    regime: str, ce_cells: list[Cell], control_cells: list[Cell], spec: GridSpec
) -> list[dict]:
    """fp32 accuracy of the learned scorer, fixed saliency and random patches."""
    width = spec.control_width
    rows = []
    for k in spec.ks:
        for selector in ("learned", "saliency", "random"):
            if k == max(spec.ks):
                if selector != "learned":
                    continue
                source, name = ce_cells, "all tokens"
            elif selector == "learned":
                source, name = ce_cells, selector
            else:
                source, name = control_cells, selector
            mean, std, n = _stat(source, (selector, k, width, "fp32", 32))
            rows.append(
                dict(
                    regime=regime,
                    k=k,
                    selector=name,
                    width=width,
                    n_seeds=n,
                    mean=mean,
                    std=std,
                )
            )
    return rows


def baseline_rows(regime: str, seeds: list[int], spec: GridSpec) -> list[dict]:
    """Chance and question-only accuracy on each seed's test split."""
    rows = []
    for seed in seeds:
        train = make_split(regime, seed, "train", spec.n_train)
        test = make_split(regime, seed, "test", spec.n_test)
        rows.append(
            dict(
                regime=regime,
                seed=seed,
                chance=chance_accuracy(test.qtype),
                question_only=question_only_accuracy(train, test),
                n_train=spec.n_train,
                n_test=spec.n_test,
            )
        )
    return rows


def train(spec, regimes, seeds, root: Path, work: Path) -> None:
    for regime in regimes:
        for seed in seeds:
            for recipe in ("ce", "control", "extra"):
                run_cell(regime, seed, recipe, spec, root / "raw", work)


def tabulate(spec, regimes, seeds, root: Path) -> None:
    knobs, controls, baselines = [], [], []
    for regime in regimes:
        ce = list(load_cells(root, regime, seeds, "ce").values())
        control = list(load_cells(root, regime, seeds, "control").values())
        extra = list(load_cells(root, regime, seeds, "extra").values())
        knobs += knob_rows(regime, ce, spec, extra)
        controls += control_rows(regime, ce, control, spec)
        baselines += baseline_rows(regime, seeds, spec)
    write_csv(root / "e1_knobs.csv", knobs)
    write_csv(root / "e1_controls.csv", controls)
    write_csv(root / "baselines.csv", baselines)
    plot_knobs(knobs, root / "e1_knobs.png")


def main(argv=None) -> None:
    parser = common_parser(__doc__)
    parser.add_argument("--tabulate-only", action="store_true")
    args = parser.parse_args(argv)
    spec, regimes, seeds, root, work = settings(args)
    if not args.tabulate_only:
        train(spec, regimes, seeds, root, work)
    tabulate(spec, regimes, seeds, root)
    print(f"E1 tables in {root}")
