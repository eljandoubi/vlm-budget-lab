"""E3: gain of distilled students over cross-entropy students."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .cost import Config, grid_costs
from .e2 import allocation
from .grid import GridSpec, run_cell
from .plots import plot_gain
from .results import Cell, accuracy_table, array_key, correct_vector, mode_for
from .runner import common_parser, load_cells, settings
from .stats import paired_bootstrap
from .tables import write_csv


def with_teacher_rows(kd: Cell, ce: Cell, spec: GridSpec) -> Cell:
    """The distilled grid plus the teacher's own rows, taken from the CE cell."""
    k_max, d_max = max(spec.ks), max(spec.widths)
    own = [
        r
        for r in ce.rows
        if r["selector"] == "learned" and (r["k"], r["d"]) == (k_max, d_max)
    ]
    arrays = dict(kd.correct)
    for r in own:
        key = array_key("learned", k_max, d_max, r["mode"], r["bits"])
        arrays[key] = ce.correct[key]
    return Cell(kd.meta, kd.rows + own, arrays)


def gain_rows(
    regime: str,
    ce: dict[int, Cell],
    kd: dict[int, Cell],
    low_bit: str = "qat",
    definition: str = "balanced",
    n_boot: int = 500,
) -> list[dict]:
    """Per configuration: CE and KD test accuracy, paired gain and its interval."""
    seeds = sorted(kd)
    kd_tables = [accuracy_table(kd[s], "test", low_bit) for s in seeds]
    ce_tables = [accuracy_table(ce[s], "test", low_bit) for s in seeds]
    configs = sorted(kd_tables[0], key=lambda c: (c.d, c.k, c.bits))
    costs = grid_costs(definition, configs=list(ce_tables[0]))
    rows = []
    for cfg in configs:
        a = [correct_vector(kd[s], cfg, low_bit) for s in seeds]
        b = [correct_vector(ce[s], cfg, low_bit) for s in seeds]
        gain, lo, hi = paired_bootstrap(a, b, n_boot=n_boot)
        rows.append(
            dict(
                regime=regime,
                k=cfg.k,
                d=cfg.d,
                bits=cfg.bits,
                mode=mode_for(cfg.bits, low_bit),
                cost=costs[cfg],
                ce_acc=float(np.mean([t[cfg] for t in ce_tables])),
                kd_acc=float(np.mean([t[cfg] for t in kd_tables])),
                gain=gain,
                ci_lo=lo,
                ci_hi=hi,
            )
        )
    return rows


def split_rows(ce_choices: list[dict], kd_choices: list[dict]) -> list[dict]:
    """Does distillation move the configuration the joint search picks?"""

    def joint(rows: list[dict]) -> dict:
        return {(r["budget_q"], r["seed"]): r for r in rows if r["method"] == "joint"}

    a, b = joint(ce_choices), joint(kd_choices)
    out = []
    for q in sorted({key[0] for key in a}):
        seeds = sorted(s for (qq, s) in a if qq == q)
        same = [
            (a[q, s]["k"], a[q, s]["d"], a[q, s]["bits"])
            == (b[q, s]["k"], b[q, s]["d"], b[q, s]["bits"])
            for s in seeds
        ]
        modal = {
            name: max(
                {
                    Config(r["k"], r["d"], r["bits"])
                    for (qq, _), r in rows.items()
                    if qq == q
                },
                key=lambda c, rows=rows: sum(
                    Config(r["k"], r["d"], r["bits"]) == c
                    for (qq, _), r in rows.items()
                    if qq == q
                ),
            )
            for name, rows in (("ce", a), ("kd", b))
        }
        out.append(
            dict(
                regime=a[q, seeds[0]]["regime"],
                budget_q=q,
                share_same_choice=float(np.mean(same)),
                ce_common=f"k{modal['ce'].k} d{modal['ce'].d} b{modal['ce'].bits}",
                kd_common=f"k{modal['kd'].k} d{modal['kd'].d} b{modal['kd'].bits}",
                ce_test=float(np.mean([a[q, s]["test_acc"] for s in seeds])),
                kd_test=float(np.mean([b[q, s]["test_acc"] for s in seeds])),
            )
        )
    return out


def main(argv=None) -> None:
    parser = common_parser(__doc__)
    parser.add_argument("--tabulate-only", action="store_true")
    args = parser.parse_args(argv)
    spec, regimes, seeds, root, work = settings(args)
    students = replace(spec, qat_bits=())
    if not args.tabulate_only:
        for regime in regimes:
            for seed in seeds:
                run_cell(regime, seed, "kd", students, root / "raw", work)
    gains, splits = [], []
    for regime in regimes:
        ce = load_cells(root, regime, seeds, "ce")
        kd = load_cells(root, regime, seeds, "kd")
        gains += gain_rows(regime, ce, kd, low_bit="ptq")
        kd_full = {s: with_teacher_rows(kd[s], ce[s], spec) for s in seeds}
        ce_choices, _, _ = allocation(regime, ce, low_bit="ptq", n_boot=10)
        kd_choices, _, _ = allocation(regime, kd_full, low_bit="ptq", n_boot=10)
        splits += split_rows(ce_choices, kd_choices)
    write_csv(root / "e3_gain.csv", gains)
    write_csv(root / "e3_split.csv", splits)
    plot_gain(gains, root / "e3_gain.png")
    print(f"E3 tables in {root}")
