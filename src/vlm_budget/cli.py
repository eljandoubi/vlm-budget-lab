"""Command line: cost of a configuration, sample questions, cost table of the grid."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import cost as cs
from .data import make_split
from .scene import ANSWERS, question_text
from .tables import write_csv


def _cost(args: argparse.Namespace) -> None:
    cfg = cs.Config(args.k, args.d, args.bits)
    c, ref = cs.cost(cfg), cs.reference_cost()
    print(f"config k={cfg.k} d={cfg.d} bits={cfg.bits}")
    print(f"weight bytes      {c.weight_bytes:.0f}")
    print(f"activation bytes  {c.activation_bytes:.0f}")
    print(f"flops             {c.flops:.0f}")
    print(f"scalar cost       {cs.scalar_cost(c, ref):.4f}")


def _sample(args: argparse.Namespace) -> None:
    data = make_split(args.regime, args.seed, "val", args.n)
    for i in range(args.n):
        question = question_text(data.qtok[i].tolist())
        print(f"{question} -> {ANSWERS[int(data.answer[i])]}")


def _grid(args: argparse.Namespace) -> None:
    costs = cs.grid_costs(args.definition)
    levels = np.quantile(list(costs.values()), [0.25, 0.5, 0.75])
    print(f"definition {args.definition}, {len(costs)} configurations")
    print("budget quantiles 0.25 0.5 0.75: " + " ".join(f"{q:.4f}" for q in levels))
    for cfg, value in sorted(costs.items(), key=lambda item: item[1]):
        print(f"k={cfg.k:<3} d={cfg.d:<4} bits={cfg.bits:<3} {value:.4f}")
    if args.write:
        write_csv(args.write, cs.grid_rows())
        print(f"cost terms in {args.write}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="vlm-budget")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("cost", help="cost of one configuration")
    p.add_argument("--k", type=int, required=True)
    p.add_argument("--d", type=int, required=True)
    p.add_argument("--bits", type=int, default=cs.FP32)
    p.set_defaults(run=_cost)
    p = sub.add_parser("sample", help="print questions and answers of a regime")
    p.add_argument("--regime", default="R1")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n", type=int, default=5)
    p.set_defaults(run=_sample)
    p = sub.add_parser("grid", help="scalar cost of every grid configuration")
    p.add_argument(
        "--definition", default="balanced", choices=list(cs.COST_DEFINITIONS)
    )
    p.add_argument(
        "--write",
        type=Path,
        help="also save the cost terms and the balanced scalar cost to this CSV",
    )
    p.set_defaults(run=_grid)
    args = parser.parse_args(argv)
    args.run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
