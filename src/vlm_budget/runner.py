"""Shared command-line settings and loading of saved grid cells."""

from __future__ import annotations

import argparse
from pathlib import Path

from .grid import QUICK, GridSpec
from .results import Cell, cell_prefix, load_cell


def common_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument(
        "--quick", action="store_true", help="tiny sizes, writes to runs/quick"
    )
    p.add_argument(
        "--regimes", help="comma separated, default R1,R2,R3 (R1,R3 if quick)"
    )
    p.add_argument("--seeds", help="comma separated, default 0,1,2 (0,1 if quick)")
    p.add_argument("--root", type=Path, help="folder for raw runs and tables")
    return p


def settings(args: argparse.Namespace):
    """Grid spec, regimes, seeds, results root and scratch folder for a run."""
    spec = QUICK if args.quick else GridSpec()
    regimes = (args.regimes or ("R1,R3" if args.quick else "R1,R2,R3")).split(",")
    seeds = [
        int(s) for s in (args.seeds or ("0,1" if args.quick else "0,1,2")).split(",")
    ]
    root = args.root or Path("runs/quick" if args.quick else "results")
    work = Path("runs") / ("quick" if args.quick else "work")
    return spec, regimes, seeds, root, work


def load_cells(
    root: Path, regime: str, seeds: list[int], recipe: str
) -> dict[int, Cell]:
    return {s: load_cell(cell_prefix(root / "raw", regime, s, recipe)) for s in seeds}
