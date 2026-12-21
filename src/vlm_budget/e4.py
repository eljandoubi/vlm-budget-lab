"""E4: wall-clock latency of the fp32 models against the analytic cost."""

from __future__ import annotations

import os
import time

import numpy as np
import torch
from scipy import stats

from .cost import FP32, Config, cost, grid_costs, grid_rows
from .data import N_PATCHES, PATCH_DIM
from .grid import GridSpec
from .model import BudgetNet
from .plots import plot_latency
from .runner import common_parser, settings
from .tables import write_csv

PREDICTORS = ("flops", "activation_bytes", "weight_bytes", "scalar_cost")


def median_latency_ms(
    k: int, d: int, batch: int, threads: int, warmup: int = 20, repeats: int = 100
) -> tuple[float, float, float]:
    """Median, lower and upper quartile of one forward pass in milliseconds."""
    torch.set_num_threads(threads)
    torch.manual_seed(0)
    model = BudgetNet(d, k).eval()
    patches = torch.rand(batch, N_PATCHES, PATCH_DIM)
    qtok = torch.tensor([[1, 9, 0]] * batch)
    times = []
    with torch.inference_mode():
        for _ in range(warmup):
            model(patches, qtok)
        for _ in range(repeats):
            start = time.perf_counter()
            model(patches, qtok)
            times.append((time.perf_counter() - start) * 1e3)
    q1, med, q3 = np.percentile(times, [25, 50, 75])
    return float(med), float(q1), float(q3)


def latency_rows(spec: GridSpec, settings, repeats: int = 100) -> list[dict]:
    """Latency of every (k, width) of the grid for each (batch, threads) setting."""
    configs = [Config(k, d, FP32) for d in spec.widths for k in spec.ks]
    scalar = grid_costs(configs=configs)
    rows = []
    for batch, threads in settings:
        for cfg in configs:
            med, q1, q3 = median_latency_ms(
                cfg.k, cfg.d, batch, threads, repeats=repeats
            )
            c = cost(cfg)
            rows.append(
                dict(
                    k=cfg.k,
                    d=cfg.d,
                    batch=batch,
                    threads=threads,
                    median_ms=med,
                    q1_ms=q1,
                    q3_ms=q3,
                    flops=c.flops,
                    activation_bytes=c.activation_bytes,
                    weight_bytes=c.weight_bytes,
                    scalar_cost=scalar[cfg],
                    load_average=os.getloadavg()[0],
                )
            )
    return rows


def fit_rows(rows: list[dict]) -> list[dict]:
    """Spearman rank correlation and a linear fit of latency on each cost term."""
    out = []
    for batch, threads in sorted({(r["batch"], r["threads"]) for r in rows}):
        part = [r for r in rows if (r["batch"], r["threads"]) == (batch, threads)]
        y = np.array([r["median_ms"] for r in part])
        for name in PREDICTORS:
            x = np.array([r[name] for r in part])
            slope, intercept = np.polyfit(x, y, 1)
            pred = slope * x + intercept
            ss_tot = float(((y - y.mean()) ** 2).sum())
            r2 = 1 - float(((y - pred) ** 2).sum()) / ss_tot if ss_tot > 0 else 0.0
            out.append(
                dict(
                    batch=batch,
                    threads=threads,
                    predictor=name,
                    n=len(part),
                    spearman=float(stats.spearmanr(x, y).statistic),
                    slope=float(slope),
                    intercept=float(intercept),
                    r2=r2,
                )
            )
    return out


def main(argv=None) -> None:
    parser = common_parser(__doc__)
    parser.add_argument("--repeats", type=int)
    args = parser.parse_args(argv)
    spec, _, _, root, _ = settings(args)
    repeats = args.repeats or (5 if args.quick else 100)
    rows = latency_rows(spec, [(1, 1), (32, 1), (32, 4)], repeats=repeats)
    write_csv(root / "e4_latency.csv", rows)
    write_csv(root / "e4_fit.csv", fit_rows(rows))
    write_csv(root / "cost_grid.csv", grid_rows())
    plot_latency(rows, root / "e4_latency.png")
    print(f"E4 tables in {root}")
