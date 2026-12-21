"""Figures drawn from the result tables."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import NullFormatter  # noqa: E402

COLOURS = ("#1f77b4", "#d62728", "#2ca02c")
DPI = 110


def _log_cost_axis(ax) -> None:
    ax.set_xscale("log")
    ax.set_xticks([0.03, 0.1, 0.3, 1.0], ["0.03", "0.1", "0.3", "1"])
    ax.xaxis.set_minor_formatter(NullFormatter())


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def plot_knobs(rows: list[dict], path: Path) -> None:
    """Accuracy against tokens, width and bits per regime (bars: std over seeds)."""
    regimes = sorted({r["regime"] for r in rows})
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
    titles = {"tokens": "visual tokens kept", "width": "width", "bits": "weight bits"}
    for ax, knob in zip(axes, titles, strict=True):
        for regime, colour in zip(regimes, COLOURS, strict=False):
            part = [r for r in rows if r["regime"] == regime and r["knob"] == knob]
            if knob != "bits":
                series = {"": part}
            else:
                fp32 = [r for r in part if r["mode"] == "fp32"]
                ptq = [r for r in part if r["mode"] == "ptq"]
                qat = [r for r in part if r["mode"] == "qat"]
                high = [r for r in ptq if int(r["value"]) > 4]
                series = {"": fp32 + high + qat, "ptq only": fp32 + ptq}
            for name, rs in series.items():
                rs = sorted(rs, key=lambda r: int(r["value"]))
                ax.errorbar(
                    [str(r["value"]) for r in rs],
                    [float(r["mean"]) for r in rs],
                    yerr=[float(r["std"]) for r in rs],
                    color=colour,
                    ls="--" if name else "-",
                    marker="o",
                    ms=3,
                    capsize=2,
                    label=f"{regime} {name}".strip(),
                )
        ax.set_xlabel(titles[knob])
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("test accuracy")
    axes[2].legend(fontsize=7)
    _save(fig, path)


def plot_frontier(rows: list[dict], path: Path) -> None:
    """Mean test accuracy against cost per regime, with the budgets and the front."""
    regimes = sorted({r["regime"] for r in rows})
    fig, axes = plt.subplots(
        1, len(regimes), figsize=(3.4 * len(regimes), 3.2), sharey=True
    )
    axes = [axes] if len(regimes) == 1 else list(axes)
    for ax, regime in zip(axes, regimes, strict=True):
        part = [r for r in rows if r["regime"] == regime]
        low = [r for r in part if int(r["bits"]) <= 4]
        high = [r for r in part if int(r["bits"]) > 4]
        for rs, colour, name in (
            (high, "#7f7f7f", "6 bits or more"),
            (low, "#d62728", "4 bits or less"),
        ):
            ax.scatter(
                [float(r["cost"]) for r in rs],
                [float(r["mean_test"]) for r in rs],
                c=colour,
                s=[8 + 0.25 * int(r["k"]) for r in rs],
                marker="o",
                alpha=0.7,
                label=name,
            )
        front = sorted(
            (r for r in part if str(r["on_frontier"]) == "True"),
            key=lambda r: float(r["cost"]),
        )
        ax.plot(
            [float(r["cost"]) for r in front],
            [float(r["mean_test"]) for r in front],
            "k-",
            lw=1,
        )
        for level in np.quantile([float(r["cost"]) for r in part], (0.25, 0.5, 0.75)):
            ax.axvline(level, color="k", ls=":", lw=0.8)
        ax.set_title(regime)
        _log_cost_axis(ax)
        ax.set_xlabel("cost (largest model = 1)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("mean test accuracy")
    axes[0].legend(fontsize=7, loc="lower right")
    _save(fig, path)


def plot_gain(rows: list[dict], path: Path) -> None:
    """Gain of the distilled student over the cross-entropy student against cost."""
    regimes = sorted({r["regime"] for r in rows})
    fig, axes = plt.subplots(
        1, len(regimes), figsize=(3.4 * len(regimes), 3.2), sharey=True
    )
    axes = [axes] if len(regimes) == 1 else list(axes)
    for ax, regime in zip(axes, regimes, strict=True):
        for mode, colour in (
            ("fp32", "#1f77b4"),
            ("ptq", "#7f7f7f"),
            ("qat", "#d62728"),
        ):
            rs = [r for r in rows if r["regime"] == regime and r["mode"] == mode]
            if not rs:
                continue
            ax.errorbar(
                [float(r["cost"]) for r in rs],
                [float(r["gain"]) for r in rs],
                yerr=[
                    [float(r["gain"]) - float(r["ci_lo"]) for r in rs],
                    [float(r["ci_hi"]) - float(r["gain"]) for r in rs],
                ],
                fmt="o",
                ms=3,
                color=colour,
                alpha=0.7,
                label=mode,
            )
        ax.axhline(0, color="k", lw=0.8)
        ax.set_title(regime)
        _log_cost_axis(ax)
        ax.set_xlabel("cost (largest model = 1)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("gain in test accuracy")
    axes[0].legend(fontsize=7)
    _save(fig, path)


def plot_latency(rows: list[dict], path: Path) -> None:
    """Median latency against the scalar cost for each batch size and thread count."""
    settings = sorted({(int(r["batch"]), int(r["threads"])) for r in rows})
    fig, axes = plt.subplots(1, len(settings), figsize=(3.4 * len(settings), 3.2))
    axes = [axes] if len(settings) == 1 else list(axes)
    for ax, (batch, threads) in zip(axes, settings, strict=True):
        part = [
            r for r in rows if (int(r["batch"]), int(r["threads"])) == (batch, threads)
        ]
        ax.scatter(
            [float(r["scalar_cost"]) for r in part],
            [float(r["median_ms"]) for r in part],
            s=14,
        )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"batch {batch}, {threads} thread(s)")
        ax.set_xlabel("scalar cost (fp32 grid)")
        ax.grid(alpha=0.3, which="both")
    axes[0].set_ylabel("median latency (ms)")
    _save(fig, path)
