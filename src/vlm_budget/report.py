"""Print the markdown tables of the README from the CSV files of a results folder."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from .tables import markdown_table, pm, read_csv

WORKED_COSTS = ((8, 32, 4), (64, 128, 32))


def _group(rows: list[dict], *keys: str) -> dict:
    out = defaultdict(list)
    for r in rows:
        out[tuple(r[k] for k in keys)].append(r)
    return out


def _acc(row: dict) -> str:
    return pm(float(row["mean"]), float(row["std"]))


def _signed(value: float, digits: int = 3) -> str:
    return f"{value:+.{digits}f}"


def _gap(row: dict) -> str:
    gap, lo, hi = (float(row[k]) for k in ("mean_gap", "ci_lo", "ci_hi"))
    return f"{_signed(gap)} [{_signed(lo)}, {_signed(hi)}]"


def cost_table(root: Path) -> str:
    rows = {
        (int(r["k"]), int(r["d"]), int(r["bits"])): r
        for r in read_csv(root / "cost_grid.csv")
    }
    out = []
    for k, d, bits in WORKED_COSTS:
        r = rows[(k, d, bits)]
        out.append(
            [
                f"$({k}, {d}, {bits})$",
                f"{int(r['weight_bytes']):,}",
                f"{int(r['activation_bytes']):,}",
                f"{int(r['flops']):,}",
                f"{float(r['scalar_cost']):.4f}",
            ]
        )
    header = ["configuration", "weight bytes", "activation bytes", "FLOPs", "cost"]
    return markdown_table(out, header)


def reference_table(root: Path) -> str:
    rows = []
    for (regime,), part in sorted(
        _group(read_csv(root / "baselines.csv"), "regime").items()
    ):
        chance = float(np.mean([float(r["chance"]) for r in part]))
        qonly = [float(r["question_only"]) for r in part]
        rows.append(
            [
                regime,
                f"{chance:.3f}",
                pm(float(np.mean(qonly)), float(np.std(qonly, ddof=1))),
            ]
        )
    return markdown_table(rows, ["regime", "chance", "question only"])


def knob_tables(root: Path) -> str:
    data = read_csv(root / "e1_knobs.csv")
    out = []
    for knob, title in (
        ("tokens", "tokens kept (width 128, fp32)"),
        ("width", "width (64 tokens, fp32)"),
    ):
        part = [r for r in data if r["knob"] == knob]
        values = sorted({int(r["value"]) for r in part})
        rows = []
        for regime in sorted({r["regime"] for r in part}):
            by = {int(r["value"]): r for r in part if r["regime"] == regime}
            rows.append([regime] + [_acc(by[v]) for v in values])
        out.append(
            f"{title}\n\n" + markdown_table(rows, ["regime"] + [str(v) for v in values])
        )
    bits = [r for r in data if r["knob"] == "bits"]
    values = sorted(
        {int(r["value"]) for r in bits if r["mode"] in ("ptq", "qat")}, reverse=True
    )
    rows = []
    for regime in sorted({r["regime"] for r in bits}):
        mine = [r for r in bits if r["regime"] == regime]
        fp32 = next(r for r in mine if r["mode"] == "fp32")
        for mode, name in (("ptq", "post-training"), ("qat", "QAT")):
            by = {int(r["value"]): r for r in mine if r["mode"] == mode}
            rows.append(
                [regime, name, _acc(fp32)]
                + [_acc(by[v]) if v in by else "-" for v in values]
            )
        extra = next(r for r in mine if r["mode"] == "extra")
        rows.append(
            [regime, "fp32, fine-tuned like QAT", _acc(extra)] + ["-"] * len(values)
        )
    header = ["regime", "recipe", "fp32"] + [f"{v} bits" for v in values]
    out.append("weight bits (64 tokens, width 128)\n\n" + markdown_table(rows, header))
    return "\n\n".join(out)


def control_table(root: Path) -> str:
    data = read_csv(root / "e1_controls.csv")
    rows = []
    for regime in sorted({r["regime"] for r in data}):
        for k in sorted({int(r["k"]) for r in data}):
            by = {
                r["selector"]: r
                for r in data
                if r["regime"] == regime and int(r["k"]) == k
            }
            if "all tokens" in by:
                rows.append([regime, str(k), _acc(by["all tokens"]), "same", "same"])
            else:
                rows.append(
                    [regime, str(k)]
                    + [_acc(by[s]) for s in ("learned", "saliency", "random")]
                )
    return markdown_table(
        rows, ["regime", "tokens", "learned scorer", "fixed saliency", "random"]
    )


def allocation_table(root: Path) -> str:
    data = [
        r
        for r in read_csv(root / "e2_allocation.csv")
        if r["definition"] == "balanced"
        and r["low_bit"] == "qat"
        and r["pick"] == "own"
    ]
    methods = ["joint", "best_order", "greedy", "uniform", "k>d>bits", "bits>d>k"]
    names = [
        "joint search",
        "best order",
        "greedy",
        "uniform",
        "tokens first",
        "bits first",
    ]
    rows = []
    for (regime, q), part in sorted(_group(data, "regime", "budget_q").items()):
        by = {r["method"]: r for r in part}
        joint = by["joint"]
        pick = joint["picks"].replace(";", ", ")
        rows.append(
            [regime, f"{float(q):.2f} ({float(joint['budget']):.3f})"]
            + [_acc(by[m]) for m in methods]
            + [pick]
        )
    header = ["regime", "budget quantile (cost)"] + names
    header += ["joint picks k/d/bits, by seed"]
    return markdown_table(rows, header)


def gap_table(root: Path) -> str:
    data = [
        r
        for r in read_csv(root / "e2_gaps.csv")
        if r["definition"] == "balanced"
        and r["low_bit"] == "qat"
        and r["pick"] == "own"
    ]
    comps = [
        "joint - best_order",
        "joint - greedy",
        "joint - uniform",
        "joint - k>d>bits",
    ]
    rows = []
    for (regime, q), part in sorted(_group(data, "regime", "budget_q").items()):
        by = {r["comparison"]: r for r in part}
        cells = [_gap(by[c]) for c in comps]
        rows.append([regime, f"{float(q):.2f}"] + cells)
    return markdown_table(rows, ["regime", "budget quantile"] + comps)


def sensitivity_table(root: Path) -> str:
    data = [
        r
        for r in read_csv(root / "e2_gaps.csv")
        if r["comparison"] == "joint - best_order"
    ]
    rows = []
    for regime in sorted({r["regime"] for r in data}):
        for definition, low_bit, pick_on in (
            ("balanced", "qat", "own"),
            ("balanced", "ptq", "own"),
            ("weights", "qat", "own"),
            ("memory", "qat", "own"),
            ("flops", "qat", "own"),
            ("balanced", "qat", "other"),
        ):
            part = {
                float(r["budget_q"]): r
                for r in data
                if r["regime"] == regime
                and r["definition"] == definition
                and r["low_bit"] == low_bit
                and r["pick"] == pick_on
            }
            name = f"{definition}, {low_bit}"
            if pick_on == "other":
                name += ", picked on the other seeds"
            cells = [_gap(part[q]) for q in sorted(part)]
            rows.append([regime, name] + cells)
    return markdown_table(rows, ["regime", "variant", "q=0.25", "q=0.50", "q=0.75"])


def trade_table(root: Path) -> str:
    rows = []
    for r in read_csv(root / "e2_trades.csv"):
        if r["definition"] != "balanced" or r["low_bit"] != "qat":
            continue
        n = int(r["n_pairs"])
        diff = _signed(float(r["mean_diff"])) if n else "-"
        share = f"{float(r['share_first_wins']):.2f}" if n else "-"
        rows.append([r["regime"], r["trade"], str(n), diff, share])
    return markdown_table(
        rows,
        [
            "regime",
            "trade at equal cost (+-5%)",
            "pairs",
            "mean accuracy difference",
            "share won by the first",
        ],
    )


def gain_table(root: Path) -> str:
    data = read_csv(root / "e3_gain.csv")
    rows = []
    for regime in sorted({r["regime"] for r in data}):
        cells = []
        for mode, bits in (("fp32", 32), ("ptq", 4), ("ptq", 3), ("ptq", 2)):
            part = [
                r
                for r in data
                if r["regime"] == regime
                and r["mode"] == mode
                and int(r["bits"]) == bits
            ]
            gains = [float(r["gain"]) for r in part]
            above = sum(float(r["ci_lo"]) > 0 for r in part)
            below = sum(float(r["ci_hi"]) < 0 for r in part)
            cells.append(
                f"{_signed(float(np.mean(gains)))} "
                f"({above} above 0, {below} below 0, of {len(part)})"
            )
        rows.append([regime] + cells)
    header = ["regime", "fp32", "4 bits", "3 bits", "2 bits"]
    return markdown_table(rows, header)


def split_table(root: Path) -> str:
    rows = [
        [
            r["regime"],
            f"{float(r['budget_q']):.2f}",
            f"{float(r['share_same_choice']):.2f}",
            r["ce_picks"].replace(";", ", "),
            r["kd_picks"].replace(";", ", "),
            f"{float(r['ce_test']):.3f}",
            f"{float(r['kd_test']):.3f}",
        ]
        for r in read_csv(root / "e3_split.csv")
    ]
    header = [
        "regime",
        "budget quantile",
        "seeds with the same pick",
        "cross-entropy picks k/d/bits, by seed",
        "distilled picks k/d/bits, by seed",
        "test accuracy (CE)",
        "test accuracy (KD)",
    ]
    return markdown_table(rows, header)


def latency_table(root: Path) -> str:
    rows = [
        [
            r["batch"],
            r["threads"],
            r["predictor"],
            f"{float(r['spearman']):.3f}",
            f"{float(r['r2']):.3f}",
        ]
        for r in read_csv(root / "e4_fit.csv")
    ]
    return markdown_table(
        rows, ["batch", "threads", "cost term", "Spearman", "R^2 of linear fit"]
    )


SECTIONS = {
    "cost": cost_table,
    "reference": reference_table,
    "knobs": knob_tables,
    "controls": control_table,
    "allocation": allocation_table,
    "gaps": gap_table,
    "sensitivity": sensitivity_table,
    "trades": trade_table,
    "gain": gain_table,
    "split": split_table,
    "latency": latency_table,
}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results"))
    parser.add_argument("sections", nargs="*", help=f"any of {', '.join(SECTIONS)}")
    args = parser.parse_args(argv)
    for name in args.sections or list(SECTIONS):
        print(f"## {name}\n")
        print(SECTIONS[name](args.root))
        print()
