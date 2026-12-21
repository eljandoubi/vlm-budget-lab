"""Reading and writing the raw results of one grid run."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .cost import FP32, Config


@dataclass
class Cell:
    """Rows of accuracies and packed test correctness of one regime, seed and recipe."""

    meta: dict
    rows: list[dict]
    correct: dict[str, np.ndarray]


def cell_prefix(root: Path, regime: str, seed: int, recipe: str) -> Path:
    return Path(root) / f"{regime}_s{seed}_{recipe}"


def array_key(selector: str, k: int, d: int, mode: str, bits: int) -> str:
    return f"{selector}__k{k}_d{d}_{mode}{bits}"


def save_cell(prefix: Path, meta: dict, rows: list[dict], correct: dict) -> None:
    """Write PREFIX.json and PREFIX.npz (correctness packed to bits)."""
    prefix.parent.mkdir(parents=True, exist_ok=True)
    payload = {"meta": meta, "rows": rows}
    prefix.with_suffix(".json").write_text(json.dumps(payload, indent=1) + "\n")
    packed = {key: np.packbits(v) for key, v in correct.items()}
    np.savez_compressed(prefix.with_suffix(".npz"), **packed)


def load_cell(prefix: Path) -> Cell:
    payload = json.loads(prefix.with_suffix(".json").read_text())
    n = payload["meta"]["n_test"]
    with np.load(prefix.with_suffix(".npz")) as z:
        correct = {k: np.unpackbits(z[k])[:n].astype(bool) for k in z.files}
    return Cell(payload["meta"], payload["rows"], correct)


def index_rows(cell: Cell) -> dict[tuple, dict]:
    """Rows keyed by (selector, k, d, mode, bits)."""
    return {(r["selector"], r["k"], r["d"], r["mode"], r["bits"]): r for r in cell.rows}


def mode_for(bits: int, low_bit: str = "qat") -> str:
    """fp32 at 32 bits; QAT up to 4 bits when asked for it; post-training otherwise."""
    if bits == FP32:
        return "fp32"
    return "qat" if low_bit == "qat" and bits <= 4 else "ptq"


def accuracy_table(cell: Cell, split: str = "test", low_bit: str = "qat"):
    """Accuracy of every learned-selector configuration of the cell."""
    wanted = {
        (r["k"], r["d"], r["bits"]): r[f"{split}_acc"]
        for r in cell.rows
        if r["selector"] == "learned" and r["mode"] == mode_for(r["bits"], low_bit)
    }
    return {Config(*key): acc for key, acc in wanted.items()}


def correct_vector(cell: Cell, cfg: Config, low_bit: str = "qat", selector="learned"):
    mode = mode_for(cfg.bits, low_bit)
    return cell.correct[array_key(selector, cfg.k, cfg.d, mode, cfg.bits)]
