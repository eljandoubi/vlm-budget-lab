"""Train the grid of models of one regime and seed and record every accuracy."""

from __future__ import annotations

import os
import platform
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from .cost import KS, WIDTHS
from .data import make_split
from .model import BudgetNet
from .quant import set_bits
from .results import Cell, array_key, cell_prefix, load_cell, save_cell
from .train import TrainSpec, correct, finetune_quantized, fit, predict

SELECTOR_CONTROLS = ("saliency", "random")


@dataclass(frozen=True)
class GridSpec:
    """Sizes of one grid run."""

    ks: tuple[int, ...] = KS
    widths: tuple[int, ...] = WIDTHS
    ptq_bits: tuple[int, ...] = (2, 3, 4, 6, 8)
    qat_bits: tuple[int, ...] = (2, 3, 4)
    n_train: int = 50000
    n_val: int = 2000
    n_test: int = 4000
    samples: int = 100000
    batch: int = 64
    lr: float = 3e-3
    lr_ref_width: int = 32
    kd_weight: float = 0.5
    kd_temperature: float = 1.0
    control_width: int = 64
    distil_widths: tuple[int, ...] = (32, 64)


QUICK = GridSpec(
    ks=(8, 64),
    widths=(16, 32),
    n_train=1500,
    n_val=300,
    n_test=500,
    samples=1500,
    batch=32,
    control_width=16,
    distil_widths=(16,),
)


def plan(recipe: str, spec: GridSpec) -> list[tuple[str, int, int]]:
    """(selector, k, width) of every model the recipe trains."""
    if recipe == "ce":
        return [("learned", k, d) for d in spec.widths for k in spec.ks]
    if recipe == "kd":
        return [("learned", k, d) for d in spec.distil_widths for k in spec.ks]
    if recipe == "control":
        small = [k for k in spec.ks if k < max(spec.ks)]
        return [(s, k, spec.control_width) for s in SELECTOR_CONTROLS for k in small]
    if recipe == "extra":
        return [("learned", max(spec.ks), max(spec.widths))]
    raise ValueError(f"unknown recipe {recipe!r}")


def train_spec(spec: GridSpec, recipe: str, width: int) -> TrainSpec:
    """Settings of one model; the learning rate scales with width to the power -1/2."""
    return TrainSpec(
        samples=spec.samples,
        batch=spec.batch,
        lr=spec.lr * (spec.lr_ref_width / width) ** 0.5,
        kd_weight=spec.kd_weight if recipe == "kd" else 0.0,
        temperature=spec.kd_temperature,
    )


def teacher_path(work_dir: Path, regime: str, seed: int) -> Path:
    return Path(work_dir) / f"teacher_{regime}_s{seed}.pt"


def run_cell(
    regime: str,
    seed: int,
    recipe: str,
    spec: GridSpec,
    out_dir: Path,
    work_dir: Path,
    log=print,
) -> Cell:
    """Train the recipe's models, evaluate fp32, PTQ and QAT, save after each model."""
    torch.set_num_threads(4)
    prefix = cell_prefix(out_dir, regime, seed, recipe)
    finished = prefix.with_suffix(".json").exists()
    prior = load_cell(prefix) if finished else None
    rows = prior.rows if prior else []
    arrays = prior.correct if prior else {}
    done = {(r["selector"], r["k"], r["d"]) for r in rows if r["mode"] == "fp32"}
    if prior and all(m in done for m in plan(recipe, spec)):
        return prior
    meta = {
        "regime": regime,
        "seed": seed,
        "recipe": recipe,
        "spec": asdict(spec),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "n_test": spec.n_test,
        "seconds": prior.meta.get("seconds", {}) if prior else {},
    }
    train = make_split(regime, seed, "train", spec.n_train)
    val = make_split(regime, seed, "val", spec.n_val)
    test = make_split(regime, seed, "test", spec.n_test)
    logits = None
    if recipe == "kd":
        teacher = BudgetNet(max(spec.widths), max(spec.ks))
        teacher.load_state_dict(torch.load(teacher_path(work_dir, regime, seed)))
        logits = predict(teacher.eval(), train)

    def record(model, selector, k, d, mode, bits):
        cv, ct = correct(model, val), correct(model, test)
        rows.append(
            dict(
                regime=regime,
                seed=seed,
                recipe=recipe,
                selector=selector,
                k=k,
                d=d,
                mode=mode,
                bits=bits,
                val_acc=cv.float().mean().item(),
                test_acc=ct.float().mean().item(),
            )
        )
        arrays[array_key(selector, k, d, mode, bits)] = ct.numpy()

    done = {(r["selector"], r["k"], r["d"]) for r in rows if r["mode"] == "fp32"}
    for selector, k, d in plan(recipe, spec):
        if (selector, k, d) in done:
            continue
        start = time.time()
        tspec = train_spec(spec, recipe, d)
        torch.manual_seed(10_000 * seed + 100 * k + d)
        model = BudgetNet(d, k, selector)
        if recipe == "extra":
            # control for QAT: the same extra examples as its fine-tune, no rounding
            model.load_state_dict(torch.load(teacher_path(work_dir, regime, seed)))
            model = finetune_quantized(model, train, tspec, None, seed)
        else:
            fit(model, train, tspec, seed, logits)
        record(model, selector, k, d, "fp32", 32)
        if recipe not in ("control", "extra"):
            for bits in spec.ptq_bits:
                set_bits(model, bits)
                record(model, selector, k, d, "ptq", bits)
            set_bits(model, None)
            for bits in spec.qat_bits:
                quantized = finetune_quantized(model, train, tspec, bits, seed, logits)
                record(quantized, selector, k, d, "qat", bits)
        if recipe == "ce" and (k, d) == (max(spec.ks), max(spec.widths)):
            work_dir.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), teacher_path(work_dir, regime, seed))
        meta["seconds"][f"{selector}_k{k}_d{d}"] = round(time.time() - start, 1)
        meta["load_average"] = os.getloadavg()[0]
        save_cell(prefix, meta, rows, arrays)
        fp32 = next(r for r in reversed(rows) if r["mode"] == "fp32")
        log(
            f"{regime} s{seed} {recipe} {selector} k={k} d={d} "
            f"fp32 val {fp32['val_acc']:.3f} test {fp32['test_acc']:.3f} "
            f"{time.time() - start:.0f}s"
        )
    return load_cell(prefix)
