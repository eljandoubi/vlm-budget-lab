"""Training, evaluation, distillation and quantization-aware fine-tuning."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, replace

import torch
import torch.nn.functional as F

from .data import Split, patch_saliency, patchify
from .model import BudgetNet
from .quant import set_bits

QAT_FRACTION = 0.25
QAT_LR_SCALE = 0.3


@dataclass(frozen=True)
class TrainSpec:
    """Optimiser settings; `samples` counts the training examples seen in total."""

    samples: int
    batch: int = 128
    lr: float = 2e-3
    weight_decay: float = 0.01
    warmup: int = 100
    kd_weight: float = 0.0
    temperature: float = 2.0


def external_scores(model: BudgetNet, patches: torch.Tensor, gen: torch.Generator):
    """Scores for the control selectors; None for the learned scorer."""
    if model.selector == "saliency":
        return patch_saliency(patches)
    if model.selector == "random":
        return torch.rand(patches.shape[:2], generator=gen)
    return None


def fit(
    model: BudgetNet,
    train: Split,
    spec: TrainSpec,
    seed: int,
    teacher_logits: torch.Tensor | None = None,
) -> BudgetNet:
    """Train in place with cosine decay, plus a KD term if teacher logits are given."""
    gen = torch.Generator().manual_seed(seed)
    steps = max(1, spec.samples // spec.batch)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=spec.lr,
        betas=(0.9, 0.98),
        weight_decay=spec.weight_decay,
    )
    order = torch.empty(0, dtype=torch.long)
    model.train()
    for step in range(steps):
        if len(order) < spec.batch:
            order = torch.randperm(len(train), generator=gen)
        idx, order = order[: spec.batch], order[spec.batch :]
        progress = step / steps
        cosine = 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * progress))
        for group in opt.param_groups:
            group["lr"] = spec.lr * min(1.0, (step + 1) / spec.warmup) * cosine
        patches = patchify(train.images[idx])
        logits = model(patches, train.qtok[idx], external_scores(model, patches, gen))
        loss = F.cross_entropy(logits, train.answer[idx])
        if teacher_logits is not None:
            t = spec.temperature
            soft = F.kl_div(
                F.log_softmax(logits / t, dim=-1),
                F.softmax(teacher_logits[idx] / t, dim=-1),
                reduction="batchmean",
            )
            loss = (1 - spec.kd_weight) * loss + spec.kd_weight * t * t * soft
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return model.eval()


@torch.no_grad()
def predict(model: BudgetNet, data: Split, batch: int = 1000) -> torch.Tensor:
    """Logits (N, classes); random-patch controls use a fixed generator."""
    model.eval()
    gen = torch.Generator().manual_seed(0)
    out = []
    for start in range(0, len(data), batch):
        part = slice(start, start + batch)
        patches = patchify(data.images[part])
        scores = external_scores(model, patches, gen)
        out.append(model(patches, data.qtok[part], scores))
    return torch.cat(out)


def correct(model: BudgetNet, data: Split) -> torch.Tensor:
    """Boolean vector: is each example answered correctly."""
    return predict(model, data).argmax(dim=-1) == data.answer


def finetune_quantized(
    model: BudgetNet,
    train: Split,
    spec: TrainSpec,
    bits: int | None,
    seed: int,
    teacher_logits: torch.Tensor | None = None,
) -> BudgetNet:
    """Copy the model, round it to `bits` (no rounding if None) and fine-tune it."""
    student = copy.deepcopy(model)
    set_bits(student, bits)
    short = replace(
        spec,
        samples=int(spec.samples * QAT_FRACTION),
        lr=spec.lr * QAT_LR_SCALE,
        warmup=20,
    )
    return fit(student, train, short, seed, teacher_logits)
