"""Fake quantization of linear weights: symmetric, per output channel."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def fake_quantize(w: torch.Tensor, bits: int) -> torch.Tensor:
    """Round each row of w to 2**bits - 1 symmetric levels, scaled by its maximum."""
    qmax = 2 ** (bits - 1) - 1
    scale = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / qmax
    return torch.round(w / scale).clamp(-qmax, qmax) * scale


def fake_quantize_ste(w: torch.Tensor, bits: int) -> torch.Tensor:
    """Quantized values forward, identity gradient to the full-precision w."""
    return w + (fake_quantize(w, bits) - w).detach()


class QLinear(nn.Linear):
    """Linear layer that uses fake-quantized weights while `bits` is set."""

    bits: int | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = (
            self.weight
            if self.bits is None
            else fake_quantize_ste(self.weight, self.bits)
        )
        return F.linear(x, w, self.bias)


def set_bits(model: nn.Module, bits: int | None) -> None:
    """Quantize every QLinear of the model to `bits`, or restore fp32 with None."""
    for m in model.modules():
        if isinstance(m, QLinear):
            m.bits = bits
