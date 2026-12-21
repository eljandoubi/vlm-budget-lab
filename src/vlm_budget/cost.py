"""Analytic cost of a configuration: weight bytes, activation bytes and FLOPs."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

from .model import GEOMETRY, Geometry

FP32 = 32
KS = (8, 16, 32, 64)
WIDTHS = (32, 64, 128)
BITS = (2, 3, 4, 6, 8, FP32)
COST_DEFINITIONS = {
    "balanced": (1.0, 1.0, 1.0),
    "weights": (1.0, 0.0, 0.0),
    "memory": (1.0, 1.0, 0.0),
    "flops": (0.0, 0.0, 1.0),
}


@dataclass(frozen=True)
class Config:
    """Visual tokens kept, model width, weight bits (32 means fp32)."""

    k: int
    d: int
    bits: int


@dataclass(frozen=True)
class Cost:
    weight_bytes: float
    activation_bytes: float
    flops: float


def linear_shapes(cfg: Config, g: Geometry = GEOMETRY, scored: bool = True):
    """(out, in) of every quantizable weight matrix of the model."""
    d, m = cfg.d, g.mlp_ratio * cfg.d
    shapes = [(d, g.patch_dim)]
    if scored and cfg.k < g.n_patches:
        shapes += [(g.score_dim, d)] * 2
    shapes += [(3 * d, d), (d, d), (m, d), (d, m)] * g.depth
    return shapes + [(g.n_classes, d)]


def weight_bytes(cfg: Config, g: Geometry = GEOMETRY, scored: bool = True) -> float:
    """Bits/8 per matrix weight, 4-byte row scales below fp32, fp32 for the rest."""
    shapes = linear_shapes(cfg, g, scored)
    outputs = sum(o for o, _ in shapes)
    matrix = sum(o * i for o, i in shapes) * cfg.bits / 8
    scales = 4 * outputs if cfg.bits < FP32 else 0
    embeddings = (g.n_patches + g.vocab + g.q_len + 1) * cfg.d
    norms = 2 * cfg.d * (2 * g.depth + 1)
    prior = 4 if scored and cfg.k < g.n_patches else 0
    return matrix + scales + 4 * outputs + 4 * (embeddings + norms) + prior


def activation_bytes(cfg: Config, g: Geometry = GEOMETRY, scored: bool = True) -> float:
    """4 bytes per element written by one forward pass on one sample."""
    d, m = cfg.d, g.mlp_ratio * cfg.d
    t = cfg.k + g.q_len + 1
    elems = (g.n_patches + g.q_len) * d
    if scored and cfg.k < g.n_patches:
        elems += (g.n_patches + 1) * g.score_dim + g.n_patches
    elems += g.depth * (8 * t * d + t * m + g.heads * t * t)
    return 4.0 * (elems + d + g.n_classes)


def flops(cfg: Config, g: Geometry = GEOMETRY, scored: bool = True) -> float:
    """Twice the multiply-accumulates of one forward pass on one sample."""
    d, m = cfg.d, g.mlp_ratio * cfg.d
    t = cfg.k + g.q_len + 1
    macs = g.n_patches * g.patch_dim * d
    if scored and cfg.k < g.n_patches:
        macs += (g.n_patches + 1) * d * g.score_dim + g.n_patches * g.score_dim
    macs += g.depth * (t * (4 * d * d + 2 * d * m) + 2 * t * t * d)
    return 2.0 * (macs + d * g.n_classes)


def cost(cfg: Config, g: Geometry = GEOMETRY, scored: bool = True) -> Cost:
    return Cost(
        weight_bytes(cfg, g, scored),
        activation_bytes(cfg, g, scored),
        flops(cfg, g, scored),
    )


def reference_cost(g: Geometry = GEOMETRY) -> Cost:
    """Cost of the largest configuration of the grid: all tokens, widest, fp32."""
    return cost(Config(max(KS), max(WIDTHS), FP32), g)


def scalar_cost(c: Cost, ref: Cost, weights=COST_DEFINITIONS["balanced"]) -> float:
    """Weighted mean of weight, activation and FLOP cost relative to the reference."""
    parts = (
        c.weight_bytes / ref.weight_bytes,
        c.activation_bytes / ref.activation_bytes,
        c.flops / ref.flops,
    )
    return sum(w * p for w, p in zip(weights, parts, strict=True)) / sum(weights)


def grid_configs() -> list[Config]:
    return [Config(k, d, b) for k, d, b in product(KS, WIDTHS, BITS)]


def grid_costs(
    definition: str = "balanced",
    g: Geometry = GEOMETRY,
    configs: list[Config] | None = None,
) -> dict[Config, float]:
    """Scalar cost of each configuration, relative to the largest one of the list."""
    configs = configs or grid_configs()
    top = Config(max(c.k for c in configs), max(c.d for c in configs), FP32)
    ref = cost(top, g)
    weights = COST_DEFINITIONS[definition]
    return {c: scalar_cost(cost(c, g), ref, weights) for c in configs}


def grid_rows() -> list[dict]:
    """Cost terms and balanced scalar cost of every grid configuration."""
    scalar = grid_costs()
    rows = []
    for cfg in grid_configs():
        c = cost(cfg)
        rows.append(
            dict(
                k=cfg.k,
                d=cfg.d,
                bits=cfg.bits,
                weight_bytes=round(c.weight_bytes),
                activation_bytes=round(c.activation_bytes),
                flops=round(c.flops),
                scalar_cost=scalar[cfg],
            )
        )
    return rows
