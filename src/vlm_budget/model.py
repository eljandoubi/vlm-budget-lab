"""Small vision-language transformer with a question-conditioned token budget."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from .data import N_PATCHES, PATCH_DIM
from .quant import QLinear
from .scene import N_ANSWERS, PAD, Q_LEN, VOCAB

SELECTORS = ("learned", "saliency", "random")  # the last two get scores from the caller


@dataclass(frozen=True)
class Geometry:
    """Fixed sizes shared by the model and the cost formulas."""

    depth: int = 2
    heads: int = 4
    mlp_ratio: int = 2
    score_dim: int = 16
    n_patches: int = N_PATCHES
    patch_dim: int = PATCH_DIM
    q_len: int = Q_LEN
    vocab: int = VOCAB
    n_classes: int = N_ANSWERS


GEOMETRY = Geometry()


class Block(nn.Module):
    """Pre-norm transformer block: self-attention and a two-layer MLP."""

    def __init__(self, width: int, heads: int, ratio: int) -> None:
        super().__init__()
        self.heads = heads
        self.ln1 = nn.LayerNorm(width)
        self.qkv = QLinear(width, 3 * width)
        self.proj = QLinear(width, width)
        self.ln2 = nn.LayerNorm(width)
        self.fc1 = QLinear(width, ratio * width)
        self.fc2 = QLinear(ratio * width, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, w = x.shape
        qkv = self.qkv(self.ln1(x)).view(b, t, 3, self.heads, w // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        att = F.scaled_dot_product_attention(q, k, v)
        x = x + self.proj(att.transpose(1, 2).reshape(b, t, w))
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))


class BudgetNet(nn.Module):
    """Transformer over the question tokens and the `keep` best visual tokens."""

    def __init__(
        self,
        width: int,
        keep: int,
        selector: str = "learned",
        geometry: Geometry = GEOMETRY,
    ) -> None:
        super().__init__()
        g = geometry
        if not 1 <= keep <= g.n_patches:
            raise ValueError(f"keep must be in 1..{g.n_patches}, got {keep}")
        if selector not in SELECTORS:
            raise ValueError(f"unknown selector {selector!r}")
        self.keep, self.selector, self.noise = keep, selector, 0.0
        self.scored = keep < g.n_patches and selector == "learned"
        self.embed = QLinear(g.patch_dim, width)
        self.pos = nn.Parameter(torch.randn(g.n_patches, width) * 0.1)
        self.tok = nn.Embedding(g.vocab, width)
        self.qpos = nn.Parameter(torch.randn(g.q_len, width) * 0.1)
        self.cls = nn.Parameter(torch.zeros(1, 1, width))
        if self.scored:
            self.key = QLinear(width, g.score_dim)
            self.query = QLinear(width, g.score_dim)
        self.blocks = nn.ModuleList(
            Block(width, g.heads, g.mlp_ratio) for _ in range(g.depth)
        )
        self.norm = nn.LayerNorm(width)
        self.head = QLinear(width, g.n_classes)
        nn.init.normal_(self.tok.weight, std=0.5)

    def embed_inputs(self, patches: torch.Tensor, qtok: torch.Tensor):
        """Visual tokens (B, P, width) and question tokens (B, Q, width)."""
        return self.embed(patches) + self.pos, self.tok(qtok) + self.qpos

    def learned_scores(self, x, q, qtok) -> torch.Tensor:
        valid = (qtok != PAD).unsqueeze(-1).to(q.dtype)
        summary = (q * valid).sum(1) / valid.sum(1).clamp_min(1)
        dot = (self.key(x) * self.query(summary).unsqueeze(1)).sum(-1)
        return dot / math.sqrt(self.key.out_features)

    def kept_indices(self, x, q, qtok, external_score=None):
        """Indices (B, keep) of the kept patches and the scores they come from."""
        if self.scored:
            score = self.learned_scores(x, q, qtok)
        elif external_score is None:
            raise ValueError("this model needs external_score to pick patches")
        else:
            score = external_score
        noisy = score
        if self.scored and self.training and self.noise > 0:
            u = torch.rand_like(score).clamp(1e-6, 1 - 1e-6)
            noisy = score - self.noise * torch.log(-torch.log(u))
        return noisy.topk(self.keep, dim=1).indices, score

    def forward(self, patches, qtok, external_score=None) -> torch.Tensor:
        x, q = self.embed_inputs(patches, qtok)
        if self.keep < x.shape[1]:
            idx, score = self.kept_indices(x, q, qtok, external_score)
            x = x.gather(1, idx.unsqueeze(-1).expand(-1, -1, x.shape[-1]))
            if self.scored:
                gate = torch.sigmoid(score).gather(1, idx)
                x = x * (1 + gate - gate.detach()).unsqueeze(-1)
        seq = torch.cat([self.cls.expand(x.shape[0], -1, -1), q, x], dim=1)
        for block in self.blocks:
            seq = block(seq)
        return self.head(self.norm(seq[:, 0]))


def n_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
