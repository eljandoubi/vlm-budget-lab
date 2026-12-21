"""Dataset splits, patch extraction and reference accuracies."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .scene import (
    ANSWER_SET_SIZE,
    N_ANSWERS,
    REGIMES,
    SIZE,
    render,
    sample_questions,
    sample_scenes,
)

PATCH = 4
GRID = SIZE // PATCH
N_PATCHES = GRID * GRID
PATCH_DIM = 3 * PATCH * PATCH
SPLIT_IDS = {"train": 0, "val": 1, "test": 2}
CHUNK = 2048


@dataclass
class Split:
    """Images (N, 3, 32, 32) uint8 with question tokens, answers and question types."""

    images: torch.Tensor
    qtok: torch.Tensor
    answer: torch.Tensor
    qtype: torch.Tensor

    def __len__(self) -> int:
        return len(self.answer)


def make_split(regime: str, seed: int, split: str, n: int) -> Split:
    """Generate n samples of a regime; seed and split name fix the stream."""
    rng = np.random.default_rng([seed, list(REGIMES).index(regime), SPLIT_IDS[split]])
    cfg = REGIMES[regime]
    parts = []
    for start in range(0, n, CHUNK):
        scenes = sample_scenes(min(CHUNK, n - start), cfg, rng)
        qtok, answer, qtype = sample_questions(scenes, rng)
        parts.append((render(scenes, cfg, rng), qtok, answer, qtype))
    arrays = [np.concatenate(x) for x in zip(*parts, strict=True)]
    return Split(*(torch.from_numpy(a) for a in arrays))


def patchify(images: torch.Tensor) -> torch.Tensor:
    """(B, 3, 32, 32) uint8 to (B, 64, 48) floats in [0, 1], pixels ordered c, i, j."""
    x = images.float() / 255
    b = x.shape[0]
    x = x.reshape(b, 3, GRID, PATCH, GRID, PATCH).permute(0, 2, 4, 1, 3, 5)
    return x.reshape(b, N_PATCHES, PATCH_DIM)


def patch_saliency(patches: torch.Tensor) -> torch.Tensor:
    """Mean absolute deviation of each patch from the median colour of its image."""
    b, p, _ = patches.shape
    pix = patches.reshape(b, p, 3, PATCH * PATCH)
    background = pix.permute(0, 2, 1, 3).reshape(b, 3, -1).median(dim=-1).values
    return (pix - background[:, None, :, None]).abs().mean(dim=(2, 3))


def normalised_saliency(patches: torch.Tensor) -> torch.Tensor:
    """Patch saliency divided by the largest one of its image, so each row ends at 1."""
    s = patch_saliency(patches)
    return s / s.amax(dim=1, keepdim=True).clamp_min(1e-6)


def chance_accuracy(qtype: torch.Tensor) -> float:
    """Accuracy of a uniform guess inside the answer set of each question type."""
    sizes = np.array(ANSWER_SET_SIZE)[qtype.numpy()]
    return float(np.mean(1.0 / sizes))


def question_only_accuracy(train: Split, test: Split) -> float:
    """Accuracy of the best constant answer per question string, fitted on train."""

    def key(q: torch.Tensor) -> np.ndarray:
        return ((q[:, 0] * 32 + q[:, 1]) * 32 + q[:, 2]).numpy()

    k_train, k_test = key(train.qtok), key(test.qtok)
    best = {
        k: int(
            np.bincount(
                train.answer.numpy()[k_train == k], minlength=N_ANSWERS
            ).argmax()
        )
        for k in np.unique(k_train)
    }
    pred = np.array([best.get(k, 0) for k in k_test])
    return float((pred == test.answer.numpy()).mean())
