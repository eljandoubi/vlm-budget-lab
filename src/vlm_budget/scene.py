"""Synthetic scenes: objects, rendering, questions and their exact answers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SIZE = 32
CELL = SIZE // 2
MAX_OBJECTS = 4

COLOURS = ("red", "green", "blue", "yellow")
SHAPES = ("square", "ring", "cross")
PALETTE = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0]], dtype=np.float32)
BACKGROUND = 0.25
CLUTTER_SIDES = (2, 4)
CLUTTER_LEVEL = (0.6, 1.0)

QTYPES = (
    "colour_of_shape",
    "shape_of_colour",
    "count_shape",
    "count_colour",
    "exists",
    "side_of_colour",
    "level_of_colour",
    "largest_colour",
)
(
    COLOUR_OF_SHAPE,
    SHAPE_OF_COLOUR,
    COUNT_SHAPE,
    COUNT_COLOUR,
    EXISTS,
    SIDE_OF_COLOUR,
    LEVEL_OF_COLOUR,
    LARGEST_COLOUR,
) = range(len(QTYPES))

ANSWERS = (
    *COLOURS,
    *SHAPES,
    "0",
    "1",
    "2",
    "3",
    "4",
    "no",
    "yes",
    "left",
    "right",
    "top",
    "bottom",
)
N_ANSWERS = len(ANSWERS)
SHAPE_A, COUNT_A, NO, YES, LEFT, RIGHT, TOP, BOTTOM = 4, 7, 12, 13, 14, 15, 16, 17
ANSWER_SET_SIZE = (4, 3, 5, 5, 2, 2, 2, 4)

PAD = 0
VOCAB = 16
Q_LEN = 3
ARG_KINDS = {
    COLOUR_OF_SHAPE: ("shape",),
    SHAPE_OF_COLOUR: ("colour",),
    COUNT_SHAPE: ("shape",),
    COUNT_COLOUR: ("colour",),
    EXISTS: ("colour", "shape"),
    SIDE_OF_COLOUR: ("colour",),
    LEVEL_OF_COLOUR: ("colour",),
    LARGEST_COLOUR: (),
}
TOKEN_BASE = {"colour": 1 + len(QTYPES), "shape": 1 + len(QTYPES) + len(COLOURS)}
TEMPLATES = {
    COLOUR_OF_SHAPE: "what colour is the {}?",
    SHAPE_OF_COLOUR: "what shape is the {} object?",
    COUNT_SHAPE: "how many {}s are there?",
    COUNT_COLOUR: "how many {} objects are there?",
    EXISTS: "is there a {} {}?",
    SIDE_OF_COLOUR: "is the {} object on the left or on the right?",
    LEVEL_OF_COLOUR: "is the {} object at the top or at the bottom?",
    LARGEST_COLOUR: "what colour is the largest object?",
}


@dataclass(frozen=True)
class Regime:
    name: str
    radii: tuple[int, ...]
    noise: float
    clutter: tuple[int, int]


REGIMES = {
    "R1": Regime("R1", radii=(5, 6, 7), noise=0.04, clutter=(0, 0)),
    "R2": Regime("R2", radii=(3, 4), noise=0.04, clutter=(0, 0)),
    "R3": Regime("R3", radii=(3, 4), noise=0.12, clutter=(12, 20)),
}


@dataclass
class Scenes:
    """Objects of N scenes; absent objects have shape -1."""

    shape: np.ndarray
    colour: np.ndarray
    cx: np.ndarray
    cy: np.ndarray
    r: np.ndarray

    def __len__(self) -> int:
        return len(self.shape)

    def lists(self, i: int) -> tuple[list[int], ...]:
        return tuple(
            getattr(self, f)[i].tolist() for f in ("shape", "colour", "cx", "cy", "r")
        )


def make_scene(objects: list[tuple[int, int, int, int, int]]) -> Scenes:
    """One scene from (shape, colour, cx, cy, r) tuples, at most four."""
    pad = MAX_OBJECTS - len(objects)
    rows = list(objects) + [(-1, -1, 0, 0, 0)] * pad
    cols = np.array(rows, dtype=np.int64).T
    return Scenes(*(c[None] for c in cols))


def sample_scenes(n: int, regime: Regime, rng: np.random.Generator) -> Scenes:
    """Draw n scenes: 2 to 4 objects, each in its own quadrant."""
    count = rng.integers(2, MAX_OBJECTS + 1, size=n)
    present = np.arange(MAX_OBJECTS)[None, :] < count[:, None]
    quadrant = np.argsort(rng.random((n, MAX_OBJECTS)), axis=1)
    r = rng.choice(np.array(regime.radii), size=(n, MAX_OBJECTS))
    centres = []
    for offset in (quadrant % 2, quadrant // 2):
        lo = offset * CELL + r
        hi = offset * CELL + CELL - 1 - r
        centres.append(lo + (rng.random((n, MAX_OBJECTS)) * (hi - lo + 1)).astype(int))
    shape = np.where(present, rng.integers(0, len(SHAPES), (n, MAX_OBJECTS)), -1)
    colour = np.where(present, rng.integers(0, len(COLOURS), (n, MAX_OBJECTS)), -1)
    return Scenes(shape, colour, centres[0], centres[1], np.where(present, r, 0))


def shape_mask(shape, cx, cy, r) -> np.ndarray:
    """Boolean (N, SIZE, SIZE) mask of one object per scene; empty when shape < 0."""
    grid = np.arange(SIZE)
    dx = np.abs(grid[None, None, :] - cx[:, None, None])
    dy = np.abs(grid[None, :, None] - cy[:, None, None])
    rad = r[:, None, None]
    square = (dx <= rad) & (dy <= rad)
    ring = square & ~((dx <= rad - 2) & (dy <= rad - 2))
    cross = square & ((dx <= 1) | (dy <= 1))
    which = shape[:, None, None]
    return np.select([which == 0, which == 1, which == 2], [square, ring, cross], False)


def render(scenes: Scenes, regime: Regime, rng: np.random.Generator) -> np.ndarray:
    """Images (N, 3, SIZE, SIZE) uint8: background, clutter, objects, pixel noise."""
    n = len(scenes)
    img = np.full((n, 3, SIZE, SIZE), BACKGROUND, dtype=np.float32)
    lo, hi = regime.clutter
    if hi > 0:
        blocks = rng.integers(lo, hi + 1, size=n)
        grid = np.arange(SIZE)
        for j in range(hi):
            side = rng.integers(CLUTTER_SIDES[0], CLUTTER_SIDES[1] + 1, size=n)
            x0 = (rng.random(n) * (SIZE - side + 1)).astype(int)
            y0 = (rng.random(n) * (SIZE - side + 1)).astype(int)
            xs = (grid[None, :] >= x0[:, None]) & (grid[None, :] < (x0 + side)[:, None])
            ys = (grid[None, :] >= y0[:, None]) & (grid[None, :] < (y0 + side)[:, None])
            mask = ys[:, :, None] & xs[:, None, :] & (j < blocks)[:, None, None]
            colour = PALETTE[rng.integers(0, len(COLOURS), size=n)]
            level = rng.uniform(*CLUTTER_LEVEL, size=n).astype(np.float32)
            img = np.where(
                mask[:, None], (colour * level[:, None])[:, :, None, None], img
            )
    for j in range(MAX_OBJECTS):
        mask = shape_mask(
            scenes.shape[:, j], scenes.cx[:, j], scenes.cy[:, j], scenes.r[:, j]
        )
        colour = PALETTE[np.maximum(scenes.colour[:, j], 0)]
        img = np.where(mask[:, None], colour[:, :, None, None], img)
    img = img + regime.noise * rng.standard_normal(img.shape).astype(np.float32)
    return np.clip(np.rint(img * 255), 0, 255).astype(np.uint8)


def questions_of_scene(shape, colour, cx, cy, r) -> list[tuple[int, int, int, int]]:
    """All defined questions of one scene as (qtype, arg1, arg2, answer)."""
    objs = [
        (shape[j], colour[j], cx[j], cy[j], r[j])
        for j in range(len(shape))
        if shape[j] >= 0
    ]
    out = []
    for s in range(len(SHAPES)):
        hit = [o for o in objs if o[0] == s]
        out.append((COUNT_SHAPE, s, -1, COUNT_A + len(hit)))
        if len(hit) == 1:
            out.append((COLOUR_OF_SHAPE, s, -1, hit[0][1]))
    for c in range(len(COLOURS)):
        hit = [o for o in objs if o[1] == c]
        out.append((COUNT_COLOUR, c, -1, COUNT_A + len(hit)))
        if len(hit) == 1:
            out.append((SHAPE_OF_COLOUR, c, -1, SHAPE_A + hit[0][0]))
            out.append((SIDE_OF_COLOUR, c, -1, LEFT if hit[0][2] < CELL else RIGHT))
            out.append((LEVEL_OF_COLOUR, c, -1, TOP if hit[0][3] < CELL else BOTTOM))
        for s in range(len(SHAPES)):
            found = any(o[0] == s and o[1] == c for o in objs)
            out.append((EXISTS, c, s, YES if found else NO))
    sizes = sorted((o[4] for o in objs), reverse=True)
    if len(sizes) > 1 and sizes[0] > sizes[1]:
        out.append((LARGEST_COLOUR, -1, -1, max(objs, key=lambda o: o[4])[1]))
    return out


def answer_question(scene: Scenes, qtype: int, arg1: int = -1, arg2: int = -1):
    """Answer of one question on the first scene, or None if it is not defined."""
    for t, a1, a2, answer in questions_of_scene(*scene.lists(0)):
        if (t, a1, a2) == (qtype, arg1, arg2):
            return answer
    return None


def encode_question(qtype: int, arg1: int = -1, arg2: int = -1) -> list[int]:
    """Token ids of a question: type, then one token per argument, then padding."""
    tokens = [1 + qtype]
    for kind, arg in zip(ARG_KINDS[qtype], (arg1, arg2), strict=False):
        tokens.append(TOKEN_BASE[kind] + arg)
    return tokens + [PAD] * (Q_LEN - len(tokens))


def decode_question(tokens) -> tuple[int, int, int]:
    """Inverse of encode_question: (qtype, arg1, arg2), -1 for an unused argument."""
    qtype = int(tokens[0]) - 1
    args = [-1, -1]
    for i, kind in enumerate(ARG_KINDS[qtype]):
        args[i] = int(tokens[1 + i]) - TOKEN_BASE[kind]
    return qtype, args[0], args[1]


def question_text(tokens) -> str:
    """The question in words."""
    qtype, a1, a2 = decode_question(tokens)
    names = {"colour": COLOURS, "shape": SHAPES}
    args = [names[k][a] for k, a in zip(ARG_KINDS[qtype], (a1, a2), strict=False)]
    return TEMPLATES[qtype].format(*args)


def sample_questions(scenes: Scenes, rng: np.random.Generator):
    """One question per scene: tokens (N, Q_LEN), answers (N,), types (N,)."""
    n = len(scenes)
    qtok = np.zeros((n, Q_LEN), dtype=np.int64)
    answer = np.zeros(n, dtype=np.int64)
    qtype = np.zeros(n, dtype=np.int64)
    for i in range(n):
        by_type: dict[int, list] = {}
        for q in questions_of_scene(*scenes.lists(i)):
            by_type.setdefault(q[0], []).append(q)
        kinds = sorted(by_type)
        pool = by_type[kinds[rng.integers(len(kinds))]]
        if pool[0][0] == EXISTS:
            want = YES if rng.random() < 0.5 else NO
            pool = [q for q in pool if q[3] == want] or pool
        t, a1, a2, a = pool[rng.integers(len(pool))]
        qtok[i] = encode_question(t, a1, a2)
        answer[i], qtype[i] = a, t
    return qtok, answer, qtype
