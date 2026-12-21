import numpy as np

from vlm_budget import scene as sc


def hand_scene():
    """Red square top-left, green disc (largest) top-right, blue cross bottom-left."""
    return sc.make_scene([(0, 0, 8, 8, 3), (1, 1, 24, 8, 4), (2, 2, 8, 24, 3)])


def test_answers_on_a_hand_made_scene():
    s = hand_scene()
    assert sc.answer_question(s, sc.COLOUR_OF_SHAPE, 1) == 1
    assert sc.answer_question(s, sc.SHAPE_OF_COLOUR, 2) == sc.SHAPE_A + 2
    assert sc.answer_question(s, sc.COUNT_SHAPE, 0) == sc.COUNT_A + 1
    assert sc.answer_question(s, sc.COUNT_COLOUR, 3) == sc.COUNT_A
    assert sc.answer_question(s, sc.EXISTS, 0, 0) == sc.YES
    assert sc.answer_question(s, sc.EXISTS, 0, 1) == sc.NO
    assert sc.answer_question(s, sc.SIDE_OF_COLOUR, 1) == sc.RIGHT
    assert sc.answer_question(s, sc.LEVEL_OF_COLOUR, 2) == sc.BOTTOM
    assert sc.answer_question(s, sc.LEVEL_OF_COLOUR, 0) == sc.TOP
    assert sc.answer_question(s, sc.LARGEST_COLOUR) == 1


def test_questions_without_a_defined_answer_are_not_offered():
    s = sc.make_scene([(0, 0, 8, 8, 3), (0, 1, 24, 8, 3)])
    assert sc.answer_question(s, sc.COLOUR_OF_SHAPE, 0) is None
    assert sc.answer_question(s, sc.LARGEST_COLOUR) is None
    assert sc.answer_question(s, sc.COUNT_SHAPE, 0) == sc.COUNT_A + 2
    assert sc.answer_question(s, sc.COUNT_COLOUR, 0) == sc.COUNT_A + 1


def test_left_and_right_split_at_the_middle_column():
    left = sc.make_scene([(0, 0, 15, 8, 3), (1, 1, 24, 24, 3)])
    right = sc.make_scene([(0, 0, 16, 8, 3), (1, 1, 24, 24, 3)])
    assert sc.answer_question(left, sc.SIDE_OF_COLOUR, 0) == sc.LEFT
    assert sc.answer_question(right, sc.SIDE_OF_COLOUR, 0) == sc.RIGHT


def test_question_encoding():
    assert sc.encode_question(sc.EXISTS, 2, 1) == [5, 11, 14]
    assert sc.encode_question(sc.LARGEST_COLOUR) == [8, 0, 0]
    assert sc.encode_question(sc.COUNT_SHAPE, 2) == [3, 15, 0]
    assert max(sc.encode_question(sc.EXISTS, 3, 2)) < sc.VOCAB


def test_sampled_scenes_keep_objects_apart_and_inside_their_quadrant():
    rng = np.random.default_rng(0)
    s = sc.sample_scenes(400, sc.REGIMES["R1"], rng)
    present = s.shape >= 0
    assert set(present.sum(axis=1)) == {2, 3, 4}
    left, right = s.cx - s.r, s.cx + s.r
    top, bottom = s.cy - s.r, s.cy + s.r
    assert ((left // sc.CELL == right // sc.CELL) | ~present).all()
    assert ((top // sc.CELL == bottom // sc.CELL) | ~present).all()
    quadrant = (s.cy // sc.CELL) * 2 + s.cx // sc.CELL
    for row, used in zip(quadrant, present, strict=True):
        assert len(set(row[used])) == used.sum()


def test_shape_pixel_counts():
    one = np.array([0, 1, 2, -1])
    centre = np.full(4, 10)
    masks = sc.shape_mask(one, centre, centre, np.full(4, 3))
    assert masks.sum(axis=(1, 2)).tolist() == [49, 40, 33, 0]


def test_render_without_noise_gives_palette_colours():
    clean = sc.Regime("clean", (3,), 0.0, (0, 0))
    img = sc.render(hand_scene(), clean, np.random.default_rng(0))
    assert img.shape == (1, 3, sc.SIZE, sc.SIZE) and img.dtype == np.uint8
    assert img[0, :, 8, 8].tolist() == [255, 0, 0]
    assert img[0, :, 8, 28].tolist() == [0, 255, 0]
    assert img[0, :, 8, 24].tolist() == [64, 64, 64]
    assert img[0, :, 24, 8].tolist() == [0, 0, 255]
    assert img[0, :, 0, 31].tolist() == [64, 64, 64]


def test_clutter_blocks_are_bright_and_bounded():
    cluttered = sc.Regime("c", (3,), 0.0, (12, 20))
    img = sc.render(sc.make_scene([]), cluttered, np.random.default_rng(1))
    lit = (img != 64).any(axis=1)
    assert lit.any() and lit.sum() <= 20 * 16
    assert (img[0].max(axis=0)[lit[0]] >= round(0.6 * 255)).all()


def test_sampled_questions_match_the_scene_answers():
    rng = np.random.default_rng(3)
    s = sc.sample_scenes(60, sc.REGIMES["R2"], rng)
    qtok, answer, qtype = sc.sample_questions(s, rng)
    for i in range(len(s)):
        defined = {q[3] for q in sc.questions_of_scene(*s.lists(i)) if q[0] == qtype[i]}
        assert answer[i] in defined
        assert qtok[i, 0] == 1 + qtype[i]
        assert 0 <= answer[i] < sc.N_ANSWERS
