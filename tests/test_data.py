import torch

from vlm_budget import data
from vlm_budget.scene import ANSWER_SET_SIZE, N_ANSWERS


def test_splits_are_deterministic_and_disjoint_streams():
    a = data.make_split("R1", 0, "train", 40)
    b = data.make_split("R1", 0, "train", 40)
    c = data.make_split("R1", 0, "val", 40)
    d = data.make_split("R1", 1, "train", 40)
    assert torch.equal(a.images, b.images) and torch.equal(a.answer, b.answer)
    assert not torch.equal(a.images, c.images)
    assert not torch.equal(a.images, d.images)
    assert len(a) == 40 and a.images.shape == (40, 3, 32, 32)
    assert a.qtok.shape == (40, 3) and int(a.answer.max()) < N_ANSWERS


def test_patchify_layout():
    img = torch.zeros(1, 3, 32, 32, dtype=torch.uint8)
    img[0, 1, 5, 9] = 255
    p = data.patchify(img)
    assert p.shape == (1, 64, 48)
    patch = 1 * 8 + 2
    index = 1 * 16 + 1 * 4 + 1
    assert p[0, patch, index] == 1.0
    assert p.sum() == 1.0


def test_saliency_marks_the_object_patch():
    img = torch.full((1, 3, 32, 32), 64, dtype=torch.uint8)
    img[0, :, 8:12, 16:20] = 255
    s = data.patch_saliency(data.patchify(img))
    assert int(s.argmax()) == 2 * 8 + 4
    assert s.sum() == s.max()


def test_normalised_saliency_peaks_at_one():
    img = torch.full((2, 3, 32, 32), 64, dtype=torch.uint8)
    img[0, :, 8:12, 16:20] = 255
    s = data.normalised_saliency(data.patchify(img))
    assert s[0].max() == 1.0 and s[0].min() == 0.0
    assert s[1].abs().sum() == 0


def test_chance_accuracy_by_hand():
    qtype = torch.tensor([0, 1, 4, 4])
    expected = (1 / 4 + 1 / 3 + 1 / 2 + 1 / 2) / 4
    assert abs(data.chance_accuracy(qtype) - expected) < 1e-9
    assert len(ANSWER_SET_SIZE) == 8


def test_question_only_baseline_is_the_best_constant_per_question():
    q = torch.tensor([[1, 9, 0]] * 5 + [[2, 9, 0]] * 3)
    train = data.Split(
        torch.zeros(8, 3, 32, 32), q, torch.tensor([1, 1, 1, 2, 2, 5, 5, 6]), q[:, 0]
    )
    test_q = torch.tensor([[1, 9, 0], [1, 9, 0], [2, 9, 0], [2, 9, 0]])
    test = data.Split(
        torch.zeros(4, 3, 32, 32), test_q, torch.tensor([1, 2, 5, 6]), test_q[:, 0]
    )
    assert data.question_only_accuracy(train, test) == 0.5
