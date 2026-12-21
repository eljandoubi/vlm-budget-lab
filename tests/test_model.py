import torch

from vlm_budget.data import N_PATCHES, PATCH_DIM, normalised_saliency, patchify
from vlm_budget.model import BudgetNet, n_parameters, sincos_positions
from vlm_budget.quant import set_bits


def batch(b=5, seed=0, token=9):
    g = torch.Generator().manual_seed(seed)
    patches = torch.rand(b, N_PATCHES, PATCH_DIM, generator=g)
    return patches, torch.tensor([[1, token, 0]] * b)


def test_output_shape_for_every_budget():
    patches, q = batch()
    for keep in (8, 16, 32, 64):
        assert BudgetNet(32, keep)(patches, q).shape == (5, 18)


def test_top_k_keeps_k_distinct_valid_patches_with_the_highest_scores():
    torch.manual_seed(0)
    model = BudgetNet(32, 8).eval()
    patches, q = batch(6)
    x, qe = model.embed_inputs(patches, q)
    idx, score = model.kept_indices(x, qe, q, normalised_saliency(patches))
    assert idx.shape == (6, 8)
    assert ((idx >= 0) & (idx < N_PATCHES)).all()
    assert all(len(set(row.tolist())) == 8 for row in idx)
    eighth = score.sort(dim=1, descending=True).values[:, 7:8]
    assert (score.gather(1, idx) >= eighth).all()


def test_full_budget_has_no_scorer_and_is_deterministic():
    model = BudgetNet(32, 64)
    assert not model.scored and not hasattr(model, "key")
    assert torch.equal(model(*batch()), model(*batch()))


def test_scores_depend_on_the_question():
    torch.manual_seed(1)
    model = BudgetNet(32, 8).eval()
    patches, q1 = batch(token=9)
    _, q2 = batch(token=12)
    x, qe1 = model.embed_inputs(patches, q1)
    _, qe2 = model.embed_inputs(patches, q2)
    s1 = model.learned_scores(x, qe1, q1)
    s2 = model.learned_scores(x, qe2, q2)
    assert not torch.allclose(s1, s2)


def test_selection_is_deterministic():
    torch.manual_seed(2)
    model = BudgetNet(32, 8)
    patches, q = batch(8)
    assert torch.equal(model(patches, q), model(patches, q))


def test_scorer_receives_gradient_through_the_gate():
    torch.manual_seed(3)
    model = BudgetNet(32, 16).train()
    patches, q = batch(4)
    model(patches, q).pow(2).sum().backward()
    assert model.key.weight.grad.abs().sum() > 0
    assert model.query.weight.grad.abs().sum() > 0
    assert model.prior.grad.abs() > 0


def test_external_selector_takes_the_given_top_k():
    model = BudgetNet(32, 8, selector="saliency").eval()
    patches, q = batch(3)
    x, qe = model.embed_inputs(patches, q)
    score = torch.rand(3, N_PATCHES, generator=torch.Generator().manual_seed(4))
    idx, _ = model.kept_indices(x, qe, q, score)
    assert torch.equal(
        idx.sort(dim=1).values, score.topk(8, dim=1).indices.sort(dim=1).values
    )
    assert n_parameters(model) < n_parameters(BudgetNet(32, 8))
    try:
        model(patches, q)
    except ValueError:
        return
    raise AssertionError("a selector without scores must be refused")


def test_a_silent_question_term_keeps_the_most_salient_patches():
    model = BudgetNet(32, 8).eval()
    for layer in (model.key, model.query):
        torch.nn.init.zeros_(layer.weight)
        torch.nn.init.zeros_(layer.bias)
    img = torch.full((2, 3, 32, 32), 64, dtype=torch.uint8)
    img[0, :, 0:4, 0:4] = 255
    img[1, :, 28:32, 28:32] = 255
    patches = patchify(img)
    q = torch.tensor([[1, 9, 0]] * 2)
    x, qe = model.embed_inputs(patches, q)
    idx, _ = model.kept_indices(x, qe, q, normalised_saliency(patches))
    assert 0 in idx[0].tolist() and 63 in idx[1].tolist()


def test_sincos_positions_tell_patches_apart():
    table = sincos_positions(8, 32)
    assert table.shape == (64, 32)
    assert torch.unique(table, dim=0).shape[0] == 64
    assert torch.equal(table[0, :16], table[7, :16])
    assert torch.equal(table[0, 16:], table[8, 16:])


def test_fewer_bits_move_the_output_further():
    torch.manual_seed(5)
    model = BudgetNet(32, 16).eval()
    patches, q = batch(8)
    ref = model(patches, q)
    errors = []
    for bits in (8, 4, 2):
        set_bits(model, bits)
        errors.append((model(patches, q) - ref).abs().mean().item())
    set_bits(model, None)
    assert errors[0] < errors[1] < errors[2]
    assert torch.equal(model(patches, q), ref)
