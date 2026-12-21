import torch
from torch import nn

from vlm_budget.quant import QLinear, fake_quantize, fake_quantize_ste, set_bits


def test_error_is_at_most_half_a_step():
    torch.manual_seed(0)
    w = torch.randn(16, 40)
    for bits in (2, 3, 4, 6, 8):
        step = w.abs().amax(dim=1, keepdim=True) / (2 ** (bits - 1) - 1)
        assert ((w - fake_quantize(w, bits)).abs() <= step / 2 + 1e-6).all()


def test_quantization_is_idempotent():
    torch.manual_seed(1)
    w = torch.randn(8, 64)
    for bits in (2, 3, 4, 8):
        q = fake_quantize(w, bits)
        assert torch.allclose(fake_quantize(q, bits), q, atol=1e-6)


def test_each_row_uses_at_most_two_to_the_bits_minus_one_levels():
    torch.manual_seed(2)
    q = fake_quantize(torch.randn(8, 500), 3)
    assert all(row.unique().numel() <= 7 for row in q)


def test_two_bit_rounding_by_hand():
    q = fake_quantize(torch.tensor([[1.0, 0.4, -0.6, -1.0]]), 2)
    assert q.tolist() == [[1.0, 0.0, -1.0, -1.0]]


def test_three_bit_rounding_by_hand():
    q = fake_quantize(torch.tensor([[0.9, -0.3, 0.1]]), 3)
    assert torch.allclose(q, torch.tensor([[0.9, -0.3, 0.0]]), atol=1e-6)


def test_zero_row_stays_zero():
    assert fake_quantize(torch.zeros(2, 5), 4).abs().sum() == 0


def test_straight_through_gradient_is_identity():
    w = torch.randn(4, 6, requires_grad=True)
    fake_quantize_ste(w, 3).pow(2).sum().backward()
    expected = 2 * fake_quantize(w.detach(), 3)
    assert torch.allclose(w.grad, expected)


def test_qlinear_matches_linear_until_bits_are_set():
    torch.manual_seed(3)
    layer = QLinear(10, 5)
    plain = nn.Linear(10, 5)
    plain.load_state_dict(layer.state_dict())
    x = torch.randn(7, 10)
    assert torch.equal(layer(x), plain(x))
    set_bits(layer, 2)
    assert not torch.allclose(layer(x), plain(x))
    set_bits(layer, 8)
    assert torch.allclose(layer(x), plain(x), atol=0.05)
    set_bits(layer, None)
    assert torch.equal(layer(x), plain(x))
