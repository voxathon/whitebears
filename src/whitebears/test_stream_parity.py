import pytest
import torch

from .stream_parity import Parity, draw, posterior, support


def test_fixed_and_document_rules():
    rng = torch.Generator().manual_seed(9)
    mask = support(12, 4, 3)
    x, y = draw(32, 10, 12, 4, rng, mask)
    assert torch.equal(y, x[:, :, mask].sum(-1) % 2)
    x, y = draw(32, 10, 6, 2, rng)
    p = posterior(x, y, 2)
    assert torch.where(y.bool(), p, 1 - p).min() >= 1 / 15


def test_oracle_conditions_only_on_past():
    x = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]])
    for last in [0, 1]:
        p = posterior(x, torch.tensor([[0, 0, last]]), 1)
        torch.testing.assert_close(p, torch.tensor([[1 / 3, 1 / 2, 1.0]]))


@pytest.mark.parametrize("arm", ["sync", "fixed", "learned", "lag", "free"])
def test_no_teacher_leakage_and_gradients(arm):
    model = Parity(arm, 6, 16, 3)
    x, y = draw(4, 4, 6, 2, torch.Generator().manual_seed(99))
    z = model(x, y, 4)
    y[:, -2:] = 1 - y[:, -2:]
    other = model(x, y, 4)
    torch.testing.assert_close(z[:, :-1], other[:, :-1])
    assert not torch.equal(z[:, -1], other[:, -1])
    other.sum().backward()
    assert model.prompt.weight.grad.abs().sum() > 0
    if hasattr(model, "controller"):
        assert model.controller.weight.grad.abs().sum() > 0


def test_common_weights():
    torch.manual_seed(7)
    a = Parity("sync", 6, 16, 3)
    torch.manual_seed(7)
    b = Parity("learned", 6, 16, 3)
    for name, p in a.named_parameters():
        torch.testing.assert_close(p, dict(b.named_parameters())[name])


def test_rolling_feedback_and_refresh():
    from .stream_parity import rolling

    x, y = rolling(32, 12, 6, 2, torch.Generator().manual_seed(88), 0, 0)
    assert torch.equal(x[:, 1:, -1], y[:, :-1])
    assert torch.equal(x[:, 1:, :-1], x[:, :-1, 1:])
    p = posterior(x, y, 2)
    assert torch.where(y.bool(), p, 1 - p).min() > 0
    p, prior = posterior(x, y, 2, 1, 0.25, True)
    torch.testing.assert_close(p, prior)
    torch.testing.assert_close(posterior(x, y, 2, 0.1, 1), torch.full_like(p, 0.5))


def test_mixture_update():
    # Candidate 1 predicts one twice. Its posterior after a one is 0.9.
    # Redrawing half the time makes its next weight 0.7.
    x = torch.tensor([[[1.0, 0.0], [1.0, 0.0]]])
    p = posterior(x, torch.tensor([[1, 0]]), 1, 0.5, 0.2)
    torch.testing.assert_close(p, torch.tensor([[0.5, 0.66]]))


def test_window_marginal():
    from .stream_parity import window_only

    # With two bits and one fixed tap, a window of 01 can only come
    # from copying the oldest bit of 10. The next output must be zero.
    x = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    torch.testing.assert_close(
        window_only(x, 1, 0.0, 0.0), torch.tensor([[0.5, 0.0]], dtype=torch.float64)
    )
    torch.testing.assert_close(
        window_only(x, 1, 1.0, 0.0), torch.tensor([[0.5, 0.5]], dtype=torch.float64)
    )
