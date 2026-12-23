from types import SimpleNamespace

import pytest
import torch
from torch import nn

from . import temporal as tm
from .test_trajectory import fixture


def test_one_pass_and_centering():
    torch.manual_seed(31)
    m = tm.Temporal(24, 64, 16, 2).eval()
    x, w = torch.randn(4, 24), torch.randn(96, 24)
    calls = []
    for layer in [m.encoder.pool, m.encoder.prior, *m.blocks, m.mean_head, m.write]:
        layer.register_forward_hook(lambda layer, args, value: calls.append((layer, value)))
    rng = torch.Generator().manual_seed(10)
    ids = m.generate(x, w, rng)
    assert [layer for layer, _ in calls] == [m.encoder.prior, *m.blocks, m.mean_head, m.write]
    assert ids.shape == (4, 64)
    assert torch.equal(ids[:, 0], (x @ w.T).argmax(-1))
    states = m(x, m.draw(x, generator=rng.manual_seed(10))[0])
    assert torch.equal(ids, (states @ w.T).argmax(-1))
    scale = x.square().mean(-1, keepdim=True).sqrt()
    expected = calls[-2][1][:, 0] * scale + m.mean_keep * x
    torch.testing.assert_close(states[:, 1:].mean(1), expected)


def test_relative_reconstruction_and_jump_statistics():
    target = torch.arange(18.).view(2, 9, 1)
    mean, residual, velocity = tm.reconstruction(target + 1, target)
    assert mean > 0 and residual == velocity == 0
    mean, residual, velocity = tm.reconstruction(target.flip(1), target)
    assert mean == 0 and residual == velocity == 4
    # Reversing and exchanging whole sequences preserves every lag magnitude.
    assert tm.variation_loss(target.flip((0, 1)), target) == 0
    assert tm.variation_loss(torch.zeros_like(target), target) > .99
    x = (target * .5).requires_grad_()
    tm.variation_loss(x, target).backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0


@pytest.mark.parametrize("arm", tm.ARMS)
def test_train_and_no_target_leakage(arm):
    a, data, batch, w = fixture()
    a.velocity = a.variation = 1.
    a.anchor = .25
    old = w.clone()
    head = tm.fit(a, data, w, arm)
    assert torch.equal(old, w)
    for layer in [head.mean_head[-1], head.write[-1], head.encoder.prior]:
        assert layer.weight.grad.abs().sum() > 0
    _, ids = tm.tr.evaluate(a, head, batch, w, "prior")
    bad = (batch[0], torch.full_like(batch[1], float("nan")), batch[2].roll(1, 0), *batch[3:])
    _, other = tm.tr.evaluate(a, head, bad, w, "prior")
    assert torch.equal(ids, other)
    assert set(tm.jump_ratios(a, head, batch)) == {1, 2, 4}


def test_zero_coefficients_keep_rng_and_updates_paired():
    a, data, _, w = fixture()
    a.velocity = a.variation = a.anchor = 0.
    left = tm.fit(a, data, w, "center")
    right = tm.fit(a, data, w, "anchored")
    for x, y in zip(left.parameters(), right.parameters()):
        torch.testing.assert_close(x, y)


def test_verify_counts_first_divergence_including_first_token():
    class Echo:
        device = torch.device("cpu")

        def base_model(self, input_ids, **kwargs):
            return SimpleNamespace(last_hidden_state=torch.eye(4)[input_ids] * 20)

        def get_output_embeddings(self):
            return nn.Identity()

    valid = None, torch.tensor([[3, 1, 2]])
    batch = (None, None, None, torch.tensor([0]), torch.tensor([1]))
    ids = torch.tensor([[[1, 1, 2, 2], [1, 1, 1, 1], [2, 2, 2, 2], [1, 2, 2, 2]]])
    nll, lengths = tm.verify(Echo(), valid, batch, ids, 3)
    assert lengths.tolist() == [[2, 4, 0, 1]]
    torch.testing.assert_close(nll, tm.tr.judge(Echo(), valid, batch, ids, 3))
