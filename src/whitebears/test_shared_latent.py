import pytest
import torch
from torch.distributions import Normal, kl_divergence

from .trajectory import Trajectory, gaussian, fit, evaluate, group_repeats
from .test_trajectory import fixture


def test_analytic_kl():
    p, q = torch.randn(2, 3, 8), torch.randn(2, 3, 8)
    eps = torch.randn(2, 3, 4)
    z, kl = gaussian(p, eps, q)
    def distribution(x):
        mean, logvar = x.chunk(2, -1)
        return Normal(mean, (logvar*.5).exp())
    torch.testing.assert_close(kl, kl_divergence(distribution(q), distribution(p)).sum(-1))
    torch.testing.assert_close(z, gaussian(q, eps)[0])
    torch.testing.assert_close(gaussian(p, eps, p)[1], torch.zeros_like(kl))


@pytest.mark.parametrize("layout", ["global", "hierarchical"])
def test_one_pass_no_posterior(layout):
    torch.manual_seed(31)
    m = Trajectory(24, 64, 16, 2, 8, layout).eval()
    assert m.encoder.dim == 128
    x = torch.randn(4, 24)
    w = torch.randn(96, 24)
    calls = []
    def count(module, args, output):
        calls.append(module)

    for module in [*m.blocks, m.encoder.pool, m.encoder.prior]:
        module.register_forward_hook(count)
    ids = m.generate(x, w, torch.Generator().manual_seed(56))
    assert calls == [m.encoder.prior, *m.blocks]
    assert ids.shape == (4, 64)
    assert torch.equal(ids[:, 0], (x @ w.T).argmax(-1))
    assert torch.equal(ids, m.generate(x, w, torch.Generator().manual_seed(56)))
    assert not torch.equal(ids, m.generate(x, w, torch.Generator().manual_seed(57)))


@pytest.mark.parametrize("layout", ["global", "hierarchical"])
def test_learned_prior_and_future_isolation(layout):
    a, data, batch, w = fixture()
    m = fit(a, data, w, layout)
    for layer in [m.encoder.prior, m.encoder.posterior]:
        assert layer.weight.grad.abs().sum() > 0
    if layout == "hierarchical":
        assert m.encoder.local_prior.weight.grad.abs().sum() > 0
    _, ids = evaluate(a, m, batch, w, "prior")
    corrupted = (batch[0], torch.full_like(batch[1], float("nan")), batch[2].roll(1, 0), *batch[3:])
    _, check = evaluate(a, m, corrupted, w, "prior")
    assert torch.equal(ids, check)
    s, _ = evaluate(a, m, batch, w, "posterior")
    assert s["kl_per_block"] == pytest.approx(7*s["kl_per_position"])


def test_group_boundaries():
    m = Trajectory(24, 64, 16, 2, 8, "hierarchical")
    idx = m.encoder.idx
    assert sorted(idx.bincount().tolist()) == [7]+[8]*7
    x, eps = torch.randn(1, 24), torch.zeros(1, 128)
    a, _ = m.encoder(x, eps)
    eps[:, -1] = 1
    b, _ = m.encoder(x, eps)
    # Before decoder attention only the last group sees this perturbation.
    assert torch.equal(a[:, idx < 7], b[:, idx < 7])
    assert not torch.equal(a[:, idx == 7], b[:, idx == 7])


def test_group_repeats():
    ids = (torch.arange(63) * 8 // 63)[None, None]
    assert group_repeats(ids) == {"within": 1., "across": 0.}
    assert group_repeats(ids[..., :8]) == {}
