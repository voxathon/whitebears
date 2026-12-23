from types import SimpleNamespace

import torch
from torch import nn

from .trajectory import evaluate, fit, judge, permute_draws, windows


def fixture():
    torch.manual_seed(1)
    a = SimpleNamespace(horizon=8, width=16, depth=1, latent=4, seed=4,
                        batch=3, steps=2, sample=4, chunk=5, lr=.002,
                        beta=.05, mse=1., draws=3)
    data = torch.randn(4, 22, 12), torch.randint(0, 31, (4, 22))
    batch = windows(data, 5, a.horizon, torch.Generator().manual_seed(42))
    return a, data, batch, torch.randn(31, 12)


def test_alignment():
    _, (states, ids), batch, _ = fixture()
    x, future, gold, rows, ends = batch
    for i, (r, t) in enumerate(zip(rows, ends)):
        assert torch.equal(x[i], states[r, t])
        assert torch.equal(future[i], states[r, t+1:t+8])
        assert torch.equal(gold[i], ids[r, t+1:t+9])


def test_no_future_information_in_prior():
    a, data, batch, weight = fixture()
    saved = weight.clone()
    model = fit(a, data, weight, True)
    assert torch.equal(weight, saved)
    assert model.encoder[-1].weight.grad is not None
    s, tokens = evaluate(a, model, batch, weight, "prior")
    changed = (batch[0], torch.full_like(batch[1], float("nan")), batch[2].roll(1, 0), *batch[3:])
    _, other = evaluate(a, model, changed, weight, "prior")
    assert torch.equal(other, tokens)
    assert tokens.shape == (5, 3, 8)
    assert s["disagreement"] > 0
    assert torch.equal(tokens[:, :, 0], (batch[0] @ weight.T).argmax(-1)[:, None].expand(-1, 3))
    post, _ = evaluate(a, model, batch, weight, "posterior")
    assert post["kl_per_position"] >= 0


def test_deterministic_and_permutation():
    a, data, batch, weight = fixture()
    model = fit(a, data, weight, False)
    stats, tokens = evaluate(a, model, batch, weight, "deterministic")
    assert stats["disagreement"] == 0 and tokens.size(1) == 1
    assert model.encoder[-1].weight.grad is None
    ids = torch.arange(32).view(2, 4, 4)
    mixed = permute_draws(ids, 4)
    assert not torch.equal(ids, mixed)
    assert torch.equal(ids.sort(1).values, mixed.sort(1).values)


def test_judge_alignment():
    class Echo:
        device = torch.device("cpu")

        def base_model(self, input_ids, **kwargs):
            return SimpleNamespace(last_hidden_state=torch.eye(31)[input_ids] * 20)

        def get_output_embeddings(self):
            return nn.Identity()

    a, data, batch, _ = fixture()
    ids = torch.ones(5, 3, 8, dtype=torch.long)
    assert judge(Echo(), data, batch, ids, a.chunk).max() < .001
    ids[:, :, 1::2] = 2
    assert judge(Echo(), data, batch, ids, a.chunk).min() > 19
