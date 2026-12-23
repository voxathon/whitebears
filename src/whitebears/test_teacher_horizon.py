from types import SimpleNamespace

import numpy as np
import pytest
import torch

from .block_head import windows
from .teacher_horizon import analyze, estimate, select


def test_subsetting_keeps_original_prefixes():
    ids = torch.arange(1024).reshape(4, 256)
    x, y = windows((ids.unsqueeze(-1), ids), 64, 512, torch.Generator().manual_seed(42))
    chosen = list(select(ids, 64, 512, 8))
    assert len(chosen) == 8
    for i, (row, t, prefix, gold) in enumerate(chosen):
        assert prefix[-1] == x[i, 0]
        assert torch.equal(prefix, ids[row, :t+1])
        assert torch.equal(gold, y[i, 1:])


def test_cross_scoring_and_mixture():
    a = torch.tensor([[.9, .1], [.3, .7]], dtype=torch.float64)
    b = torch.tensor([[.6, .4], [.1, .9]], dtype=torch.float64)
    r = analyze(torch.stack([a, b]), torch.tensor([1, 0]))
    assert r["teacher"][0, 1] == pytest.approx(-.5*(a[0].log() @ b[1]+b[0].log() @ a[1]))
    assert r["text"][0, 1] == pytest.approx(-np.log(.75))
    assert r["2-3/teacher/perm"] > 0
    assert r["2-3/teacher/l2"] == pytest.approx(.15)
    assert r["2-3/text/mix"] + r["2-3/text/nll"] == pytest.approx(-np.log(.475*.525)/2)


def test_stationary_marginals():
    p = torch.tensor([.4, .6], dtype=torch.float64).expand(2, 63, 2)
    r = analyze(p, torch.arange(63) % 2)
    for key in ("perm", "mix", "reverse", "l2"):
        assert r["17-64/teacher/"+key] == pytest.approx(0, abs=1e-10)


class Markov:
    device = torch.device("cpu")

    def base_model(self, input_ids, **kwargs):
        return SimpleNamespace(last_hidden_state=torch.eye(2)[input_ids], past_key_values=())

    def get_output_embeddings(self):
        return lambda x: x @ torch.tensor([[.8, .2], [.4, .6]]).log()


def test_rollout_matches_markov_chain():
    args = (Markov(), torch.tensor([1, 0]), 4, 20000, 512, 1., 77)
    result = estimate(*args)
    assert torch.equal(result, estimate(*args))
    transition = torch.tensor([[.8, .2], [.4, .6]])
    for k in range(2, 5):
        exact = torch.linalg.matrix_power(transition, k)[0]
        torch.testing.assert_close(result[:, k-2], exact.expand(2, 2), atol=.012, rtol=0)
