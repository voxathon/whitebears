from types import SimpleNamespace

import pytest
import torch

from .block_head import ARMS, Head, evaluate, fit, prefix_gains, windows


def test_windows_stay_in_segment():
    ids = torch.arange(120).view(6, 20)
    x, y = windows((ids.unsqueeze(-1), ids), 8, 100, torch.Generator().manual_seed(1))
    assert torch.equal(x + torch.arange(1, 9), y)
    assert torch.equal(x[:, 0] // 20, y[:, -1] // 20)


@pytest.mark.parametrize("arm", ARMS)
def test_training_and_readout(arm):
    torch.manual_seed(9)
    h, ids = torch.randn(2, 20, 12), torch.randint(25, (2, 20))
    w = torch.randn(25, 12)
    args = SimpleNamespace(horizon=8, width=16, depth=1, steps=2, batch=11, sample=6, lr=.001)
    saved = w.clone()
    m = fit(args, arm, {"train": (h, ids)}, w, 7)
    assert w.grad is None and torch.equal(saved, w)
    x, y = windows((h, ids), 8, 9, torch.Generator().manual_seed(2))
    out = m(x)
    assert out.shape == (9, 8, 12)
    assert torch.equal(out[:, 0], x)
    result = evaluate(m, (x, y), w)
    assert len(result["nll"]) == 8
    assert torch.isfinite(torch.tensor(result["nll"])).all()
    assert result["nll"][0] == pytest.approx(evaluate(None, (x, y), w)["nll"][0])


@pytest.mark.parametrize("arm", ARMS)
def test_information_flow(arm):
    torch.manual_seed(7)
    head = Head(24, 8, 16, 2, arm).eval()
    x = torch.randn(3, 24)
    with torch.no_grad():
        base = head(x)
        head.pos[3, 0] += 5
        diff = (head(x) - base).abs().amax(dim=(0, 2))
    assert diff[0] == 0
    assert diff[4] > .001
    assert bool(diff[1:4].max() > 1e-5) == (arm == "full")
    assert bool(diff[5:].max() > 1e-5) == (arm in ("full", "causal"))


def test_transformer_initialization_matches():
    states = []
    for arm in ("diagonal", "causal", "full"):
        torch.manual_seed(1)
        states.append(Head(12, 8, 16, 1, arm).state_dict())
    for key, value in states[0].items():
        assert all(torch.equal(value, d[key]) for d in states[1:])


def test_gains_exclude_unmodified_token_and_cover_last():
    result = {"nll": [100.] + [2.] * 16, "shuffled": [0.] + [3.] * 15 + [1.]}
    assert prefix_gains(result) == {"2-4": 1., "5-16": 1., "17-17": -1.}
