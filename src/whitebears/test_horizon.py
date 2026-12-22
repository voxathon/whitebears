from itertools import permutations
from xml.etree import ElementTree

import torch

from .block_head import Head, evaluate, windows
from .horizon import collect, controls, heatmap, prefixes


def test_matches_original_and_same_segment():
    torch.manual_seed(7)
    data = torch.randn(5, 128, 12), torch.randint(31, (5, 128))
    x, y, valid, old = prefixes(data, 64, 19, 32)
    ref, targets = windows(data, 64, 19, torch.Generator().manual_seed(42))
    assert torch.equal(x, ref) and torch.equal(y, targets[:, 1:])
    assert 0 < len(old) < len(x)
    for current, previous in zip(x[valid], old):
        i, t = (data[0] == current).all(2).nonzero()[0]
        assert t >= 32 and torch.equal(previous, data[0][i, t-32])
    head = Head(12, 64, 16, 1, "full").eval()
    w = torch.randn(31, 12)
    p, wrong = collect(head, w, x, y, 23)
    assert p.shape == (19, 63, 63)
    for inputs, observed in [(x, p.diagonal(dim1=1, dim2=2)), (x.roll(1, 0), wrong)]:
        r = evaluate(head, (inputs, targets), w)
        torch.testing.assert_close(-observed.mean(0), torch.tensor(r["nll"][1:]))


def test_permutation_expectation_and_mixture():
    p = torch.tensor([[[.6,.3,.1],[.2,.7,.1],[.1,.1,.8]]], dtype=torch.float64).log()
    d = p.diagonal(dim1=1, dim2=2)
    r = controls(p, d, torch.tensor([True]), d - .25, 2, 4)
    all_losses = [-p[0, list(order), range(3)].mean() for order in permutations(range(3))]
    assert abs(r["permuted"] - torch.stack(all_losses).mean()) < 1e-8
    assert abs(r["mixture"] + p.exp().mean(1).log().mean()) < 1e-8
    assert abs(r["earlier_delta"] - .25) < 1e-8
    assert r["reversed_delta"] > 0
    assert r["shuffled_delta"] == 0


def test_long_band_and_plot(tmp_path):
    p = -torch.ones(2, 63, 63)
    p[:, :15, :15] = 0
    r = controls(p, p.diagonal(dim1=1, dim2=2), None, None, 17, 64)
    assert r["nll"] == 1 and r["permuted_delta"] == 0
    path = tmp_path / "test.svg"
    heatmap(path, -p.mean(0))
    assert len(ElementTree.parse(path).findall("{*}rect")) == 2 * 63**2 + 1
