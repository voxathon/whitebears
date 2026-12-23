import torch

from .group_shuffle import shuffle


def test_shuffle_preserves_groups_and_bigrams():
    rng = torch.Generator().manual_seed(9)
    x = torch.randint(4, (6, 4, 64), generator=rng)
    x[:, :, 0] = 1
    original = x.clone()
    for strict in (True, False):
        y, changed = shuffle(x, 11, strict)
        assert changed
        assert torch.equal(x, original)
        assert torch.equal(y, shuffle(x, 11, strict)[0])
        assert torch.equal(x.sort(1).values, y.sort(1).values)
        for a, b in zip(x, y):
            for group in range(8):
                mask = torch.arange(63)*8//63 == group
                assert sorted(a[:, 1:][:, mask].tolist()) == sorted(b[:, 1:][:, mask].tolist())
        if strict:
            def pairs(t):
                return (t[:, :, :-1]*4 + t[:, :, 1:]).sort(1).values
            assert torch.equal(pairs(x), pairs(y))


def test_strict_requires_movable_suffixes():
    x = torch.arange(4).view(1, 4, 1).expand(1, 4, 64).clone()
    y, changed = shuffle(x, 7, True)
    assert changed == [] and torch.equal(x, y)
    x[:, :, 8] = 42
    y, changed = shuffle(x, 7, True)
    assert changed == [0]
    assert torch.equal(x[:, :, :9], y[:, :, :9])
    assert not torch.equal(x[:, :, 9:], y[:, :, 9:])
