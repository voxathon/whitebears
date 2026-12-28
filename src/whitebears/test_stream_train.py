import pytest
import torch

from .stream_lm import State
from .stream_train import Shape, Trainer, lanes, load_models


@pytest.mark.parametrize("arm", ["shuffle", "sync"])
def test_resets_and_rests(tmp_path, arm):
    torch.set_num_threads(1)
    cfg = Shape(16, 3, 4, 5, 6, 0.001, lifetime=10, rest=3)
    data = lanes(bytes(range(256)) * 2, 4, "cpu")
    t = Trainer(data, cfg, arm, 3)
    seen = set()
    for _ in range(cfg.steps):
        cut, rest = t.draws()
        assert t.draws()[1] == rest and torch.equal(t.draws()[0], cut)
        seen.add(rest)
        t.update()
        if t.step == 2:
            t.save(tmp_path / "state.pt")
            u = Trainer(data, cfg, arm, 3)
            u.restore(tmp_path / "state.pt")
    assert len(seen) > 1
    while u.step < cfg.steps:
        u.update()
    for name in t.models:
        torch.testing.assert_close(
            t.models[name].state_dict(), u.models[name].state_dict(), atol=0, rtol=0
        )


def test_cut_lanes_restart():
    cfg = Shape(16, 3, 4, 5, 2, 0.0, lifetime=5)
    t = Trainer(lanes(bytes(range(64)), 4, "cpu"), cfg, "fixed", 1)
    t.update()
    old = t.states["fixed"]
    t.draws = lambda: (torch.tensor([True, False, False, False]), 0)
    m = t.models["fixed"]
    batch, _ = t.window()
    t.update()
    fresh = m(batch[:1, :-1])[1]
    kept = m(batch[1:, :-1], State(old.h[1:], old.pending[1:]))[1]
    torch.testing.assert_close(t.states["fixed"].h[:1], fresh.h)
    torch.testing.assert_close(t.states["fixed"].h[1:], kept.h)


@pytest.mark.parametrize("arm", ["shuffle", "free"])
def test_online_resume(tmp_path, arm):
    torch.set_num_threads(1)
    cfg = Shape(16, 3, 4, 5, 4, 0.001)
    data = lanes(bytes(range(64)), 4, "cpu")
    t = Trainer(data, cfg, arm, 7)
    first, reset = t.window()
    assert reset
    t.update()
    second, reset = t.window()
    assert not reset and torch.equal(first[:, -1], second[:, 0])
    path = tmp_path / "state.pt"
    t.save(path)
    u = Trainer(data, cfg, arm, 7)
    u.restore(path)
    with pytest.raises(ValueError):
        load_models(path, cfg, arm, 7, "cpu")
    for name in t.models:
        assert t.states[name].pending.abs().sum() > 0
        assert torch.equal(t.states[name].pending, u.states[name].pending)
    while t.step < cfg.steps:
        assert t.window()[1] == (t.step % 3 == 0)
        torch.testing.assert_close(t.update(), u.update(), atol=0, rtol=0)
    t.save(path)
    for name, m in load_models(path, cfg, arm, 7, "cpu").items():
        torch.testing.assert_close(
            m.state_dict(), u.models[name].state_dict(), atol=0, rtol=0
        )
        assert not m.training
