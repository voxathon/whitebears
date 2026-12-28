import pytest
import torch

from .stream_train import Shape, Trainer, lanes, load_models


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
