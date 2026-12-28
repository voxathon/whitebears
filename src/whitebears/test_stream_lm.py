import pytest
import torch

from .stream_lm import ARMS, DELAYS, StreamLM, borrow, deliver


def test_delivery_across_decisions():
    pending = torch.zeros(1, 1, 1, 4, 1)
    arrivals = []
    for t in range(7):
        delay = [4, 1, 2, 1, 0, 0, 0][t]
        emission = torch.tensor([[[[float(1 << t)]]]])
        weight = torch.eye(5)[delay]
        ready, pending = deliver(pending, emission, weight)
        arrivals.append(ready.item())
    assert arrivals == [0, 0, 2, 0, 1 + 4 + 8 + 16, 32, 64]
    assert not pending.any()


@pytest.mark.parametrize("arm", ARMS)
def test_stream(arm):
    torch.manual_seed(42)
    m = StreamLM(arm, 16, 3)
    x = torch.randint(256, (3, 6))
    forced = borrow(StreamLM("learned", 16, 3)(x)[2]) if arm == "shuffle" else None
    y, s, r = m(x, forced=forced)
    if arm in {"learned", "shuffle", "fixed"}:
        assert (r.sort(-1).values == torch.tensor(DELAYS)).all()
    first, mid, _ = m(x[:, :3], forced=None if forced is None else forced[:, :3])
    end, last, _ = m(x[:, 3:], mid, forced=None if forced is None else forced[:, 3:])
    torch.testing.assert_close(y, torch.cat((first, end), 1))
    torch.testing.assert_close(s.h, last.h)
    torch.testing.assert_close(s.pending, last.pending)
    y[:, -1].square().mean().backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()
    )
    if hasattr(m, "controller"):
        assert m.controller.weight.grad.abs().sum() > 0
    assert not mid.detach().pending.requires_grad
    altered = x.clone()
    altered[:, 3:] = 255 - altered[:, 3:]
    z = m(altered, forced=forced)[0]
    torch.testing.assert_close(y[:, :3], z[:, :3])
    if arm == "sync":
        assert not s.pending.any()
    elif arm == "lag":
        mid.pending.retain_grad()
        end.sum().backward()
        assert mid.pending.grad.abs().sum() > 0
        assert not torch.allclose(m(x[:, 3:], mid.clear())[0], end)


def test_live_state_changes_later_logits_after_queue_flush():
    m = StreamLM("fixed", 16, 3)
    x = torch.randint(256, (4, 9))
    _, s, _ = m(x[:, :4])
    a = m(x[:, 4:], s)[0]
    b = m(x[:, 4:], s.clear())[0]
    assert not torch.allclose(a[:, -1], b[:, -1])
    assert not torch.allclose(a[:, -1], m(x[:, 4:])[0][:, -1])
