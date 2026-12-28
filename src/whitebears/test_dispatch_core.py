import pytest
import torch

from .dispatch_core import ARMS, Core, Trace, borrow


@pytest.mark.parametrize("arm", ARMS)
def test_causal_and_grad(arm):
    torch.manual_seed(23)
    c = Core(16, 2, 4, arm, causal=True)
    x = torch.randn(3, 7, 16)
    y = x.clone()
    y[:, 4:] += torch.randn_like(y[:, 4:])

    def run(h):
        trace = Trace()
        g = torch.Generator().manual_seed(4)
        for i in range(4):
            route = torch.full((3, 7, 2), i % 3) if arm == "shuffle" else None
            h = c.step(h, trace, forced=route, generator=g)
        return h

    a = run(x)
    torch.testing.assert_close(a[:, :4], run(y)[:, :4])
    a.square().mean().backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in c.parameters()
    )
    if hasattr(c, "route"):
        assert c.route.weight.grad.abs().sum() > 0


def test_immediate_sender_is_sync():
    torch.manual_seed(5)
    a = Core(8, 2, 3, "delay")
    b = Core(8, 2, 3, "sync")
    b.layers.load_state_dict(a.layers.state_dict())
    x = y = torch.randn(3, 4, 8)
    p, q = Trace(), Trace()
    for _ in range(3):
        x = a.step(x, p, forced=torch.zeros(3, 4, 2, dtype=torch.long))
        y = b.step(y, q)
        torch.testing.assert_close(x, y)


def test_mailbox_delay_then_reread_and_arbitration():
    c = Core(4, 1, 2, "hybrid")
    with torch.no_grad():
        c.box.value.weight.copy_(torch.eye(4))
        c.box.query.weight.copy_(torch.eye(4))
        c.box.key.weight.copy_(torch.eye(4))
    v = torch.ones(1, 1, 1, 4)
    q = torch.zeros(1, 1, 4)
    deferred = (v, torch.tensor([[[[0.0, 1.0, 0.0]]]]))
    bubble = (v, torch.zeros(1, 1, 1, 3))
    for i in range(3):
        y = c.box(q, [bubble] * i + [deferred])
        torch.testing.assert_close(y, v * (0 if i == 0 else 0.5))
    # Same delivered entries, receiver changes which one wins.
    negative = (-v, deferred[1])
    assert (c.box(q + 2, [bubble, deferred, negative]) > 0).all()
    assert (c.box(q - 2, [bubble, deferred, negative]) < 0).all()


def test_borrow_preserves_every_histogram():
    x = torch.randint(3, (4, 5, 8, 2))
    y = borrow(x)
    assert torch.equal(x.sort(1).values, y.sort(1).values)
    assert torch.equal(x[:, 0], y[:, 1])
    with pytest.raises(ValueError):
        borrow(x[:, :1])


def test_spatial_controls():
    from .dispatch_core import undelay

    x = torch.randn(3, 7, 16)
    torch.manual_seed(5)
    a = Core(16, 2, 3, "dispatch")
    torch.manual_seed(5)
    b = Core(16, 2, 3, "dispatch_now")
    b.load_state_dict(a.state_dict(), strict=True)
    ids, weights = b.choices(x)
    assert (ids % 3 == 0).all()
    assert (weights[..., 1::3] == 0).all()
    assert (weights[..., 2::3] == 0).all()
    assert undelay(torch.arange(7), 2).tolist() == [0, 0, 0, 3, 3, 3, 6]
    shift = Core(16, 2, 3, "shift")
    assert (shift.choices(x)[0] == 3).all()


def test_direct_is_parameter_matched_and_moves_raw_attention():
    x = torch.randn(3, 7, 16)
    a = Core(16, 2, 4, "direct", causal=True)
    b = Core(16, 2, 4, "sync", causal=True)
    b.load_state_dict(a.state_dict(), strict=True)
    layer = b.layers[0]
    v = layer.attend(layer.norm(x), 2, True)
    raw = torch.zeros_like(v)
    raw[:, 1:] = v[:, :-1]
    torch.testing.assert_close(a.step(x, Trace()), layer.finish(x, raw))
