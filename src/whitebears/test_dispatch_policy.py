import pytest
import torch

from . import dispatch_policy as dp
from . import dispatch_vm as vm
from .dispatch_core import ARMS, borrow


def test_event_hidden_and_observation_valid():
    p, _ = vm.generate(213)
    ms = [vm.Machine(p, b) for b in vm.OUTCOMES]
    for _ in range(p.reveal):
        x = dp.observe(ms[0])
        assert all(dp.observe(m) == x for m in ms)
        for m in ms:
            m.step(m.ready()[0])
    assert dp.observe(ms[0]) != dp.observe(ms[-1])


@pytest.mark.parametrize("arm", ARMS)
def test_policy(arm):
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(9)
    batch = dp.choose_batch(dp.dataset(8), 4, g)
    model = dp.Policy(16, 2, arm)
    donor = dp.Policy(16, 2, "hybrid") if arm == "shuffle" else None
    forced = borrow(dp.stack_routes(donor(batch)[1])) if donor else None
    loss, trace = model(batch, forced, g)
    loss.backward()
    assert torch.isfinite(loss) and len(trace.routes) == 8
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()
    )
    row = dp.evaluate(
        model.eval(),
        [vm.generate(4321 + i) for i in range(8)],
        donor.eval() if donor else None,
    )
    assert 0 <= row["success"] <= row["fraction"] <= 1


def test_replay_teacher_actions():
    for i in range(20):
        m = vm.Machine(*vm.generate(i))
        x, legal, target = dp.example(i)
        for t in range(m.p.deadline):
            assert dp.observe(m) == (x[t], legal[t])
            m.step(target[t] if target[t] != -100 else m.ready()[0])
