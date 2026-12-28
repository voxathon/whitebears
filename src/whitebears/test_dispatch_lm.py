import pytest
import torch

from . import dispatch_lm as lm
from . import dispatch_train as tr
from .dispatch_core import ARMS, borrow
from .dispatch_policy import stack_routes


@pytest.mark.parametrize("arm", ARMS)
def test_whole_lm_prefix(arm):
    torch.manual_seed(4)
    m = lm.LM(16, 2, 16, 3, arm).eval()
    a = torch.randint(256, (3, 16))
    b = a.clone()
    b[:, 8:] = 255 - b[:, 8:]

    def run(x):
        forced = (
            torch.zeros(3, 3, 16, 2, dtype=torch.long) if arm == "shuffle" else None
        )
        return m.logits(x, forced, torch.Generator().manual_seed(4))[0]

    torch.testing.assert_close(run(a)[:, :8], run(b)[:, :8])


def test_lanes_and_validation():
    d = lm.Bytes((bytes(range(120)), bytes(range(120, 240))), "cpu", 9, 4)
    for i, part in enumerate(d.sample(torch.Generator().manual_seed(4))):
        assert part.min() >= 30 * i and part.max() < 30 * (i + 1)
        assert (part.diff() == 1).all()
    assert torch.equal(
        torch.cat(list(d.validation(6))).flatten(), torch.arange(120, 240)
    )
    with pytest.raises(ValueError):
        lm.Bytes((b"too short", b"also short"), "cpu", 9, 4)


def test_paired_update_and_evaluation():
    models, opts = tr.build(lambda a: lm.LM(16, 2, 8, 3, a), "shuffle", "cpu", 2, 0.001)
    donor, target = models.values()
    for k, v in target.state_dict().items():
        torch.testing.assert_close(v, donor.state_dict()[k])
    data = lm.Bytes((bytes(range(128)), bytes(range(128, 256))), "cpu", 8, 4)
    b = data.sample(torch.Generator().manual_seed(11))
    stats = tr.step(models, opts, b, "cpu", 32)
    assert torch.isfinite(stats).all()
    assert not borrow(stack_routes(donor(b)[1])).requires_grad
    scores = lm.evaluate(target.eval(), data, 2, donor.eval())
    assert scores["validation_bytes"] == 64
    assert scores["serial_blocks"] == 5
    assert scores["bpb"] > 0
    assert lm.evaluate(target, data, 2, donor) == scores
