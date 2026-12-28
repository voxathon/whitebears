import math

import pytest
import torch

from .stream_audit import Audit, evaluate, geometry
from .stream_lm import StreamLM, borrow


def test_rank_and_scale_are_separate():
    assert geometry(torch.ones(6, 3)) == (0, 0)
    x = torch.arange(8).float().view(-1, 1)
    rank, rms = geometry(x)
    assert rank == pytest.approx(1.0, abs=1e-6)
    assert geometry(x * 2)[1] == pytest.approx(2 * rms)


@pytest.mark.parametrize("arm", ["sync", "shuffle", "free", "fixed", "lag"])
def test_audit_readouts(arm):
    torch.manual_seed(1)
    cfg = Audit(6, 5, 9, 7, 8, 4)
    x = torch.randint(256, (6, 15))
    models = {
        k: StreamLM(k, 16, 3)
        for k in (("learned", "shuffle") if arm == "shuffle" else (arm,))
    }
    result = evaluate(models, x, cfg)
    assert result == evaluate(models, x, cfg)
    forced = None
    for row in result["scores"]:
        k = row["arm"]
        y, _, routes = models[k](x[:, :-1], forced=forced)
        expected = torch.nn.functional.cross_entropy(
            y[:, 5:].flatten(0, 1), x[:, 6:].flatten()
        ) / math.log(2)
        assert row["bpb"] == pytest.approx(float(expected.detach()), abs=1e-5)
        if k == "learned":
            forced = borrow(routes)
        if k in ("learned", "fixed", "shuffle"):
            assert row["cross_boundary"] == 0.625
        if k == "sync":
            assert row["cross_boundary"] == 0
            assert all(
                f["cost_bpb"] == 0
                for f in result["forks"]
                if f["mode"] in {"swap", "clear_each", "erase"}
            )
        assert len([f for f in result["generation"] if f["arm"] == k]) == 2
        quiet = [
            r for r in result["dynamics"] if r["arm"] == k and r["mode"] == "quiet"
        ]
        assert [r["tick"] for r in quiet] == [0, 1, 2, 4, 7]
        age = [r for r in result["ages"] if r["arm"] == k]
        assert [r["last_age"] for r in age] == [1, 2, 4, 8, 14]
        whole = torch.nn.functional.cross_entropy(y.flatten(0, 1), x[:, 1:].flatten())
        weights = [r["last_age"] - r["first_age"] + 1 for r in age]
        total = sum(w * r["bpb"] for w, r in zip(weights, age, strict=True)) / 14
        assert total == pytest.approx(float(whole.detach()) / math.log(2), abs=1e-5)
        assert quiet[0]["next_bpb"] == pytest.approx(
            float(torch.nn.functional.cross_entropy(y[:, 4], x[:, 5]).detach())
            / math.log(2),
            abs=1e-5,
        )
