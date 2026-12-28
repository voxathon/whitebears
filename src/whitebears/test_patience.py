import csv

import pytest
import torch

from . import loop_shift as ls
from . import overnight as n
from . import patience as p
from . import switchboard as sw


def job(policy):
    return n.Job(
        "patience",
        1,
        policy,
        "cpu",
        task="late",
        loss="variable",
        width=16,
        batch=16,
        loops=8,
        steps=2,
        symbols=4,
    )


@pytest.mark.parametrize("policy", ["shuffle", "sync"])
def test_no_wait_is_the_original_task(policy):
    cfg = job(policy)
    models = sw.build(cfg, policy)
    batch = ls.sample("late", 16, 4, 1, sw.gen(3, "cpu"), "cpu")
    order = ls.shuffled_indices(16, sw.gen(4, "cpu"), "cpu")
    forced = whole = None
    for name, model in models.items():
        lend = name == "shuffle"
        logits, routes = p.answer(model, batch, 0, forced if lend else None)
        run = model(batch, 8, forced=whole if lend else None)
        torch.testing.assert_close(logits, run.logits)
        assert torch.equal(routes[1], run.routes[4:, :, -1:])
        forced = tuple(r[:, order] for r in routes)
        whole = run.routes[:, order]


@torch.inference_mode()
def test_evaluation_agrees_with_training_path():
    """Same states whether both cues are forked at once or run separately."""
    cfg = job("shuffle")
    models = {k: m.eval() for k, m in sw.build(cfg, "shuffle").items()}
    bank = p.Bank(cfg, 32, 9)
    context = torch.arange(32) // 2
    assert (context[bank.order] != context).all()
    assert (context[bank.donors % 32] != context.repeat(2)).all()
    lender = p.Track(models["learned"], bank, (0, 5))
    _, after = lender.reply(5, "plain", 1.0)
    logits, routes = p.answer(models["learned"], bank.batch, 5)
    row = torch.arange(32) + 32 * bank.batch.cue
    model = models["learned"]
    torch.testing.assert_close(model.read(model.norm(after[4][row])), logits)
    assert torch.equal(lender.held[:5], routes[1][:5])
    assert torch.equal(bank.target[row], bank.batch.target)
    # A borrower must reproduce a direct replay of the donor's complete history.
    borrower = p.Track(models["shuffle"], bank, (0, 5), lender)
    _, after = borrower.reply(5, "plain", 1.0)
    late = lender.replies[5, "plain"][:, bank.donors][:4, row]
    whole = torch.cat((lender.held[:, bank.order], late))
    logits, _ = p.answer(
        models["shuffle"], bank.batch, 5, (lender.first[:, bank.order], whole)
    )
    model = models["shuffle"]
    torch.testing.assert_close(model.read(model.norm(after[4][row])), logits)


def test_ramp():
    waits = [p.longest(s, 12, 2000, 3000) for s in range(1, 8001)]
    assert set(waits[:2000]) == {0}
    assert waits[2000] == 1
    assert waits == sorted(waits)
    assert waits[4999] == waits[-1] == 12 and waits[4500] < 12
    assert not any(p.longest(s, 0, 0, 1) for s in range(1, 9))


def test_cli_resumes(tmp_path):
    out = tmp_path / "out"
    args = f"--device cpu --steps 3 --warmup 1 --ramp 1 --width 16 --train-wait 2 --waits 0 2 6 --seeds 0 --fit 32 --test 16 --out {out}"
    p.main(args.split())
    first = (out / "scores.csv").read_bytes()
    stamp = (out / "shuffle-s0" / "weights.pt").stat().st_mtime_ns
    p.main(args.split())
    assert (out / "scores.csv").read_bytes() == first
    assert (out / "shuffle-s0" / "weights.pt").stat().st_mtime_ns == stamp
    rows = list(csv.DictReader(first.decode().splitlines()))
    assert {r["policy"] for r in rows} == set(p.POLICIES)
    assert len(rows) == 3 * 3 * 2
