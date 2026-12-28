from dataclasses import asdict

import pytest
import torch

from . import overnight as n
from . import reuse as u
from . import switchboard as sw


def job(name):
    return n.Job(
        "late",
        1,
        name,
        "cpu",
        task="late",
        loss="final",
        loops=8,
        width=16,
        symbols=4,
        heads=4,
        depth=13,
    )


def test_siblings():
    batch = u.siblings(job("sync"), 64, 5)
    table = batch.table[:, 0]
    assert torch.equal(table.sort(1).values, torch.arange(4).expand(64, -1))
    pair = table.gather(1, batch.starts)
    assert torch.equal(pair[:, 0] ^ 1, pair[:, 1])
    assert torch.equal(pair[::2], pair[1::2].flip(1))
    assert torch.equal(batch.target, pair.gather(1, batch.cue[:, None])[:, 0])


@pytest.mark.parametrize(
    "name",
    sorted(
        {j.policy for j in n.design(1, "cpu") if j.task == "late"} - sw.DONOR
    ),
)
@torch.inference_mode()
def test_matches_full_model(name):
    """With no wait, both paths must agree with ordinary full-sequence execution."""
    cfg = job(name)
    model = sw.build(cfg, name)[name].eval()
    bank = u.Bank(cfg, model, 16, (0, 3), 11)
    ref = model(bank.batch, 11, forced=bank.forced, observe=True)
    for wait in (0, 3):
        torch.testing.assert_close(
            bank.states["flip"][wait][0][:, 0], ref.trace["states"][8 + wait][:, -1]
        )
    out = dict(
        (k, h)
        for k, _, h in bank.respond(
            "late", 0, model.block, model.cue.weight, "plain", 1.0, 1.0
        )
    )
    row = torch.arange(16) + 16 * bank.batch.cue
    torch.testing.assert_close(out[4][row], ref.trace["states"][8][:, -1])


def test_affine_reader_cannot_solve_it_alone():
    cfg = job("sync")
    model = sw.build(cfg, "sync")["sync"].eval()
    rows = u.evaluate(cfg, model, (0, 6), 128, 64, 2, 3)
    start = [r for r in rows if r["updates"] == 0]
    assert start and all(r["probe_quartet"] == 0 for r in start)
    assert len(rows) == 2 * (1 + 2) * 2 * 3 * len(u.MARKS)


def test_cli(tmp_path):
    root, out = tmp_path / "night", tmp_path / "out"
    j = job("learned")
    folder = root / j.tag
    folder.mkdir(parents=True)
    n.save_json(
        root / "plan.json", {"code": "x", "keep": True, "jobs": [asdict(j)]}
    )
    n.save_json(folder / "done.json", {})
    model = sw.build(j, "learned")["learned"]
    torch.save({"learned": model.state_dict()}, folder / "weights.pt")
    args = f"--run {root} --out {out} --device cpu --fit 32 --test 16 --words 1 --waits 0 5"
    u.main(args.split())
    first = (out / "scores.csv").read_bytes()
    u.main(args.split())
    assert (out / "scores.csv").read_bytes() == first
    assert (out / "reuse.zip").is_file()
