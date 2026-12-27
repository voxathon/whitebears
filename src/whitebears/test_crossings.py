from dataclasses import asdict, replace

import numpy as np
import pytest
import torch

from whitebears import crossings as cx
from whitebears import overnight as night
from whitebears import railway as rail
from whitebears import switchboard as sw


@pytest.fixture(scope="module", autouse=True)
def threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def shortcut(ep):
    """Choose any terminal reached in two selected edges, ignoring the departure."""
    e = ep.edges.numpy()
    b, n, _ = e.shape
    selected = e[np.arange(b)[:, None], np.arange(n), ep.initial.numpy()]
    incoming = (selected[:, :, None] == np.arange(n)).any(1)
    mask = incoming & (selected >= n)
    return selected[np.arange(b), mask.argmax(1)] - n, mask.sum(1)


@pytest.mark.parametrize("n", [10, 20])
def test_original_leak_and_repair(n):
    cfg = night.Job("scale", 0, "sync", "cpu", nodes=n, terminals=4 if n == 10 else 8)
    for seed in range(5):
        old = rail.generate(
            cfg, np.random.default_rng(4000000001 + seed), n - 3, "hold", 1, batch=128
        )
        pred, matches = shortcut(old)
        assert (matches == 1).all()
        np.testing.assert_array_equal(pred, old.targets[0].numpy())
    for size in (n, 2 * (n - 3)):
        ep, queries = cx.crossings(replace(cfg, nodes=size), 128, 817)
        pred, matches = shortcut(ep)
        assert (matches == 2).all()
        h = size // 2
        _starts, y = queries[h]
        fake = torch.tensor(pred).reshape(128, h + 1, 1).expand_as(y)
        assert cx.measure(fake, y)["both"] == 0
        assert cx.measure(fake, y)["quartet"] == 0
        assert cx.measure(y[:, :1].expand_as(y), y)["quartet"] == 0
        assert cx.measure(y, y)["all_swaps"] == 1
        edges = ep.edges.reshape(128, h + 1, size, 2)
        bits = ep.initial.reshape(128, h + 1, size)
        assert (edges == edges[:, :1]).all()
        assert ((bits[:, 1:] != bits[:, :1]).sum(2) == 2).all()
        assert ((bits[:, 1:] != bits[:, :1]).sum(1) == 1).all()
        for k, (origins, answers) in queries.items():
            for col in (0, 1):
                actual, hops = rail.oracle(
                    ep.edges.numpy(), ep.initial.numpy(), origins[:, col].numpy()
                )
                assert (hops == k).all()
                np.testing.assert_array_equal(
                    actual, answers[:, :, col].flatten().numpy()
                )
            assert (answers[:, -k:] == answers[:, :1].flip(2)).all()


@pytest.mark.parametrize(
    "policy",
    [
        "sync",
        "unit",
        "shuffle",
        "learned",
        "uniform",
        "marginal",
        "addresses",
        "slots4",
        "slots12",
        "stream",
        "tape",
    ],
)
def test_scoring(policy):
    j = night.Job("wiring", 0, policy, "cpu", width=16, depth=14)
    models = sw.build(j, policy)
    ep, _ = cx.crossings(j, 4, 312)
    with torch.inference_mode():
        plans = cx.external(j, models, ep, 4, 18)
        if plans is not None:
            split = plans.unflatten(1, (4, 6))
            assert (split == split[:, :, :1]).all()
    rows = cx.audit(j, {name: m.state_dict() for name, m in models.items()}, 4)
    assert {r["hops"] for r in rows} == ({3, 5} if policy in sw.DENSE else {3, 5, 7})
    for r in rows:
        assert 0 <= r["all_swaps"] <= r["quartet"] <= r["both"] <= r["single"] <= 1


def test_checkpoint_cli(tmp_path):
    root, out = tmp_path / "run", tmp_path / "audit"
    j = night.Job(
        "routing", 0, "shuffle", "cpu", width=16, batch=4, eval_batch=8, steps=1
    )
    folder = root / j.tag
    folder.mkdir(parents=True)
    night.save_json(
        root / "plan.json",
        {"keep": True, "jobs": [asdict(j)], "code": night.fingerprint()},
    )
    assert night.train_one(j, folder, float("inf"), True)

    def files():
        return {p: p.stat().st_mtime_ns for p in root.rglob("*")}

    before = files()
    args = ["--run", str(root), "--out", str(out), "--device", "cpu", "--graphs", "4"]
    cx.main(args)
    cache = out / (j.tag + ".json")
    stamp = cache.stat().st_mtime_ns
    cx.main(args)
    assert stamp == cache.stat().st_mtime_ns
    assert "quartet" in (out / "means.csv").read_text()
    assert before == files()
