"""Scientific controls and overnight recovery, all runnable without a GPU."""

import json
import zipfile
from dataclasses import asdict, replace

import numpy as np
import pytest
import torch

from whitebears import overnight as night
from whitebears import railway
from whitebears import switchboard as sw


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    prior = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(prior)


@pytest.fixture
def cfg():
    return night.Job(
        "routing",
        0,
        "shuffle",
        "cpu",
        batch=8,
        eval_batch=8,
        nodes=7,
        terminals=4,
        width=16,
        train_hops=2,
        loops=4,
        depth=20,
        steps=3,
    )


def test_plan():
    jobs = night.plan(night.arguments([]))
    assert len(jobs) == len({j.tag for j in jobs})
    assert len(jobs) == len({replace(j, suite="") for j in jobs})
    assert {j.suite for j in jobs} == set(night.SUITES)
    assert all(j.depth > 4 * j.loops and j.train_hops <= j.nodes - 3 for j in jobs)
    assert {j.policy for j in jobs} >= sw.DENSE | sw.DONOR | sw.MODS | sw.RANDOM
    assert jobs[0].policy == "sync" and jobs[1].policy == "unit"


@pytest.mark.parametrize("policy", ["shuffle", "scramble", "marginal"])
def test_permutation_preserves_head_counts_and_avoids_twins(cfg, policy):
    shape = (9, 8, 3, 4)
    ids = torch.arange(8).view(1, 8, 1, 1).expand(shape)
    out = sw.schedule(policy, shape, cfg, sw.gen(31, "cpu"), ids, True)
    assert (out // 2 != ids // 2).all()
    donor = torch.randint(4, shape)
    out = sw.schedule(policy, shape, cfg, sw.gen(91, "cpu"), donor, True)
    assert torch.equal(out.flatten(0, 1).sort(0).values, donor.flatten(0, 1).sort(0).values)
    if policy != "marginal":
        assert torch.equal(out.sort(1).values, donor.sort(1).values)
    if policy == "shuffle":
        assert torch.equal(
            out, donor[:, sw.schedule(policy, shape, cfg, sw.gen(91, "cpu"), ids, True)[0, :, 0, 0]]
        )


def test_matched_drop(cfg):
    donor = torch.randint(4, (6, 8, 4, 4))

    def schedule(policy):
        return sw.schedule(policy, donor.shape, cfg, sw.gen(7, "cpu"), donor, True)

    source = schedule("shuffle")
    dropped = schedule("matched_drop")
    assert torch.equal(source + torch.arange(6)[:, None, None, None] >= 6, dropped == -1)
    assert (dropped <= 0).all()


@pytest.mark.parametrize("policy", sorted(sw.DENSE))
def test_unwired_no_topology_reread(cfg, policy):
    m = sw.build(cfg, policy)[policy].eval()
    ep = railway.generate(cfg, np.random.default_rng(1), 2, "latent", 12, (4, 8))
    state = m.initial(ep)
    a = m.step(state, ep.edges)
    b = m.step(state, None)
    torch.testing.assert_close(a[0].h, b[0].h)
    if policy.startswith("slots"):
        assert a[0].h.size(1) == int(policy[5:])
    x = sw.rail_forward(m, ep)[0]
    y = sw.rail_forward(m, replace(ep, targets=ep.targets.flip(1), hops=ep.hops.flip(1)))[0]
    torch.testing.assert_close(x, y)


def test_unit_preserves_queue(cfg):
    m = sw.build(replace(cfg, bound=1), "lag")["lag"]
    ep = railway.generate(cfg, np.random.default_rng(4), 2, "active", 12, (4, 8))
    state = m.initial(ep)
    for i in range(7):
        state, _, _ = m.step(state, ep.edges, ep.events.get(i))
        torch.testing.assert_close(state.h.square().mean(-1), torch.ones_like(state.h[..., 0]))
        assert state.queue[0].abs().sum() > 0


def test_paired_aggregation_only_matching_cells(cfg):
    def row(j, n):
        return {**asdict(j), "key": j.key, "hold_train": n}

    a = replace(cfg, policy="sync")
    rows = [row(cfg, 0.9), row(a, 0.4), row(replace(cfg, seed=1), 1.0), row(replace(a, seed=2), 0.0)]
    _, comp = night.aggregate(rows)
    comp = [r for r in comp if r["factor"] == "sync"]
    assert len(comp) == 1 and comp[0]["n"] == 1
    assert comp[0]["mean_delta"] == pytest.approx(0.5)


def test_resume_is_exact_cpu(tmp_path, cfg):
    a, b = [tmp_path / k for k in ("interrupted", "control")]
    a.mkdir()
    b.mkdir()
    assert not night.train_one(cfg, a, 0, True)
    assert (a / "progress.pt").exists()
    assert night.train_one(cfg, a, float("inf"), True)
    assert night.train_one(cfg, b, float("inf"), True)
    for file in ["train.json", "curves.csv"]:
        assert (a / file).read_bytes() == (b / file).read_bytes()
    left, right = [torch.load(path / "weights.pt", weights_only=True) for path in (a, b)]
    for name in left:
        for key, value in left[name].items():
            assert torch.equal(value, right[name][key])
    assert not (a / "progress.pt").exists()


def test_parent_cli(tmp_path):
    path = tmp_path / "suite"
    args = ["--smoke", "--only", "scale", "--out", str(path), "--device", "cpu"]
    assert night.main(args) == 0
    with zipfile.ZipFile(path / "share.zip") as z:
        assert "REPORT.md" in z.namelist()
        assert not any(file.endswith(".pt") for file in z.namelist())
        assert z.testzip() is None
    before = list(path.glob("*/done.json"))
    assert len(before) == len(json.loads((path / "plan.json").read_text())["jobs"])
    stamp = before[0].stat().st_mtime_ns
    assert night.main(args) == 0
    assert before[0].stat().st_mtime_ns == stamp
    with pytest.raises(ValueError, match="plan"):
        night.main([*args, "--seeds", "2"])


def test_renaming_moves_delayed_messages_with_nodes(cfg):
    a, b, perm = sw.unplanted(cfg, 79)
    torch.testing.assert_close(a.targets, b.targets)
    for ep in (a, b):
        y, _ = railway.oracle(ep.edges.numpy(), ep.initial.numpy(), ep.start.numpy())
        np.testing.assert_array_equal(y, ep.targets[0].numpy())
    m = sw.build(cfg, "sync")["sync"]
    forced = torch.randint(4, (len(a.targets), cfg.eval_batch, cfg.nodes, cfg.heads))
    new = forced.gather(2, perm[None, :, :, None].expand_as(forced))
    torch.testing.assert_close(sw.rail_forward(m, a, forced)[0], sw.rail_forward(m, b, new)[0])


def test_halt_uses_first_threshold_not_answer():
    logits = torch.tensor([[[5.0, 0.0]], [[0.0, 10.0]], [[0.0, 10.0]]])
    values = {}
    sw.hold_metrics(values, [], logits, torch.ones((3, 1), dtype=torch.long), 2, "hold")
    assert values["hold_halt95_acc"] == 0
    assert values["hold_halt95_loops"] == 1
    assert values["hold_end"] == 1
