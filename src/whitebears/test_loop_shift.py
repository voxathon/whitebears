"""Depth scheduling invariants, paired controls, CLI and held-out interventions."""

import csv
import xml.etree.ElementTree as ET
from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

from whitebears.loop_shift import (
    ARMS,
    TASKS,
    Looped,
    config,
    deliver,
    diagnostics,
    exchange,
    gate_replay,
    generator,
    main,
    sample,
    shuffled_indices,
    timing_replay,
)


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    count = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(count)


@pytest.fixture
def cfg():
    torch.manual_seed(22)
    return config(
        [
            "--width",
            "16",
            "--symbols",
            "5",
            "--loops",
            "4",
            "--depth",
            "8",
            "--batch",
            "8",
            "--eval-batch",
            "8",
        ]
    )


def data(task="late"):
    return sample(task, 8, 5, 3, generator(19, "cpu"), "cpu")


@pytest.mark.parametrize("task", TASKS)
def test_donors_and_targets(task):
    b = data(task)
    assert torch.all(b.target != exchange(b.target))
    for row, y in enumerate(b.target):
        key = b.starts[row, b.cue[row] if task == "late" else 0]
        if task == "late":
            assert torch.equal(b.starts[row], b.starts[row ^ 1])
            assert b.cue[row] == b.cue[row ^ 1]
            assert b.table[row, 0, b.starts[row, 1 - b.cue[row]]] == b.target[row ^ 1]
            assert b.table[row, 0, key] == y
        else:
            assert torch.equal(b.table[row], b.table[row ^ 1])
            for i in [0, 1, 0] if task == "compose" else [0, 0, 0]:
                key = b.table[row, i, key]
            assert key == y


def test_delivery_conserves_messages_and_gradients():
    values = torch.randn(7, 3, 4, 2, 5, requires_grad=True)
    delays = torch.randint(4, values.shape[:-1])
    delays[:3, 0, 0, 0] = torch.tensor([2, 1, 0])
    expected = torch.zeros(10, 3, 4, 2, 5)
    for r in range(7):
        for k in range(4):
            expected[r + k] += values[r].detach() * (delays[r] == k).unsqueeze(-1)
    queue, outputs = [], []
    for msg, idx in zip(values, delays, strict=True):
        due, queue = deliver(queue, msg, F.one_hot(idx, 4))
        outputs.append(due)
    torch.testing.assert_close(torch.stack(outputs + queue), expected)
    torch.stack(outputs).sum().backward()
    ontime = (delays + torch.arange(7)[:, None, None, None] < 7).float()
    torch.testing.assert_close(values.grad, ontime.unsqueeze(-1).expand_as(values))


def test_sync_matches_tied_block(cfg):
    model = Looped(cfg, "pointer", "sync")
    b = data("pointer")
    h = model.encode(b)
    for _ in range(4):
        h, _ = model.block(h)
    torch.testing.assert_close(model(b, 4).logits, model.read(model.norm(h[:, -1])), atol=2e-6, rtol=1e-5)


@pytest.mark.parametrize("arm", ARMS)
@torch.no_grad()
def test_prefix_and_hidden_cue(cfg, arm):
    model = Looped(cfg, "late", arm).eval()
    b = data()
    forced = torch.randint(4, (8, 8, 6, 4)) if arm == "shuffle" else None
    run = model(b, 8, observe=True, forced=forced)
    opposite = model(replace(b, cue=1 - b.cue, target=exchange(b.target)), 8, observe=True, forced=forced)
    torch.testing.assert_close(run.trace["states"][2], opposite.trace["states"][2])
    assert not torch.equal(run.trace["states"][3], opposite.trace["states"][3])
    short = model(replace(b, target=exchange(b.target)), 4, forced=forced)
    torch.testing.assert_close(short.logits, run.trace["predictions"][3])
    torch.testing.assert_close(short.routes, run.routes[:4])
    # The table cannot attend to the query, even across iterations.
    torch.testing.assert_close(run.trace["states"][-1][:, :-1], opposite.trace["states"][-1][:, :-1])


def test_learned_straight_through(cfg):
    model = Looped(cfg, "late", "learned")
    b = data()
    train = model(b, 4)
    F.cross_entropy(train.logits, b.target).backward()
    grad = model.router.weight.grad
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    test = model.eval()(b, 4)
    torch.testing.assert_close(train.logits, test.logits)
    torch.testing.assert_close(test.routes, train.routes)


def test_shuffle_preserves_complete_histories_and_marginals(cfg):
    rng = generator(20, "cpu")
    order = shuffled_indices(8, rng, "cpu")
    assert torch.all(order // 2 != torch.arange(8) // 2)
    routes = Looped(cfg, "late", "learned")(data(), 4).routes
    shuffled = Looped(cfg, "late", "shuffle")(data(), 4, forced=routes[:, order])
    torch.testing.assert_close(shuffled.routes.sort(1).values, routes.sort(1).values)
    torch.testing.assert_close(shuffled.routes[:, order.argsort()], routes)


@pytest.mark.parametrize("arm", ["sync", "lag", "heads"])
@torch.no_grad()
def test_intervention_at_cut_only(cfg, arm):
    b = data()
    model = Looped(cfg, "late", arm)
    normal = model(b, 4, observe=True, cut=2, intervention="capture")
    torch.testing.assert_close(normal.record["h"], normal.trace["states"][2])
    for op in ("erase", "swap"):
        changed = model(b, 4, observe=True, cut=2, intervention=op)
        torch.testing.assert_close(changed.trace["states"][2], normal.record["h"])
        if arm == "sync":
            torch.testing.assert_close(changed.logits, normal.logits)
        else:
            assert not torch.equal(changed.logits, normal.logits)
    stats = diagnostics(normal, b, cfg)
    assert stats[0]["empty"] == {"sync": 0.0, "lag": 1.0, "heads": 0.75}[arm]
    assert sum(row["collision"] for row in stats) == 0


def test_cli_sweep_and_resume(tmp_path):
    out = tmp_path / "sweep"
    args = [
        "--out",
        str(out),
        *[
            "--steps",
            "1",
            "--width",
            "16",
            "--loops",
            "4",
            "--depth",
            "6",
            "--batch",
            "8",
            "--eval-batch",
            "8",
            "--device",
            "cpu",
            "--save",
        ],
    ]
    main(args)
    with (out / "scores.csv").open() as f:
        scores = list(csv.DictReader(f))
    assert len(scores) == len(ARMS) * len(TASKS)
    assert all(row["replay_cost"] for row in scores if row["arm"] == "learned")
    assert len(list(out.rglob("*.pt"))) == len(scores)
    assert (out / "paired.csv").exists()
    for task in TASKS:
        assert len(ET.parse(out / f"{task}.svg").findall(".//{*}polyline")) == 2 * len(ARMS)
    stamp = (out / "late_s0_shuffle" / "train.jsonl").stat().st_mtime_ns
    main([*args, "--resume"])
    assert stamp == (out / "late_s0_shuffle" / "train.jsonl").stat().st_mtime_ns
    with pytest.raises(ValueError, match="mismatch"):
        main([*args, "--resume", "--steps", "2"])


def test_retime_preserves_gates_and_histograms():
    routes = torch.randint(4, (8, 16, 5, 4))
    shuffled = timing_replay(routes, torch.randperm(16))
    r = torch.arange(8)[:, None, None, None]
    assert torch.equal(routes + r >= 8, shuffled + r >= 8)
    assert torch.equal(routes.sort(1).values, shuffled.sort(1).values)
    assert (routes != shuffled).any()


@torch.no_grad()
def test_sealed_query_cannot_reread_table(cfg):
    cfg.seal = True
    b = data()
    for arm in ARMS:
        model = Looped(cfg, "late", arm)
        # Only delayed messages see table data before the seal. Erasing them
        # at the cut must make the paired views indistinguishable.
        forced = torch.full((4, 8, 6, 4), 2)
        run = model(b, 4, forced=forced, cut=2, intervention="erase", observe=True)
        torch.testing.assert_close(run.logits, exchange(run.logits))
        assert run.trace["maps"][2][:, :, -1].eq(1).all()
        assert not torch.equal(model(b, 4, forced=forced).logits, run.logits)


def test_teaching_smoke(tmp_path):
    main(
        [
            "--out",
            str(tmp_path / "teaching"),
            *[
                "--tasks",
                "compose",
                "pointer",
                "--arms",
                "learned",
                "--steps",
                "1",
                "--width",
                "16",
                "--loops",
                "3",
                "--depth",
                "4",
                "--batch",
                "8",
                "--eval-batch",
                "8",
                "--device",
                "cpu",
                "--teach-hops",
            ],
        ]
    )


def test_gate_replay_only_flips_deadline_status():
    routes = torch.randint(4, (7, 10, 3, 2))
    order = torch.randperm(10)
    replay = gate_replay(routes, order)
    r = torch.arange(7)[:, None, None, None]
    assert torch.equal(replay + r < 7, routes[:, order] + r < 7)
    assert torch.equal(replay != routes, (routes + r < 7) != (routes[:, order] + r < 7))
