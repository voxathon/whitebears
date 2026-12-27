"""Independent route walks, causal checks and end-to-end railway tests."""

import csv
from dataclasses import replace

import numpy as np
import pytest
import torch

from whitebears.railway import (
    ARMS,
    CASES,
    Railway,
    config,
    generate,
    main,
    oracle,
    recovery,
    run,
    segment,
)


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


@pytest.fixture
def cfg():
    torch.manual_seed(23)
    args = config(
        ["--device", "cpu", "--width", "16", "--nodes", "10", "--batch", "14", "--terminals", "4"]
    )
    args.view = "sealed"
    return args


def episode(cfg, case):
    return generate(cfg, np.random.default_rng(17), np.arange(cfg.batch) % 7 + 1, case, 18, (4, 12, 15))


@pytest.mark.parametrize("case", CASES)
def test_episodes(cfg, case):
    ep = episode(cfg, case)
    assert ep.hops[0].tolist() == (np.arange(cfg.batch) % 7 + 1).tolist()
    for i in range(cfg.batch):
        edges = ep.edges[i].tolist()
        switch = ep.initial[i].tolist()
        start = ep.start[i].item()
        assert all(left != right for left, right in edges)
        # Acyclic even for unselected branches.
        seen = set()

        def visit(node, path, edges=edges, seen=seen):
            if node >= cfg.nodes or node in seen:
                return
            assert node not in path
            for child in edges[node]:
                visit(child, path | {node})
            seen.add(node)

        for node in range(cfg.nodes):
            visit(node, set())
        for t in range(len(ep.targets)):
            if t in ep.events:
                msg, address = ep.events[t]
                start = address[i].item()
                for j, value in enumerate(msg[i].tolist()):
                    if value >= 0:
                        switch[j] = value
            pos = start
            hops = 0
            while pos < cfg.nodes:
                pos = edges[pos][switch[pos]]
                hops += 1
            assert ep.targets[t, i].item() == pos - cfg.nodes
            assert ep.hops[t, i].item() == hops
    changed = case in ("active", "multi", "depart")
    assert ((ep.targets[4] != ep.targets[0]) == changed).all()
    assert torch.equal(ep.targets[-1], ep.targets[0])


def test_oracle_rejects_cycles():
    with pytest.raises(ValueError, match="cycles"):
        oracle(np.zeros((1, 1, 2), int), np.zeros((1, 1), int), np.array([0]))


def test_latent_counterfactual(cfg):
    a, b = episode(cfg, "latent"), episode(cfg, "control")
    assert torch.equal(a.edges, b.edges) and torch.equal(a.initial, b.initial)
    assert torch.equal(a.start, b.start)
    for t in a.events:
        x, y = a.events[t], b.events[t]
        assert torch.equal(x[1], y[1])
        assert ((x[0] != y[0]).sum(1) == int(t == 4)).all()
    assert torch.equal(a.targets[:12], b.targets[:12])
    assert (a.targets[12:15] != b.targets[12:15]).all()
    assert torch.equal(a.targets[15:], b.targets[15:])


@pytest.mark.parametrize("view", ["open", "sealed"])
def test_no_lookahead_or_oracle_input(cfg, view):
    cfg.view = view
    m = Railway(cfg, "learned")
    a, b = episode(cfg, "latent"), episode(cfg, "control")
    assert (m.initial(a).switches is None) == (view == "sealed")
    x, r = run(m, a)
    y, s = run(m, b)
    torch.testing.assert_close(x[:4], y[:4])
    torch.testing.assert_close(r[:4], s[:4])
    shuffled = replace(a, targets=a.targets.flip(1), hops=a.hops.flip(1))
    torch.testing.assert_close(run(m, shuffled)[0], x)
    x[-1].square().mean().backward()
    grad = m.router.weight.grad
    assert torch.isfinite(grad).all() and grad.norm() > 0


def test_delay_and_update_do_not_reset_pending_state(cfg):
    m = Railway(cfg, "lag")
    ep = episode(cfg, "active")
    state = m.initial(ep)
    for _ in range(4):
        state, _, _ = m.step(state, ep.edges)
    cleared = replace(state, queue=[torch.zeros_like(q) for q in state.queue])
    a, _, _ = m.step(state, ep.edges, ep.events[4])
    b, _, _ = m.step(cleared, ep.edges, ep.events[4])
    assert not torch.allclose(a.h, b.h)


def test_distance_bounds_information(cfg):
    # A fork two or more edges away cannot affect the current readout in one loop.
    ep = episode(cfg, "hold")
    m = Railway(cfg, "sync")
    far = ep.start.clone()
    rows = torch.arange(cfg.batch)
    live = ep.hops[0] >= 3
    for _ in range(2):
        far[live] = ep.edges[rows[live], far[live], ep.initial[rows[live], far[live]]]
    # Inactive tracks can be physical shortcuts to the same junction.
    live &= (ep.edges[rows, ep.start] != far[:, None]).all(1)
    assert live.any()
    altered = ep.initial.clone()
    altered[rows[live], far[live]] = 1 - altered[rows[live], far[live]]
    a = run(m, ep)[0]
    b = run(m, replace(ep, initial=altered))[0]
    torch.testing.assert_close(a[0, live], b[0, live])
    assert not torch.allclose(a[1, live], b[1, live])


def test_metrics():
    ok = np.array([[1, 1, 0], [0, 1, 0], [1, 1, 0], [0, 1, 0]], bool)
    r = segment(ok, 1, 4)
    assert r["first_hit"] == 1.5 and r["unbroken_if_correct"] == 0.5
    assert r["first_streak"] == 2 and r["regained"] == 0
    assert segment(ok, 0, 4)["regained"] == 1
    assert r["censored_latency"] == pytest.approx(7 / 3)
    assert recovery(np.ones_like(ok), ok, 1) == {"damaged": 2, "recovered": 0.5, "recovered_at_end": 0}


@pytest.mark.parametrize("loss", ["random", "final"])
def test_cli(tmp_path, loss):
    folder = tmp_path / "pilot"
    argv = [
        "--out",
        str(folder),
        "--loss",
        loss,
        "--arms",
        *ARMS,
        *[
            "--views",
            "sealed",
            "open",
            "--device",
            "cpu",
            "--steps",
            "1",
            "--batch",
            "4",
            "--eval-batch",
            "4",
            "--nodes",
            "6",
            "--train-hops",
            "2",
            "--width",
            "8",
            "--loops",
            "2",
            "--depth",
            "10",
            "--save",
        ],
    ]
    main(argv)
    with (folder / "scores.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(list(folder.rglob("*.pt"))) == len(ARMS) * 2
    assert sum(r["case"] == "latent_4" for r in rows) == len(ARMS) * 2
    sub = folder / "sealed_s0_shuffle"
    assert (sub / "frontier.csv").exists()
    assert "/*DATA*/" not in (sub / "replay.html").read_text(encoding="utf-8")
    before = (sub / "train.jsonl").stat().st_mtime_ns
    main([*argv, "--resume"])
    assert before == (sub / "train.jsonl").stat().st_mtime_ns
    with pytest.raises(ValueError, match="configuration"):
        main([*argv, "--steps", "2", "--resume"])
