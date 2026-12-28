from dataclasses import replace

import pytest

from . import dispatch_vm as vm


def test_online_cannot_see_future():
    p, _ = vm.generate(21)
    machines = [vm.Machine(p, b) for b in vm.OUTCOMES]
    for _ in range(p.reveal):
        actions = [vm.decide(m, "oracle", vm.Oracle(p)) for m in machines]
        assert len(set(actions)) == 1
        for m, a in zip(machines, actions):
            assert m.visible is None
            m.step(a)
    assert len({m.visible for m in machines}) == 4


def test_latency_cross_edge_and_obsolete():
    p, _ = vm.generate(1)
    p = replace(p, latency=(2,) * 8, reveal=3, deadline=7, cross=(True, False))
    m = vm.Machine(p, (0, 1))
    m.step(0)
    with pytest.raises(ValueError):
        m.step(1)
    m.step(4)
    assert 1 not in m.ready()
    m.step(6)
    assert 5 not in m.ready() and 1 not in m.ready()
    m.step(vm.IDLE)
    m.step(1)
    m.step(7)
    m.step(vm.IDLE)
    x = ((p.words[0] ^ p.words[2]) * 17) & 255
    y = ((p.words[1] ^ p.words[8]) * 17 + 6) & 255
    assert m.result() == (((x + p.words[3]) ^ y) & 255, (y + p.words[9]) & 255)
    assert m.metrics()["obsolete"] == 1


def test_exhaustive_including_idle():
    # Enumerate all legal first choices, including deliberate bubbles, then
    # all possible continuations after a reveal at tick one. No DP shortcut.
    p = vm.Program(
        (3, 1, 1, 2, 1, 1, 2, 1), 1, 5, (3, 1), (False, False), tuple(range(10))
    )

    def search(m):
        if m.t == p.deadline:
            return int(m.metrics()["success"])
        values = []
        for j in set(m.ready() + [vm.IDLE]):
            nxt = vm.Machine(p, m._event)
            nxt.t, nxt.finish, nxt.values = m.t, m.finish, m.values.copy()
            nxt.step(j)
            values.append(search(nxt))
        return max(values)

    results = []
    for j in (0, 2, 4, 6, vm.IDLE):
        score = 0
        for bits in vm.OUTCOMES:
            m = vm.Machine(p, bits)
            m.step(j)
            score += p.mass(bits) * search(m)
        results.append(score)
    assert vm.Oracle(p).solve()[0] == max(results)


@pytest.mark.parametrize("world", vm.WORLDS)
def test_planner_bounds(world):
    scores = vm.benchmark(10, world=world)
    assert (
        max(scores[k] for k in ("reactive", "fifo", "greedy", "random"))
        <= scores["online"]
        <= scores["clairvoyant"]
        <= 1
    )
    if world == "predictable":
        assert scores["online"] == scores["clairvoyant"]
