"""Two-stream speculative issue VM. Pure Python so planning needs no GPU."""

from __future__ import annotations

import argparse
import random
from dataclasses import dataclass
from itertools import product
from statistics import mean

# Job id = stream * 4 + branch * 2 + stage. Each alternative is a
# two-instruction chain. Completion timestamps, not data, determine readiness.
EMPTY = (-1,) * 8
IDLE = 8
OUTCOMES = tuple(product(range(2), repeat=2))
WORLDS = ("mixed", "blind", "predictable", "serial", "parallel")


@dataclass(frozen=True)
class Program:
    latency: tuple[int, ...]
    reveal: int
    deadline: int
    odds: tuple[int, int]  # probability numerator for branch one, denominator 4
    cross: tuple[bool, bool]  # last op also needs the other selected first op
    words: tuple[int, ...]  # two input bytes then eight immediates

    def mass(self, bits):
        a, b = (p if bit else 4 - p for p, bit in zip(self.odds, bits, strict=True))
        return a * b

    def ready(self, t, finish, bits):
        """All events at t precede this issue. Only one issue slot per tick."""
        result = []
        for j, done in enumerate(finish):
            if done >= 0:
                continue
            s = j // 4
            if bits is not None and j // 2 % 2 != bits[s]:
                continue
            if j % 2:
                if not 0 <= finish[j - 1] <= t:
                    continue
                if self.cross[s]:
                    if bits is None:
                        continue
                    other = 4 * (1 - s) + 2 * bits[1 - s]
                    if not 0 <= finish[other] <= t:
                        continue
            result.append(j)
        return result or [IDLE]

    def issue(self, t, finish, job):
        if job == IDLE:
            return finish
        return finish[:job] + (t + self.latency[job],) + finish[job + 1 :]

    def priority(self, j, bits):
        if j == IDLE:
            return 0
        p = self.odds[j // 4]
        likelihood = 4 if bits is not None else (p if j // 2 % 2 else 4 - p)
        return likelihood * (
            self.latency[j] + (self.latency[j + 1] if j % 2 == 0 else 0)
        )

    def compute(self, j, values, bits):
        s = j // 4
        if j % 2 == 0:
            return ((self.words[s] ^ self.words[j + 2]) * 17 + j) & 255
        value = values[j - 1] + self.words[j + 2]
        if self.cross[s]:
            value ^= values[4 * (1 - s) + 2 * bits[1 - s]]
        return value & 255

    def expected(self, bits):
        data = [None] * 8
        for stage in (0, 1):
            for j in selected(bits):
                i = j - 1 + stage
                data[i] = self.compute(i, data, bits)
        return tuple(data[j] for j in selected(bits))


def selected(bits):
    return 1 + 2 * bits[0], 5 + 2 * bits[1]


def generate(seed, world="mixed"):
    """Common random numbers across regimes. Incoming data determine the branch."""
    if world not in WORLDS:
        raise ValueError(world)
    rng = random.Random(seed)
    latency = tuple(rng.randint(1, 3) for _ in range(8))
    reveal = rng.randint(2, 4)
    deadline = rng.randint(6, 8)
    odds = tuple(rng.choice((1, 3)) for _ in range(2))
    cross = tuple(rng.random() < 0.4 for _ in range(2))
    words = tuple(rng.randrange(256) for _ in range(10))
    signal = tuple(rng.randrange(256) for _ in range(2))
    if world == "blind":
        odds = (2, 2)
    if world == "predictable":
        odds = tuple(4 * (i == 3) for i in odds)
    if world == "serial":
        cross = (True, True)
    if world == "parallel":
        cross = (False, False)
    bits = tuple(int((v & 3) < p) for v, p in zip(signal, odds))
    return Program(latency, reveal, deadline, odds, cross, words), bits


class Oracle:
    """Bellman recursion over issue slots. Values in sixteenths, exact integers.

    Before revelation, maximize the expectation over joint futures, with a
    different continuation allowed only after the event. Clairvoyance gives
    the scheduler advance knowledge but never unlocks a physical input early.
    """

    def __init__(self, program):
        self.p = program
        self.cache = {}

    def solve(self, t=0, finish=EMPTY, bits=None):
        p = self.p
        if bits is None and t == p.reveal:
            return sum(
                p.mass(b) * self.solve(t, finish, b)[0] for b in OUTCOMES
            ) // 16, ()
        if bits is not None:
            a, b = selected(bits)
            if finish[a] >= 0 and finish[b] >= 0:
                return (16 if max(finish[a], finish[b]) <= p.deadline else 0), ()
            if t >= p.deadline:
                return 0, ()
        key = t, finish, bits
        if key in self.cache:
            return self.cache[key]
        legal = p.ready(t, finish, bits if t >= p.reveal else None)
        # Issuing unrelated alternatives is dominated for a clairvoyant planner.
        if bits is not None and t < p.reveal:
            legal = [j for j in legal if j != IDLE and j // 2 % 2 == bits[j // 4]] or [
                IDLE
            ]
        choices = [
            (self.solve(t + 1, p.issue(t, finish, j), bits)[0], j) for j in legal
        ]
        best = max(v for v, _ in choices)
        actions = tuple(j for v, j in choices if v == best)
        self.cache[key] = best, actions
        return best, actions

    def ceiling(self):
        return sum(self.p.mass(b) * self.solve(bits=b)[0] for b in OUTCOMES) / 256


class Machine:
    def __init__(self, p, bits):
        self.p = p
        self._event = bits
        self.finish = EMPTY
        self.values = [None] * 8
        self.t = 0

    @property
    def visible(self):
        return self._event if self.t >= self.p.reveal else None

    def ready(self):
        return self.p.ready(self.t, self.finish, self.visible)

    def step(self, j):
        if self.t >= self.p.deadline or (j != IDLE and j not in self.ready()):
            raise ValueError(f"illegal issue {j} at tick {self.t}")
        if j != IDLE:
            self.values[j] = self.p.compute(j, self.values, self.visible)
            self.finish = self.p.issue(self.t, self.finish, j)
        self.t += 1

    def result(self):
        if self.t != self.p.deadline:
            raise ValueError("score only at deadline")
        return tuple(
            self.values[j] if 0 <= self.finish[j] <= self.t else None
            for j in selected(self.visible)
        )

    def metrics(self):
        outputs = self.result()
        ref = self.p.expected(self.visible)
        issued = [j for j, t in enumerate(self.finish) if t >= 0]
        waste = sum(j // 2 % 2 != self.visible[j // 4] for j in issued)
        return {
            "success": int(outputs == ref),
            "fraction": sum(a == b for a, b in zip(outputs, ref)) / 2,
            "issued": len(issued),
            "obsolete": waste,
        }


def decide(m, policy, oracle=None, rng=None):
    legal = m.ready()
    if policy == "reactive":
        if m.visible is None:
            return IDLE
        policy = "greedy"
    if policy == "fifo":
        return legal[0]
    if policy == "random":
        return rng.choice(legal)
    if policy == "oracle":
        _, best = oracle.solve(m.t, m.finish, m.visible)
        legal = best or legal
    elif policy != "greedy":
        raise ValueError(policy)
    return max(legal, key=lambda j: m.p.priority(j, m.visible))


def benchmark(count=256, first=610000, world="mixed"):
    rows = []
    for seed in range(first, first + count):
        p, _ = generate(seed, world)
        planner = Oracle(p)
        row = {"online": planner.solve()[0] / 16, "clairvoyant": planner.ceiling()}
        for policy in ("fifo", "greedy", "random", "reactive", "oracle"):
            value = 0
            for bits in OUTCOMES:
                if not p.mass(bits):
                    continue
                m = Machine(p, bits)
                rng = random.Random(seed + 80000)
                for _ in range(p.deadline):
                    m.step(decide(m, policy, planner, rng))
                value += p.mass(bits) * m.metrics()["success"] / 16
            row[policy] = value
        if row.pop("oracle") != row["online"]:
            raise AssertionError("planner/executor disagreement")
        rows.append(row)
    return {k: mean(r[k] for r in rows) for k in rows[0]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=256)
    args = parser.parse_args()
    for world in WORLDS:
        print(world, benchmark(args.count, world=world), flush=True)
