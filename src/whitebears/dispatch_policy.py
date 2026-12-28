"""Imitation on online-optimal VM schedules, evaluation under the model's own actions."""

from __future__ import annotations

import random
from statistics import mean

import torch
import torch.nn.functional as F
from torch import nn

from . import dispatch_vm as vm
from .dispatch_core import ROUTE, Core, Trace, borrow, route_stats, undelay

STEPS = 8
FEATURES = 21


def observe(machine):
    """All public signals. The two output values and the future event are absent."""
    p, t, bits = machine.p, machine.t, machine.visible
    ready = set(machine.ready()) if t < p.deadline else {vm.IDLE}
    rows = []
    for i, finish in enumerate(machine.finish):
        stream, branch, stage = i // 4, i // 2 % 2, i % 2
        other = 1 - stream
        prob = p.odds[stream] / 4
        if branch == 0:
            prob = 1 - prob
        live = bits is None or bits[stream] == branch
        parent = machine.finish[i - stage]
        need = p.cross[stream] and stage == 1
        cross = (
            machine.finish[4 * other + 2 * bits[other]]
            if need and bits is not None
            else -1
        )
        rows.append(
            [
                stream,
                branch,
                stage,
                p.latency[i] / 3,
                p.latency[i ^ 1] / 3,
                int(p.cross[stream]),
                int(p.cross[other]),
                prob,
                int(live),
                int(bits is not None),
                int(i in ready),
                int(finish >= 0),
                int(0 <= finish <= t),
                max(0, finish - t) / 3,
                int(0 <= parent <= t),
                int(need and 0 <= cross <= t),
                t / STEPS,
                (p.deadline - t) / STEPS,
                max(0, p.reveal - t) / 4,
                p.priority(i, bits) / 24,
                int(t + p.latency[i] <= p.deadline),
            ]
        )
    return rows, [j in ready for j in range(9)]


def example(seed):
    p, bits = vm.generate(seed)
    oracle = vm.Oracle(p)
    m = vm.Machine(p, bits)
    x, legal, target = [], [], []
    for t in range(STEPS):
        row, mask = observe(m)
        x.append(row)
        legal.append(mask)
        if t >= p.deadline:
            target.append(-100)
            continue
        j = vm.decide(m, "oracle", oracle)
        target.append(j if sum(mask) > 1 else -100)
        m.step(j)
    return x, legal, target


def dataset(count, first=100000):
    data = [example(first + i) for i in range(count)]
    return tuple(
        torch.tensor(rows, dtype=dtype)
        for rows, dtype in zip(
            zip(*data), [torch.float32, torch.bool, torch.long], strict=True
        )
    )


def choose_batch(data, size, generator):
    indices = torch.randint(
        len(data[0]), (size,), device=data[0].device, generator=generator
    )
    return tuple(v.index_select(0, indices).transpose(0, 1) for v in data)


class Policy(nn.Module):
    def __init__(self, width, heads, arm):
        super().__init__()
        self.input = nn.Linear(FEATURES, width)
        self.score = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))
        self.core = Core(width, heads, STEPS, arm)

    def tick(self, x, legal, h, trace, forced, generator, observe_motion=False):
        inp = self.input(x)
        h = self.core.step(
            inp if h is None else h + inp,
            trace,
            forced=forced,
            generator=generator,
            observe=observe_motion,
        )
        logits = F.pad(self.score(h).squeeze(-1), (0, 1))
        return h, logits.masked_fill(~legal, -torch.inf)

    def forward(self, batch, forced=None, generator=None):
        x, legal, target = batch
        h, trace = None, Trace()
        predictions = []
        for t in range(STEPS):
            h, logits = self.tick(
                x[t],
                legal[t],
                h,
                trace,
                None if forced is None else forced[t],
                generator,
            )
            predictions.append(logits)
        pred = torch.stack(predictions)
        loss = F.cross_entropy(pred.flatten(0, 1).float(), target.flatten())
        return loss, trace


def stack_routes(trace):
    return torch.stack(trace.routes) if trace.routes[0] is not None else None


@torch.inference_mode()
def rollout(model, programs, forced=None, seed=199):
    device = next(model.parameters()).device
    g = torch.Generator(device=device).manual_seed(seed)
    machines = [vm.Machine(p, bits) for p, bits in programs]
    h, trace = None, Trace()
    for t in range(STEPS):
        x, mask = zip(*(observe(m) for m in machines))
        h, logits = model.tick(
            torch.tensor(x, dtype=torch.float32, device=device),
            torch.tensor(mask, dtype=torch.bool, device=device),
            h,
            trace,
            None if forced is None else forced[t],
            g,
            True,
        )
        for m, j in zip(machines, logits.argmax(-1).tolist(), strict=True):
            if t < m.p.deadline:
                m.step(j)
    metrics = [m.metrics() for m in machines]
    row = {k: mean(a[k] for a in metrics) for k in metrics[0]}
    routes = stack_routes(trace)
    row.update(route_stats(routes, model.core.delay, model.core.arm))
    return row, routes, trace


def evaluate(model, programs, donor=None):
    forced = borrow(rollout(donor, programs)[1]) if donor is not None else None
    row, routes, trace = rollout(model, programs, forced)
    if routes is not None:
        row["immediate_success"] = rollout(model, programs, torch.zeros_like(routes))[
            0
        ]["success"]
    if model.core.arm == "dispatch":
        row["undelay_success"] = rollout(
            model, programs, undelay(routes, model.core.delay)
        )[0]["success"]
    if model.core.arm in ROUTE:
        row["borrow_success"] = rollout(model, programs, borrow(routes))[0]["success"]
    row["rms"] = float(trace.motion[-1][0])
    return row


def controls(programs):
    """Use exactly the event draws seen by neural rollouts."""
    totals = []
    for i, (p, bits) in enumerate(programs):
        planner = vm.Oracle(p)
        row = {"possible": planner.solve(bits=bits)[0] / 16}
        for name in ("random", "fifo", "reactive", "greedy", "oracle"):
            m = vm.Machine(p, bits)
            rng = random.Random(1700 + i)
            for _ in range(p.deadline):
                m.step(vm.decide(m, name, planner, rng))
            row[name] = m.metrics()["success"]
        totals.append(row)
    return {k: mean(d[k] for d in totals) for k in totals[0]}
