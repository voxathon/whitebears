"""Matched trajectories after a readout. No token or loss is injected during silence."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .stream_lm import DELAYS, State, borrow

LN2 = math.log(2)


@dataclass(frozen=True)
class Audit:
    batch: int = 96
    prefix: int = 64
    length: int = 512
    silence: int = 2048
    generate: int = 256
    fork: int = 32


def checkpoints(n):
    values = {0, n}
    x = 1
    while x < n:
        values.add(x)
        x *= 2
    return sorted(values)


def bpb(logits, target):
    return F.cross_entropy(logits.flatten(0, -2), target.flatten()) / LN2


def entropy(p):
    return -torch.special.xlogy(p, p).sum(-1) / LN2


def js(a, b):
    p, q = a.softmax(-1), b.softmax(-1)
    return (
        (entropy(0.5 * (p + q)) - 0.5 * (entropy(p) + entropy(q))).mean().clamp_min(0)
    )


def geometry(x):
    # Effective rank by eigenspectrum of the centered sample Gram matrix.
    x = x.flatten(1).float()
    centered = x - x.mean(0)
    rms = centered.square().mean().sqrt()
    gram = (centered @ centered.T).double().cpu()
    eig = torch.linalg.eigvalsh(gram).clamp_min(0)
    rank = float(2 ** entropy(eig / eig.sum())) if eig.sum() > 0 else 0.0
    return rank, float(rms)


def delta(x, y):
    return (x - y).float().square().mean().sqrt()


def snapshot(model, s, target, prev, two):
    logits = model.logits(s.h[:, 0])
    p = logits.softmax(-1)
    rank, spread = geometry(s.h)
    joint = torch.cat((s.h.flatten(1), s.pending.flatten(1)), dim=1)
    jrank, jspread = geometry(joint)
    centered = s.h - s.h.mean(1, keepdim=True)
    return {
        "next_bpb": float(bpb(logits, target)),
        "rank": rank,
        "spread": spread,
        "joint_rank": jrank,
        "joint_spread": jspread,
        "slot_spread": float(centered.square().mean().sqrt()),
        "motion": float(delta(s.h, prev.h)) if prev is not None else None,
        "lag2_motion": float(delta(s.h, two.h)) if two is not None else None,
        "queue_rms": float(s.pending.square().mean().sqrt()),
        "entropy_bits": float(entropy(p).mean()),
        "context_js_bits": float((entropy(p.mean(0)) - entropy(p).mean()).clamp_min(0)),
        "distinct_argmax": int(logits.argmax(-1).unique().numel()),
    }


def update(models, states, inputs, mode="live"):
    """The donor is a separate lane of the learned model in this same world."""
    out, routes = {}, {}
    for name, m in models.items():
        forced = borrow(routes["learned"]) if name == "shuffle" else None
        byte = None if inputs is None else inputs[name]
        if mode == "immediate":
            forced = torch.zeros(
                (len(states[name].h), m.slots, 4),
                device=states[name].h.device,
                dtype=torch.long,
            )
        out[name], routes[name] = m.tick(states[name], byte, forced)
    return out, routes


def common(models, byte):
    return {k: byte for k in models}


def inject(models, states, inputs, mode="live"):
    ticks = next(iter(models.values())).ticks
    for t in range(ticks):
        states, _ = update(models, states, inputs if t == 0 else None, mode)
    return states


def intervene(model, state, mode):
    cold = model.start(len(state.h))
    if mode == "erase":
        return state.clear()
    if mode == "swap":
        return state.swap()
    if mode == "workspace":
        return State(cold.h, state.pending)
    if mode == "reset":
        return cold
    return state


def forks(models, states, tail, n, rows):
    # All forks see exactly the same true suffix. Only the boundary is cut,
    # except for the named ongoing interventions.
    live_routes, live = {}, {}
    for mode in (
        "live",
        "erase",
        "swap",
        "workspace",
        "reset",
        "clear_each",
        "immediate",
        "borrow",
    ):
        current = {k: intervene(m, states[k], mode) for k, m in models.items()}
        outputs = defaultdict(list)
        for i in range(n):
            if mode == "clear_each":
                current = {k: s.clear() for k, s in current.items()}
            if mode == "borrow":
                for t in range(next(iter(models.values())).ticks):
                    inp = common(models, tail[:, i]) if t == 0 else None
                    recorded = live_routes[i, t]
                    current = {
                        k: m.tick(
                            current[k],
                            None if inp is None else inp[k],
                            borrow(recorded[j]),
                        )[0]
                        for j, (k, m) in enumerate(models.items())
                    }
            elif mode == "live":
                for t in range(next(iter(models.values())).ticks):
                    current, choices = update(
                        models, current, common(models, tail[:, i]) if t == 0 else None
                    )
                    live_routes[i, t] = tuple(choices.values())
            else:
                current = inject(models, current, common(models, tail[:, i]), mode)
            for k, s in current.items():
                outputs[k].append(s.h[:, 0])
        for k, m in models.items():
            logits = m.logits(torch.stack(outputs[k], 1))
            if mode == "live":
                live[k] = logits
            prev = 0
            for end in checkpoints(n)[1:]:
                sl = slice(prev, end)
                y = tail[:, prev + 1 : end + 1]
                rows["forks"].append(
                    {
                        "arm": k,
                        "mode": mode,
                        "first_byte": prev + 1,
                        "last_byte": end,
                        "bpb": float(bpb(logits[:, sl], y)),
                        "cost_bpb": float(
                            bpb(logits[:, sl], y) - bpb(live[k][:, sl], y)
                        ),
                        "js_bits": float(js(logits[:, sl], live[k][:, sl])),
                    }
                )
                prev = end


def generation(models, states, n, rows):
    device = next(iter(states.values())).h.device
    for mode in ("greedy", "sample"):
        g = torch.Generator(device=device).manual_seed(1972)
        current = states
        tokens, ent = defaultdict(list), defaultdict(list)
        for _ in range(n):
            inputs = {}
            for k, m in models.items():
                scores = m.logits(current[k].h[:, 0])
                ent[k].append(entropy(scores.softmax(-1)))
                if mode == "sample":
                    noise = torch.empty_like(scores).exponential_(generator=g)
                    scores = scores - noise.log()
                inputs[k] = scores.argmax(-1)
                tokens[k].append(inputs[k])
            current = inject(models, current, inputs)
        for k in models:
            texts = [bytes(x) for x in torch.stack(tokens[k], 1).cpu().tolist()]
            distinct = sum(len({x[i : i + 4] for i in range(n - 3)}) for x in texts)
            cycle = (
                sum(
                    any(x[-32:] == x[-32 - j : -j] for j in range(1, 17)) for x in texts
                )
                if n >= 48
                else None
            )
            rows["generation"].append(
                {
                    "arm": k,
                    "mode": mode,
                    "bytes_per_lane": n,
                    "distinct_4": distinct / (len(texts) * (n - 3)),
                    "unique_continuations": len(set(texts)) / len(texts),
                    "periodic_tail": None if cycle is None else cycle / len(texts),
                    "entropy_bits": float(torch.stack(ent[k]).mean()),
                }
            )


def ages(models, data, rows):
    """Score every byte of each validation lane from a newborn machine onward."""
    n = data.shape[1] - 1
    states = {k: m.start(len(data)) for k, m in models.items()}
    losses = defaultdict(list)
    edges = checkpoints(n)[1:]
    for i in range(n):
        states = inject(models, states, common(models, data[:, i].long()))
        for k, m in models.items():
            target = data[:, i + 1].long()
            nll = F.cross_entropy(m.logits(states[k].h[:, 0]), target, reduction="none")
            losses[k].append(nll.mean())
        if i + 1 in edges:
            start = edges[edges.index(i + 1) - 1] if i + 1 > edges[0] else 0
            for k in models:
                s = states[k]
                rank, _ = geometry(s.h)
                centered = s.h - s.h.mean(1, keepdim=True)
                rows["ages"].append(
                    {
                        "arm": k,
                        "first_age": start + 1,
                        "last_age": i + 1,
                        "bpb": float(torch.stack(losses[k][start:]).mean() / LN2),
                        "rank": rank,
                        "slot_spread": float(centered.square().mean().sqrt()),
                        "queue_rms": float(s.pending.square().mean().sqrt()),
                    }
                )


@torch.inference_mode()
def evaluate(models, data, cfg):
    """Independent held-out lanes. Score after warmup, then branch at a common cut."""
    if data.shape[1] < cfg.prefix + cfg.length + 1 or len(data) != cfg.batch:
        raise ValueError("validation lanes too short")
    if (
        cfg.fork > cfg.length
        or cfg.generate < 4
        or min(cfg.fork, cfg.prefix, cfg.silence) < 1
    ):
        raise ValueError("invalid audit lengths")
    if "shuffle" in models and next(iter(models)) != "learned":
        raise ValueError("learned donor must be first")
    for m in models.values():
        m.eval()
    ticks = next(iter(models.values())).ticks
    rows = defaultdict(list)
    states = {k: m.start(len(data)) for k, m in models.items()}
    for byte in data[:, : cfg.prefix].long().unbind(1):
        states = inject(models, states, common(models, byte))
    boundary = states
    tail = data[:, cfg.prefix : cfg.prefix + cfg.length + 1].long()
    driven = {i * ticks for i in checkpoints(cfg.length)}
    routes, losses = defaultdict(list), defaultdict(list)
    for mode, points in (("text", driven), ("quiet", set(checkpoints(cfg.silence)))):
        states = boundary
        prev = two = None
        for i in range(max(points) + 1):
            if i in points:
                target = tail[:, i // ticks if mode == "text" else 0]
                if mode == "quiet":
                    # All three are isolated forks. Contrast an input with an
                    # equal amount of autonomous computation and swap histories
                    # while keeping the actual arriving byte fixed.
                    resumed = inject(models, states, common(models, tail[:, 0]))
                    rotated = {
                        k: State(s.h.roll(1, 0), s.pending.roll(1, 0))
                        for k, s in states.items()
                    }
                    swapped = inject(models, rotated, common(models, tail[:, 0]))
                    silent = inject(models, states, common(models, None))
                for k, m in models.items():
                    row = snapshot(
                        m,
                        states[k],
                        target,
                        prev[k] if prev else None,
                        two[k] if two else None,
                    )
                    row.update(arm=k, mode=mode, tick=i)
                    if mode == "quiet":
                        # A read-only branch. Consuming the next byte never changes
                        # the uninterrupted trajectory being measured.
                        post = m.logits(resumed[k].h[:, 0])
                        row["resume_bpb"] = float(bpb(post, tail[:, 1]))
                        row["response_rms"] = float(delta(resumed[k].h, silent[k].h))
                        alt = m.logits(swapped[k].h[:, 0])
                        row["prior_cost_bpb"] = float(
                            bpb(alt, tail[:, 1]) - bpb(post, tail[:, 1])
                        )
                        row["prior_js_bits"] = float(js(alt, post))
                    rows["dynamics"].append(row)
            if i == max(points):
                break
            inp = (
                common(models, tail[:, i // ticks])
                if mode == "text" and i % ticks == 0
                else None
            )
            two, prev = prev, states
            states, choice = update(models, states, inp)
            if mode == "text":
                for k, m in models.items():
                    routes[k].append(choice[k])
                    if (i + 1) % ticks == 0:
                        losses[k].append(
                            bpb(m.logits(states[k].h[:, 0]), tail[:, i // ticks + 1])
                        )
    for k in models:
        r = torch.stack(routes[k], 1)
        phase = torch.arange(r.size(1), device=r.device)[None, :, None, None] % ticks
        row = {
            "arm": k,
            "bpb": float(torch.stack(losses[k]).mean()),
            "targets": cfg.batch * cfg.length,
            "cross_boundary": float(((r + phase) >= ticks).float().mean()),
            "route_disagreement": float((r != borrow(r)).float().mean()),
        }
        for d in DELAYS:
            row[f"delay_{d}"] = float((r == d).float().mean())
        rows["scores"].append(row)
    forks(models, boundary, tail, cfg.fork, rows)
    generation(models, boundary, cfg.generate, rows)
    ages(models, data, rows)
    return dict(rows)
