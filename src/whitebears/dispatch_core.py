"""Shared recurrent core for online issue and byte prediction. All attention work is dense."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import nn

ARMS = (
    "untied",
    "sync",
    "damp",
    "random",
    "delay",
    "receiver",
    "hybrid",
    "shuffle",
    "dispatch",
    "dispatch_now",
    "shift",
    "shift_hold",
    "direct",
)
SPATIAL = {"dispatch", "dispatch_now", "shift", "shift_hold"}
HOLD = SPATIAL - {"shift"}
READ = {"receiver", "hybrid", "shuffle"} | SPATIAL
ROUTE = {"delay", "hybrid", "dispatch", "dispatch_now"}
DELAYED = ROUTE | {"random", "shuffle"}


@dataclass
class Trace:
    history: list = field(default_factory=list)
    routes: list = field(default_factory=list)
    motion: list = field(default_factory=list)


class Layer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width, bias=False)
        self.ff = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 4 * width),
            nn.GELU(),
            nn.Linear(4 * width, width),
        )

    def attend(self, x, heads, causal):
        q, k, v = (
            a.unflatten(-1, (heads, -1)).transpose(1, 2)
            for a in self.qkv(x).chunk(3, -1)
        )
        return F.scaled_dot_product_attention(q, k, v, is_causal=causal).transpose(1, 2)

    def finish(self, h, msg):
        h = h + self.out(msg.flatten(2))
        return h + self.ff(h)

    def forward(self, h, heads, causal):
        return self.finish(h, self.attend(self.norm(h), heads, causal))


class Mailbox(nn.Module):
    """An entry is (payload, straight-through choice weights). Indexed by emission age."""

    def __init__(self, width, heads, delay, causal):
        super().__init__()
        self.heads, self.delay, self.causal = heads, delay, causal
        dim = width // heads
        self.query = nn.Linear(width, width, bias=False)
        self.key = nn.Linear(dim, dim, bias=False)
        self.value = nn.Linear(dim, dim, bias=False)
        self.age = nn.Parameter(torch.zeros(delay + 1, heads))
        self.null = nn.Parameter(torch.zeros(heads))

    def forward(self, x, history, multicast=False):
        q = self.query(x).unflatten(-1, (self.heads, -1))
        payloads, masks, ages = [], [], []
        n = self.delay + 1
        for age, (v, w) in enumerate(history):
            payloads.append(v)
            masks.append(w[..., : age + 1].sum(-1))
            ages.append(self.age[age])
            if multicast:
                # A distinct destination choice routes to the next byte or the
                # adjacent instruction in the same VM chain. Never wrap text.
                gate = w[..., n : n + age + 1].sum(-1)
                if self.causal:
                    payloads.append(F.pad(v[:, :-1], (0, 0, 0, 0, 1, 0)))
                    masks.append(F.pad(gate[:, :-1], (0, 0, 1, 0)))
                else:
                    ids = torch.arange(v.shape[1], device=v.device) ^ 1
                    payloads.append(v[:, ids])
                    masks.append(gate[:, ids])
                ages.append(self.age[age])
        payload = torch.stack(payloads, dim=-2)
        mask = torch.stack(masks, -1)
        logits = (q.unsqueeze(-2) * self.key(payload)).float().sum(-1) / math.sqrt(
            q.size(-1)
        )
        logits = logits + torch.stack(ages, -1)
        # Softmax over available entries and a zero-valued null. Multiplying
        # after exp keeps the gradient for messages that were deferred.
        weight = (logits - self.null[:, None]).clamp(-20, 20).exp() * mask
        weight = weight / (1 + weight.sum(-1, keepdim=True))
        return (weight.to(payload.dtype).unsqueeze(-1) * self.value(payload)).sum(-2)


class Core(nn.Module):
    def __init__(self, width, heads, steps, arm, delay=2, causal=False):
        super().__init__()
        if arm not in ARMS or width % heads or min(width, heads, steps, delay) < 1:
            raise ValueError("invalid core configuration")
        self.width, self.heads, self.arm, self.delay, self.causal = (
            width,
            heads,
            arm,
            delay,
            causal,
        )
        self.layers = nn.ModuleList(
            Layer(width) for _ in range(steps if arm == "untied" else 1)
        )
        self.options = 2 * (delay + 1) + 1 if arm in SPATIAL else delay + 1
        if arm in READ:
            self.box = Mailbox(width, heads, delay, causal)
        if arm in ROUTE:
            self.route = nn.Linear(width, heads * self.options)
        if arm == "damp":
            self.gate = nn.Linear(width, 1)
        if arm in HOLD:
            self.hold = nn.Linear(width, 1)

    def choices(self, x, forced=None, generator=None):
        shape = (*x.shape[:2], self.heads)
        if forced is not None:
            if forced.shape != shape:
                raise ValueError("bad route shape")
            ids = forced
        elif self.arm in ROUTE:
            scores = self.route(x).float().unflatten(-1, (self.heads, self.options))
            if self.arm == "dispatch_now":
                # Retain the same projections and initial hold gate as dispatch.
                delayed = (
                    torch.arange(self.options, device=x.device) % (self.delay + 1) != 0
                )
                scores = scores.masked_fill(delayed, -torch.inf)
            ids = scores.argmax(-1)
        elif self.arm in {"shift", "shift_hold"}:
            ids = torch.full(shape, self.delay + 1, dtype=torch.long, device=x.device)
        elif self.arm == "random":
            ids = torch.randint(
                self.options, shape, device=x.device, generator=generator
            )
        elif self.arm == "shuffle":
            raise ValueError("shuffle needs donor routes")
        else:
            ids = torch.zeros(shape, dtype=torch.long, device=x.device)
        weights = (
            ids[..., None] == torch.arange(self.options, device=x.device)
        ).float()
        if self.training and forced is None and self.arm in ROUTE:
            soft = scores.softmax(-1)
            weights = weights + (soft - soft.detach())
        return ids, weights

    def step(self, h, trace, *, forced=None, generator=None, observe=False):
        r = len(trace.routes)
        layer = self.layers[r if self.arm == "untied" else 0]
        x = layer.norm(h)
        v = layer.attend(x, self.heads, self.causal)
        ids = None
        if self.arm in READ or self.arm in DELAYED:
            ids, w = self.choices(x, forced, generator)
            trace.history = [(v, w), *trace.history[: self.delay]]
            if self.arm in READ:
                v = self.box(x, trace.history, self.arm in SPATIAL)
            else:
                v = sum(
                    a * b[..., age, None].to(a.dtype)
                    for age, (a, b) in enumerate(trace.history)
                )
        elif forced is not None:
            raise ValueError("cannot override a core without a schedule")
        if self.arm == "direct":
            # Parameter- and projection-matched to sync. Move the raw result once.
            if self.causal:
                v = F.pad(v[:, :-1], (0, 0, 0, 0, 1, 0))
            else:
                v = v[:, torch.arange(v.shape[1], device=v.device) ^ 1]
        updated = layer.finish(h, v)
        if self.arm == "damp":
            updated = h + self.gate(x).sigmoid() * (updated - h)
        if self.arm in HOLD:
            p = self.hold(x).sigmoid()
            keep = (p > 0.5).float()
            if self.training:
                keep = keep + (p - p.detach())
            updated = updated + keep * (h - updated)
        trace.routes.append(ids)
        if observe:
            rms = lambda a: a.detach().float().square().mean().sqrt()
            trace.motion.append(torch.stack([rms(h), rms(updated - h)]))
        return updated


def undelay(routes, delay):
    """Keep each recorded destination and suppression, clear just the delay."""
    return routes - routes % (delay + 1)


def borrow(routes):
    """Derange whole trajectories, preserving step/position/head histograms."""
    if routes.shape[1] < 2:
        raise ValueError("need two independent programs or texts")
    return routes.detach().roll(1, dims=1)


def route_stats(routes, delay, arm):
    if routes is None:
        return {}
    n = delay + 1
    sent = routes != 2 * n
    lag = routes % n
    step = torch.arange(len(routes), device=routes.device).view(-1, 1, 1, 1)
    values = {
        "moved": (routes != borrow(routes)).float().mean(),
        "immediate": ((lag == 0) & sent).float().mean(),
        "late": ((step + lag >= len(routes)) & sent).float().mean(),
        "neighbor": ((routes >= n) & sent).float().mean(),
        "drop": (~sent).float().mean(),
    }
    return {k: float(x) for k, x in values.items()}
