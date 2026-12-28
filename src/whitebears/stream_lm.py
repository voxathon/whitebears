"""An online byte LM. A prediction reads the machine without draining it."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

HEADS = 4
ARMS = ("sync", "fixed", "learned", "shuffle", "lag", "free")
DELAYS = (0, 1, 2, 4)
MAX_DELAY = max(DELAYS)


@dataclass(frozen=True)
class State:
    h: Tensor  # [batch, slot, width]
    pending: Tensor  # [batch, slot, head, ticks until due minus one, channel]

    def detach(self):
        return State(self.h.detach(), self.pending.detach())

    def clear(self):
        return State(self.h, torch.zeros_like(self.pending))

    def swap(self):
        return State(self.h, self.pending.roll(1, 0))


def deliver(pending, emission, weights):
    """Accumulate simultaneous arrivals by originating head. Consume each once."""
    # Unroll the bounded delay axis. The last bucket receives only new work.
    scheduled = emission.unsqueeze(-2) * weights.unsqueeze(-1)
    ready = pending[..., 0, :] + scheduled[..., 0, :]
    tail = pending[..., 1:, :] + scheduled[..., 1:-1, :]
    return ready, torch.cat((tail, scheduled[..., -1:, :]), -2)


class StreamLM(nn.Module):
    """One tied transformer block over persistent registers. No prefix cache."""

    def __init__(self, arm, width=256, slots=8, ticks=2):
        super().__init__()
        if arm not in ARMS or width % HEADS or width < HEADS or slots < 2 or ticks < 1:
            raise ValueError("bad arm, width, slot count or tick count")
        self.arm, self.width, self.slots, self.ticks = arm, width, slots, ticks
        self.embed = nn.Embedding(256, width)
        self.initial = nn.Parameter(torch.randn(slots, width))
        self.role = nn.Parameter(torch.randn(slots, width) * 0.10)
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.ff = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 4 * width),
            nn.GELU(),
            nn.Linear(4 * width, width),
        )
        self.scale = nn.Parameter(torch.full((2, width), -1.0))
        self.coda = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 2 * width),
            nn.GELU(),
            nn.Linear(2 * width, width),
        )
        self.read = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 256))
        # Instantiate the controller last to match all shared initial weights.
        choices = torch.tensor(list(permutations(DELAYS)))
        self.register_buffer("routes", choices)
        self.register_buffer("basis", F.one_hot(choices, MAX_DELAY + 1).float())
        self.register_buffer(
            "lanes", F.one_hot(torch.tensor(DELAYS), MAX_DELAY + 1).float()
        )
        if arm == "learned":
            self.controller = nn.Linear(width, len(choices))
        if arm == "free":
            self.controller = nn.Linear(width, HEADS * len(DELAYS))

    def start(self, batch):
        h = self.initial.expand(batch, -1, -1)
        return State(
            h, h.new_zeros(batch, self.slots, HEADS, MAX_DELAY, self.width // HEADS)
        )

    def schedule(self, x, forced=None):
        """Return discrete delays and a hard forward / soft backward assignment."""
        shape = (*x.shape[:2], HEADS)
        if forced is not None:
            if forced.shape != shape:
                raise ValueError("expected one delay per example, slot and head")
            return forced, (
                forced[..., None] == torch.arange(MAX_DELAY + 1, device=x.device)
            ).float()
        if self.arm == "shuffle":
            raise ValueError("shuffle needs independent donor routes")
        if self.arm in ("fixed", "lag", "sync"):
            i = {"fixed": 0, "lag": 2, "sync": 0}[self.arm]
            if self.arm == "fixed":
                return self.routes[0].expand(shape), self.basis[0]
            return self.routes[0, i].expand(shape), self.lanes[i]
        scores = self.controller(x).float()
        if self.arm == "free":
            scores = scores.unflatten(-1, (HEADS, len(DELAYS)))
        pick = scores.argmax(-1)
        if self.arm == "free":
            delays, weights = self.routes[0][pick], self.lanes[pick]
        else:
            delays, weights = self.routes[pick], self.basis[pick]
        if self.training:
            with torch.autocast(device_type=x.device.type, enabled=False):
                probs = scores.softmax(-1)
                if self.arm == "free":
                    soft = probs @ self.lanes
                else:
                    soft = (probs @ self.basis.flatten(1)).view_as(weights)
                weights = weights + (soft - soft.detach())
        return delays, weights

    def tick(self, state, byte=None, forced=None):
        """No byte means one more recurrent update, with no input or clock cue."""
        h = state.h
        if byte is not None:
            first = 0.5 * h[:, 0] + self.embed(byte)
            h = torch.cat((first[:, None], h[:, 1:]), dim=1)
        x = self.norm(h + self.role)
        q, k, v = (
            u.unflatten(-1, (HEADS, -1)).transpose(1, 2)
            for u in self.qkv(x).chunk(3, -1)
        )
        # Slots are simultaneous state, never future tokens.
        emitted = F.scaled_dot_product_attention(q, k, v).transpose(1, 2)
        routes, weights = self.schedule(x, forced)
        ready, pending = deliver(state.pending, emitted.float(), weights)
        attn, ff = self.scale.sigmoid().unbind()
        h = h + attn * self.out(ready.flatten(2))
        h = h + ff * self.ff(h)
        h = F.rms_norm(h, (self.width,), eps=1e-5)
        return State(h, pending), routes

    def logits(self, h):
        return self.read(h + self.coda(h)).float()

    def advance(self, state, byte, forced=None):
        routes = []
        for t in range(self.ticks):
            state, ids = self.tick(
                state, byte if t == 0 else None, None if forced is None else forced[t]
            )
            routes.append(ids)
        return state, torch.stack(routes, 1)

    def forward(self, tokens, state=None, forced=None, clear=False):
        """Consume [batch,time]. Logits at i predict byte i+1. No implicit detach."""
        if tokens.ndim != 2 or not tokens.shape[1]:
            raise ValueError("expected a nonempty byte stream per lane")
        if state is None:
            state = self.start(len(tokens))
        readings, routes = [], []
        for i, byte in enumerate(tokens.unbind(1)):
            if clear:
                state = state.clear()
            state, r = self.advance(
                state, byte, None if forced is None else forced[:, i].transpose(0, 1)
            )
            readings.append(state.h[:, 0])
            routes.append(r)
        return self.logits(torch.stack(readings, 1)), state, torch.stack(routes, 1)


def borrow(routes):
    if len(routes) < 2:
        raise ValueError("schedule borrowing requires independent streams")
    return routes.detach().roll(1, 0)
