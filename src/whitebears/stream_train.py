"""Truncated BPTT over contiguous, disjoint text lanes with exact stream resume."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from . import overnight as io
from .stream_lm import State, StreamLM, borrow


@dataclass(frozen=True)
class Shape:
    width: int
    slots: int
    batch: int
    chunk: int
    steps: int
    lr: float
    ticks: int = 2
    # Mean bytes between resets of each lane's machine. 0 never resets, so a
    # long run only ever trains its final weights on very old machines.
    lifetime: int = 0
    # Each window starts with 0..rest silent ticks, inside the graph. 0 never rests.
    rest: int = 0


def digest(pair):
    return [hashlib.sha256(text).hexdigest() for text in pair]


def lanes(text, batch, device):
    size = len(text) // batch
    return (
        torch.frombuffer(bytearray(text[: batch * size]), dtype=torch.uint8)
        .view(batch, size)
        .to(device)
    )


def save_state(s):
    return s.h, s.pending


def restore_state(tensors, device):
    return State(*(t.to(device) for t in tensors))


def build(arm, cfg, seed, device):
    models = {}
    for name in ("learned", "shuffle") if arm == "shuffle" else (arm,):
        torch.manual_seed(seed)
        models[name] = StreamLM(name, cfg.width, cfg.slots, cfg.ticks).to(device)
    return models


class Trainer:
    def __init__(self, data, cfg, arm, seed, amp=False):
        self.data, self.cfg, self.seed, self.amp = data, cfg, seed, amp
        self.device = data.device
        self.epoch = (data.shape[1] - 1) // cfg.chunk
        if self.epoch < 1 or len(data) != cfg.batch or cfg.batch < 2:
            raise ValueError("need >=2 lanes with at least chunk+1 bytes each")
        self.models = build(arm, cfg, seed, data.device)
        self.opts = {
            name: torch.optim.AdamW(m.parameters(), lr=cfg.lr)
            for name, m in self.models.items()
        }
        self.states = {}
        self.step = 0
        self.curve = []
        self.seconds = 0.0
        self.peak = 0

    def window(self):
        epoch, offset = divmod(self.step, self.epoch)
        length = self.cfg.chunk
        # Leave room for every remaining update this epoch. The final target
        # of a window becomes the first input of the next one.
        take = min(self.epoch, self.cfg.steps - epoch * self.epoch)
        g = torch.Generator().manual_seed(self.seed + 10_000_000 * epoch)
        start = (
            int(torch.randint(self.data.shape[1] - take * length, (), generator=g))
            + offset * length
        )
        return self.data[:, start : start + length + 1].long(), offset == 0

    def draws(self):
        """Which lanes restart and how long every lane rests. Fixed by seed and step."""
        g = torch.Generator().manual_seed(self.seed * 1_000_003 + self.step)
        chance = self.cfg.chunk / self.cfg.lifetime if self.cfg.lifetime else 0.0
        cut = torch.rand(self.cfg.batch, generator=g) < chance
        rest = int(torch.randint(self.cfg.rest + 1, (), generator=g))
        return cut.to(self.device), rest

    def update(self):
        batch, reset = self.window()
        cut, rest = self.draws()
        forced = quiet = None
        stats = []
        for name, m in self.models.items():
            opt = self.opts[name]
            opt.zero_grad(set_to_none=True)
            state = m.start(len(batch)) if reset else self.states[name]
            if cut.any() and not reset:
                cold = m.start(len(batch))
                state = State(
                    torch.where(cut[:, None, None], cold.h, state.h),
                    torch.where(cut.view(-1, 1, 1, 1, 1), 0, state.pending),
                )
            with torch.autocast(
                self.device.type, dtype=torch.bfloat16, enabled=self.amp
            ):
                # Silence before the next byte arrives. The first target is the
                # byte the machine was waiting for, predicted after the pause.
                routes = []
                for t in range(rest):
                    state, r = m.tick(state, None, None if quiet is None else quiet[t])
                    routes.append(r)
                pred, s, route = m(batch[:, :-1], state, forced)
                text = F.cross_entropy(pred.flatten(0, 1), batch[:, 1:].flatten())
                loss = text
                if rest:
                    wait = F.cross_entropy(m.logits(state.h[:, 0]), batch[:, 0])
                    n = batch.shape[1] - 1
                    loss = (n * text + wait) / (n + 1)
            self.states[name] = s.detach()
            if name == "learned" and "shuffle" in self.models:
                forced = borrow(route)
                quiet = [borrow(r) for r in routes]
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            stats.append(
                torch.stack(
                    (
                        text.detach() / math.log(2),
                        norm,
                        s.h.detach().abs().amax(),
                        s.pending.detach().abs().amax(),
                    )
                )
            )
        self.step += 1
        return torch.stack(stats)

    def save(self, path: Path):
        state = {
            "step": self.step,
            "curve": self.curve,
            "seconds": self.seconds,
            "peak": self.peak,
            "models": {k: m.state_dict() for k, m in self.models.items()},
            "opts": {k: o.state_dict() for k, o in self.opts.items()},
            "states": {k: save_state(s) for k, s in self.states.items()},
        }
        io.atomic(path, lambda tmp: torch.save(state, tmp))

    def restore(self, path: Path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        for k, m in self.models.items():
            m.load_state_dict(state["models"][k])
            self.opts[k].load_state_dict(state["opts"][k])
        self.states = {
            k: restore_state(v, self.device) for k, v in state["states"].items()
        }
        for key in ("step", "curve", "seconds", "peak"):
            setattr(self, key, state[key])


def load_models(path, cfg, arm, seed, device):
    models = build(arm, cfg, seed, device)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["step"] != cfg.steps:
        raise ValueError("incomplete checkpoint")
    for name, model in models.items():
        model.load_state_dict(saved["models"][name])
        model.eval()
    return models
