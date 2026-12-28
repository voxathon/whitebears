"""Paired donor training. Batches and stochastic schedules are indexed by step."""

from __future__ import annotations

import torch

from .dispatch_core import borrow
from .dispatch_policy import stack_routes


def build(factory, arm, device, seed, lr):
    models = {}
    for name in ("hybrid", "shuffle") if arm == "shuffle" else (arm,):
        torch.manual_seed(seed)
        models[name] = factory(name).to(device)
    opts = {k: torch.optim.AdamW(m.parameters(), lr=lr) for k, m in models.items()}
    return models, opts


def step(models, opts, batch, device, seed, amp=False):
    forced = None
    stats = []
    for name, m in models.items():
        opt = opts[name]
        opt.zero_grad(set_to_none=True)
        rng = torch.Generator(device=device).manual_seed(seed)
        with torch.autocast(
            torch.device(device).type, dtype=torch.bfloat16, enabled=amp
        ):
            loss, trace = m(batch, forced, rng)
        if name == "hybrid" and "shuffle" in models:
            forced = borrow(stack_routes(trace))
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        stats.append(torch.stack([loss.detach(), norm]))
    return torch.stack(stats)
