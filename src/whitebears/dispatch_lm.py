"""Causal byte LM with a shared prelude, recurrent core and coda design."""

from __future__ import annotations

import ast
import hashlib
import math
import sysconfig
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from .dispatch_core import (
    HOLD,
    READ,
    ROUTE,
    SPATIAL,
    Core,
    Layer,
    Trace,
    borrow,
    route_stats,
    undelay,
)
from .dispatch_policy import stack_routes


def docstrings():
    """Offline prose smoke corpus. Split by file, excluding external packages."""
    base = Path(sysconfig.get_path("stdlib"))
    result = [[], []]
    for path in sorted(base.glob("*.py")):
        try:
            tree = ast.parse(path.read_bytes())
        except (ValueError, SyntaxError):
            continue
        docs = [
            ast.get_docstring(node)
            for node in ast.walk(tree)
            if isinstance(
                node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            )
        ]
        target = int(hashlib.sha256(path.name.encode()).digest()[0] < 32)
        result[target].extend(doc for doc in docs if doc)
    return tuple("\n\n".join(part).encode() for part in result)


def corpus(source):
    if source == "stdlib":
        return docstrings()
    if source == "wikitext":
        from datasets import load_dataset

        data = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
        return tuple(
            "\n".join(data[split]["text"]).encode() for split in ("train", "validation")
        )
    data = Path(source).read_bytes()
    n = len(data) * 9 // 10
    return data[:n], data[n:]


class Bytes:
    def __init__(self, pair, device, length, batch):
        self.length, self.batch = length, batch
        self.hashes = [hashlib.sha256(x).hexdigest() for x in pair]
        if min(map(len, pair)) < batch * (length + 1):
            raise ValueError(
                "each corpus split needs at least batch × (length+1) bytes"
            )
        self.train, self.valid = [
            torch.frombuffer(bytearray(x), dtype=torch.uint8).to(device) for x in pair
        ]

    def sample(self, g):
        # Different lanes draw from disjoint regions, including target bytes.
        n = self.train.numel() // self.batch
        device = self.train.device
        starts = torch.arange(self.batch, device=device) * n + torch.randint(
            n - self.length, (self.batch,), device=device, generator=g
        )
        idx = starts[:, None] + torch.arange(self.length + 1, device=device)
        return self.train[idx].long()

    def validation(self, count):
        size = self.batch * (self.length + 1)
        n = min(count, self.valid.numel() // size)
        for i in range(n):
            offset = i * (self.valid.numel() // n)
            yield self.valid[offset : offset + size].view(self.batch, -1).long()


class LM(nn.Module):
    def __init__(self, width, heads, length, loops, arm):
        super().__init__()
        self.heads, self.loops = heads, loops
        self.embed = nn.Embedding(256, width)
        self.position = nn.Parameter(torch.empty(length, width))
        nn.init.normal_(self.position, std=0.02)
        self.pre = Layer(width)
        self.post = Layer(width)
        self.read = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 256, bias=False)
        )
        self.core = Core(width, heads, loops, arm, causal=True)

    def logits(self, x, forced=None, generator=None, observe=False):
        h = self.pre(self.embed(x) + self.position[: x.shape[1]], self.heads, True)
        trace = Trace()
        for t in range(self.loops):
            h = self.core.step(
                h,
                trace,
                forced=None if forced is None else forced[t],
                generator=generator,
                observe=observe,
            )
        return self.read(self.post(h, self.heads, True)), trace

    def forward(self, batch, forced=None, generator=None, observe=False):
        pred, trace = self.logits(batch[:, :-1], forced, generator, observe)
        return F.cross_entropy(
            pred.flatten(0, 1).float(), batch[:, 1:].flatten()
        ), trace


def cost(m, length):
    """Forward matrix multiply estimate per byte, two FLOPs per MAC."""
    core = m.core
    d, r, h = core.width, m.loops, m.heads
    # Four attention projections + 4x FFN pair. Causal QK and AV triangles.
    block = 24 * d * d + 2 * (length + 1) * d
    work = (r + 2) * block + 2 * d * 256
    if core.arm in ROUTE:
        work += 2 * d * h * core.options * r
    if core.arm in READ:
        entries = sum(min(i + 1, core.delay + 1) for i in range(r)) * (
            2 if core.arm in SPATIAL else 1
        )
        work += 2 * d * d * r + (4 * d * d // h + 4 * d) * entries
    if core.arm in HOLD or core.arm == "damp":
        work += 2 * d * r
    return {
        "forward_flops_per_byte": work,
        "serial_blocks": r + 2,
        "retrieval_stages": r if core.arm in READ else 0,
    }


@torch.inference_mode()
def evaluate(model, data, batches, donor=None):
    """Fixed validation bytes. Borrow only from separate training-text windows."""
    device = data.train.device
    g = torch.Generator(device=device).manual_seed(97001)
    random_routes = torch.Generator(device=device).manual_seed(97002)
    losses = []
    motion = []
    schedules = []
    for batch in data.validation(batches):
        source = data.sample(g)
        forced = None
        if donor is not None:
            forced = borrow(stack_routes(donor(source)[1]))
        loss, trace = model(batch, forced, random_routes, True)
        motion.append(torch.stack(trace.motion))
        entry = {"bpb": loss / math.log(2)}
        routes = stack_routes(trace)
        if routes is not None:
            schedules.append(routes)
            entry["immediate_bpb"] = model(batch, torch.zeros_like(routes))[
                0
            ] / math.log(2)
        if model.core.arm == "dispatch":
            entry["undelay_bpb"] = model(batch, undelay(routes, model.core.delay))[
                0
            ] / math.log(2)
        if model.core.arm in ROUTE:
            counter = borrow(stack_routes(model(source)[1]))
            entry["borrow_bpb"] = model(batch, counter)[0] / math.log(2)
        losses.append(entry)
    result = {k: float(torch.stack([r[k] for r in losses]).mean()) for k in losses[0]}
    result["validation_bytes"] = len(losses) * data.length * data.batch
    if schedules:
        result.update(
            route_stats(torch.cat(schedules, 1), model.core.delay, model.core.arm)
        )
    for i, (rms, change) in enumerate(torch.stack(motion).mean(0).tolist(), 1):
        result[f"rms_{i}"] = rms
        result[f"update_{i}"] = change
    result.update(cost(model, data.length))
    return result
