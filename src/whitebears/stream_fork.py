"""Intervene specifically during silence on unused held-out text windows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from . import overnight as io
from .dispatch_lm import corpus
from .stream_audit import Audit, bpb, checkpoints, delta, geometry, js
from .stream_lm import State, borrow
from .stream_train import Shape, digest, lanes, load_models


def fresh(data, audit, count):
    # Reserved region starts strictly beyond every scored target in each lane.
    first = audit.prefix + audit.length + 1
    span = audit.prefix + 2
    if count < 1 or first + count * span > data.size(1):
        raise ValueError("not enough unused bytes per validation lane")
    samples = data[:, first : first + count * span].reshape(len(data), count, span)
    return samples.transpose(0, 1).reshape(-1, span).long()


def describe(model, s, prev, suffix):
    # If two separated prototypes cover all lanes with tiny error, then we
    # have evidence of two clusters. The method always returns two candidates.
    x = torch.cat((s.h.flatten(1), s.pending.flatten(1)), dim=1)
    first = (x - x[:1]).square().mean(1).sqrt()
    second = (x - x[first.argmax()]).square().mean(1).sqrt()
    other = State(s.h.roll(1, 0), s.pending.roll(1, 0))
    post = model.advance(s, suffix[:, 0])[0]
    alt = model.advance(other, suffix[:, 0])[0]
    a, b = (model.logits(v.h[:, 0]) for v in (post, alt))
    rank, spread = geometry(x)
    return {
        "joint_rank": rank,
        "joint_spread": spread,
        "motion": float(delta(s.h, prev.h)),
        "pending_motion": float(delta(s.pending, prev.pending)),
        "separation": float(first.max()),
        "cover_radius": float(torch.minimum(first, second).max()),
        "second_count": int((second < first).sum()),
        "next_bpb": float(bpb(model.logits(s.h[:, 0]), suffix[:, 0])),
        "resume_bpb": float(bpb(a, suffix[:, 1])),
        "prior_cost_bpb": float(bpb(b, suffix[:, 1]) - bpb(a, suffix[:, 1])),
        "prior_js_bits": float(js(a, b)),
    }


@torch.inference_mode()
def experiment(model, windows, ticks):
    if model.arm not in {"learned", "free"} or ticks < 1:
        raise ValueError("expected an adaptive sender and positive silence")
    model.eval()
    s = model(windows[:, :-2])[1]
    states = {"live": s, "erase_once": s.clear(), "borrow": s, "immediate": s}
    zeros = torch.zeros_like(s.pending[:, :, :, 0, 0], dtype=torch.long)
    rows = []
    points = set(checkpoints(ticks))
    for i in range(1, ticks + 1):
        prev = states
        live, route = model.tick(prev["live"])
        states = {
            "live": live,
            "erase_once": model.tick(prev["erase_once"])[0],
            "borrow": model.tick(prev["borrow"], forced=borrow(route))[0],
            "immediate": model.tick(prev["immediate"], forced=zeros)[0],
        }
        if i in points:
            for mode, s in states.items():
                rows.append(
                    {
                        "tick": i,
                        "mode": mode,
                        "examples": len(windows),
                        **describe(model, s, prev[mode], windows[:, -2:]),
                    }
                )
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=Path("runs/stream"))
    p.add_argument("--arm", choices=["learned", "free"], default="learned")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--count", type=int, default=2, help="fresh windows per lane")
    p.add_argument("--ticks", type=int, default=512)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--text", type=Path)
    a = p.parse_args(argv)
    if a.device == "cpu":
        torch.set_num_threads(1)
    config = io.read(a.run / "manifest.json")
    pair = corpus(a.text or config["corpus"])
    if digest(pair) != config["sha256"]:
        raise ValueError("supply the same corpus as training")
    cfg, audit = Shape(**config["train"]), Audit(**config["audit"])
    arm = "shuffle" if a.arm == "learned" and "shuffle" in config["arms"] else a.arm
    path = a.run / f"{a.seed}-{arm}" / "state.pt"
    model = load_models(path, cfg, arm, a.seed, a.device)[a.arm]
    rows = experiment(
        model, fresh(lanes(pair[1], audit.batch, a.device), audit, a.count), a.ticks
    )
    for row in rows:
        if row["tick"] == a.ticks:
            print(json.dumps(row, allow_nan=False))
    target = a.run / f"fork-{a.seed}-{a.arm}-{a.count}-{a.ticks}.csv"
    io.atomic(
        target,
        lambda tmp: tmp.write_text(io.encode_table(rows), encoding="utf-8", newline=""),
    )
    print(target)


if __name__ == "__main__":
    main()
