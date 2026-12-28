"""Fixed sparse parity and documents with an unknown per-document parity rule."""

from __future__ import annotations

import argparse
from itertools import combinations
import json
import math
from pathlib import Path
import random

import torch
from torch import nn
import torch.nn.functional as F

from .stream_lm import State, StreamLM


def support(n, k, seed):
    return torch.randperm(n, generator=torch.Generator().manual_seed(9371 + seed))[:k]


def draw(batch, length, n, k, rng, fixed=None):
    x = torch.randint(2, (batch, length, n), generator=rng)
    if fixed is None:
        # Independent support per document, reused for every prediction in it.
        indices = torch.rand(batch, n, generator=rng).topk(k).indices
    else:
        indices = fixed.expand(batch, k)
    y = x.gather(2, indices[:, None].expand(-1, length, -1)).sum(-1) % 2
    return x.float(), y


def posterior(x, y, k):
    """P(next response = 1 | observed prompt vectors and earlier responses)."""
    n = x.size(-1)
    if math.comb(n, k) > 8192:
        raise ValueError("exact document oracle supports at most 8192 candidate rules")
    rules = x.new_zeros(math.comb(n, k), n)
    rules.scatter_(1, torch.tensor(list(combinations(range(n), k)), device=x.device), 1)
    answers = (x @ rules.T) % 2
    alive = torch.ones_like(answers[:, 0])
    probs = []
    for a, label in zip(answers.unbind(1), y.unbind(1)):
        probs.append((a * alive).sum(1) / alive.sum(1))
        alive = alive * (a == label[:, None])
    return torch.stack(probs, 1)


class Parity(StreamLM):
    def __init__(self, arm, n, width, slots):
        # Match the prompt projection across arms despite controller initialization.
        super().__init__(arm, width, slots, ticks=1)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(torch.initial_seed() + 101)
            self.prompt = nn.Linear(n, width)

    def observe(self, state, x):
        first = 0.5 * state.h[:, 0] + self.prompt(2 * x - 1)
        h = torch.cat([first[:, None], state.h[:, 1:]], 1)
        return self.tick(State(h, state.pending))[0]

    def predict(self, state):
        return self.logits(state.h[:, 0])[:, :2]

    def history(self, x, y):
        state = self.start(len(x))
        logits = []
        for i in range(x.size(1) - 1):
            state = self.observe(state, x[:, i])
            logits.append(self.predict(state))
            state = self.tick(state, y[:, i])[0]
        return state, logits

    def forward(self, x, y, pause):
        state, logits = self.history(x, y)
        state = self.observe(state, x[:, -1])
        for _ in range(pause):
            state = self.tick(state)[0]
        logits.append(self.predict(state))
        return torch.stack(logits, 1)


@torch.no_grad()
def evaluate(model, args, fixed, device):
    model.eval()
    rng = torch.Generator().manual_seed(830000 + args.seed)
    totals = {}
    length = 1 if fixed is not None else args.length
    reads = sorted(set([0, 1, 2, 4, 8, 16, 32, 64, args.pause]))
    for _ in range(args.batches):
        x, y = draw(args.batch, length, args.n, args.k, rng, fixed)
        p = y.float() if fixed is not None else posterior(x, y, args.k)
        oracle = -torch.where(y.bool(), p, 1 - p).log2()
        x, y = x.to(device), y.to(device)
        state, logits = model.history(x, y)
        if fixed is None:
            # Same final query, unrelated demonstrations. Swap all state.
            state = State(
                *(torch.cat((v, v.roll(1, 0))) for v in (state.h, state.pending))
            )
        state = model.observe(state, x[:, -1].repeat(1 if fixed is not None else 2, 1))
        for t in range(max(reads) + 1):
            if t:
                state = model.tick(state)[0]
            if t not in reads:
                continue
            raw = model.predict(state)
            z = raw[: len(y)]
            hit = z.argmax(1) == y[:, -1]
            loss = F.cross_entropy(z, y[:, -1], reduction="none") / math.log(2)
            if t == 0:
                initial, base = hit, loss
                all_logits = torch.stack(logits + [z], 1)
                per_pos = F.cross_entropy(
                    all_logits.transpose(1, 2), y, reduction="none"
                ) / math.log(2)
                totals["position_bits"] = (
                    totals.get("position_bits", 0) + per_pos.mean(0).cpu()
                )
                totals["oracle_bits"] = totals.get("oracle_bits", 0) + oracle.mean(0)
            row = totals.setdefault(t, {})
            values = dict(
                accuracy=hit,
                bits=loss,
                gain_bits=base - loss,
                repaired=hit & ~initial,
                broken=initial & ~hit,
            )
            if fixed is None:
                values["swap_cost_bits"] = (
                    F.cross_entropy(raw[len(y) :], y[:, -1], reduction="none")
                    / math.log(2)
                    - loss
                )
            for key, value in values.items():
                row[key] = row.get(key, 0) + value.float().mean()
    result = {
        key: (totals.pop(key) / args.batches).tolist()
        for key in ("position_bits", "oracle_bits")
    }
    result["curve"] = {
        str(t): {k: v.item() / args.batches for k, v in row.items()}
        for t, row in totals.items()
    }
    return result


def run(args):
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    rng = torch.Generator().manual_seed(210000 + args.seed)
    times = random.Random(args.seed)
    fixed = support(args.n, args.k, args.seed) if args.task == "fixed" else None
    length = 1 if fixed is not None else args.length
    model = Parity(args.arm, args.n, args.width, args.slots).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    for step in range(1, args.steps + 1):
        x, y = draw(args.batch, length, args.n, args.k, rng, fixed)
        x, y = x.to(device), y.to(device)
        pause = times.randint(0, args.pause)
        z = model(x, y, pause)
        loss = F.cross_entropy(z.transpose(1, 2), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if step % 250 == 0:
            print(
                args.task,
                args.arm,
                args.seed,
                args.pause,
                step,
                round(loss.item() / math.log(2), 4),
                flush=True,
            )
    result = evaluate(model, args, fixed, device)
    result["config"] = vars(args)
    result["support"] = None if fixed is None else fixed.tolist()
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=["fixed", "document"], default="fixed")
    p.add_argument(
        "--arm", choices=["sync", "fixed", "lag", "learned", "free"], default="learned"
    )
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out")
    p.add_argument("--lr", type=float, default=0.003)
    for name, default in dict(
        n=16,
        k=3,
        length=12,
        width=64,
        slots=4,
        steps=2000,
        batch=128,
        batches=32,
        pause=7,
        seed=0,
    ).items():
        p.add_argument("--" + name, type=int, default=default)
    a = p.parse_args()
    if not (
        1 <= a.k <= a.n
        and a.length >= 2
        and a.batch >= 2
        and a.steps > 0
        and a.batches > 0
        and a.pause >= 0
        and a.seed >= 0
    ):
        p.error("invalid support, document, batch, step, seed or pause size")
    if a.task == "document" and math.comb(a.n, a.k) > 8192:
        p.error("document oracle limited to 8192 masks")
    path = Path(a.out) if a.out else None
    if path and path.exists():
        if json.loads(path.read_text())["config"] != vars(a):
            p.error("output belongs to a different run")
        print("already scored", path)
        return
    result = run(a)
    payload = json.dumps(result, indent=2, allow_nan=False)
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(payload)
        tmp.replace(path)
    print(payload)


if __name__ == "__main__":
    main()
