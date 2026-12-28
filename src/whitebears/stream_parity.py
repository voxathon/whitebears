"""Fixed sparse parity and documents with an unknown per-document parity rule."""

from __future__ import annotations

import argparse
import json
import math
import random
from itertools import combinations
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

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


def rolling(batch, length, n, k, rng, refresh, innovation):
    """Start with n fair bits, then continually generate the next bit."""
    bits = torch.randint(2, (batch, n + length), generator=rng)
    masks = torch.rand(batch, length, n, generator=rng).topk(k).indices
    redraw = torch.rand(batch, length, generator=rng) < refresh
    fresh = torch.rand(batch, length, generator=rng) < innovation
    rule = masks[:, 0]
    for t in range(length):
        rule = torch.where(redraw[:, t, None], masks[:, t], rule)
        answer = bits[:, t : t + n].gather(1, rule).sum(1) % 2
        bits[:, t + n] = torch.where(fresh[:, t], bits[:, t + n], answer)
    return bits[:, :-1].unfold(1, n, 1).float(), bits[:, n:]


def batch_data(args, rng, fixed):
    if args.task == "rolling":
        return rolling(
            args.batch, args.length, args.n, args.k, rng, args.refresh, args.innovation
        )
    return draw(
        args.batch, 1 if fixed is not None else args.length, args.n, args.k, rng, fixed
    )


def posterior(x, y, k, refresh=0.0, innovation=0.0, return_prior=False):
    """P(next response = 1 | observed prompt vectors and earlier responses)."""
    n = x.size(-1)
    if math.comb(n, k) > 8192:
        raise ValueError("exact document oracle supports at most 8192 candidate rules")
    rules = x.new_zeros(math.comb(n, k), n)
    rules.scatter_(1, torch.tensor(list(combinations(range(n), k)), device=x.device), 1)
    answers = ((x @ rules.T) % 2) * (1 - innovation) + innovation / 2
    alive = torch.ones_like(answers[:, 0])
    probs = []
    for a, label in zip(answers.unbind(1), y.unbind(1)):
        probs.append((a * alive).sum(1) / alive.sum(1))
        alive = alive * torch.where(label[:, None].bool(), a, 1 - a)
        alive = (1 - refresh) * alive / alive.sum(1, keepdim=True) + refresh / len(
            rules
        )
    if return_prior:
        return torch.stack(probs, 1), answers.mean(-1)
    return torch.stack(probs, 1)


def window_only(x, k, refresh, innovation):
    """Marginalize all earlier histories, conditioning on window and position."""
    n = x.size(-1)
    if n > 10:
        raise ValueError("window marginal limited to ten bits")
    windows = 2**n
    powers = 2 ** torch.arange(n - 1, -1, -1)
    patterns = (torch.arange(windows)[:, None] // powers) % 2
    masks = torch.tensor(list(combinations(range(n), k)))
    emit = (patterns[:, masks].sum(-1) % 2).double() * (1 - innovation) + innovation / 2
    joint = torch.ones_like(emit) / emit.numel()
    result = []
    for indices in (x.long() @ powers).unbind(1):
        ones = joint * emit
        result.append((ones.sum(1) / joint.sum(1))[indices])
        # Drop oldest bit, sum over its two values, append generated bit.
        joint = torch.stack([joint - ones, ones], 1).reshape(2, windows, -1).sum(0)
        joint = (1 - refresh) * joint + refresh * joint.mean(1, keepdim=True)
    return torch.stack(result, 1)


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
    reads = sorted({0, 1, 2, 4, 8, 16, 32, 64, args.pause})
    for _ in range(args.batches):
        x, y = batch_data(args, rng, fixed)
        if fixed is None:
            params = (
                (args.refresh, args.innovation)
                if args.task == "rolling"
                else (0.0, 0.0)
            )
            p, prior = posterior(x, y, args.k, *params, return_prior=True)
            prior_loss = -torch.where(y.bool(), prior, 1 - prior).log2()
            totals["uniform_rule_bits"] = totals.get(
                "uniform_rule_bits", 0
            ) + prior_loss.mean(0)
        else:
            p = y.float()
        if args.task == "rolling" and args.n <= 10:
            q = window_only(x, args.k, args.refresh, args.innovation)
            local_loss = -torch.where(y.bool(), q, 1 - q).log2()
            totals["window_bits"] = totals.get("window_bits", 0) + local_loss.mean(0)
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
            values = {
                "accuracy": hit,
                "bits": loss,
                "gain_bits": base - loss,
                "repaired": hit & ~initial,
                "broken": initial & ~hit,
            }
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
    if fixed is None:
        result["uniform_rule_bits"] = (
            totals.pop("uniform_rule_bits") / args.batches
        ).tolist()
    if "window_bits" in totals:
        result["window_bits"] = (totals.pop("window_bits") / args.batches).tolist()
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
    model = Parity(args.arm, args.n, args.width, args.slots).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    for step in range(1, args.steps + 1):
        x, y = batch_data(args, rng, fixed)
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


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=["fixed", "document", "rolling"], default="fixed")
    p.add_argument(
        "--arm", choices=["sync", "fixed", "lag", "learned", "free"], default="learned"
    )
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out")
    p.add_argument("--refresh", type=float, default=0.05)
    p.add_argument("--innovation", type=float, default=0.125)
    p.add_argument("--lr", type=float, default=0.003)
    for name, default in {
        "n": 16,
        "k": 3,
        "length": 12,
        "width": 64,
        "slots": 4,
        "steps": 2000,
        "batch": 128,
        "batches": 32,
        "pause": 7,
        "seed": 0,
    }.items():
        p.add_argument("--" + name, type=int, default=default)
    a = p.parse_args(argv)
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
    if not (0 <= a.refresh <= 1 and 0 <= a.innovation <= 1):
        p.error("refresh and innovation must be probabilities")
    if a.task != "fixed" and math.comb(a.n, a.k) > 8192:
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
