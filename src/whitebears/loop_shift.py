"""Delayed attention across iterations of a tied block. See LOOP_SHIFT.md."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from .toy import Block

ARMS = ("sync", "clock", "lag", "heads", "learned", "shuffle", "inject")
TASKS = ("pointer", "compose", "late")


@dataclass
class Batch:
    table: torch.Tensor  # [B, functions, symbols]
    starts: torch.Tensor  # [B, 2] distinct possible starting keys
    cue: torch.Tensor  # [B], used only in late
    target: torch.Tensor  # [B], never passed to a layer


def sample(task, batch, symbols, hops, rng, device):
    """Adjacent rows share context but have different answers. Keep rows paired."""
    if batch < 2 or batch % 2 or symbols < 2 or hops < 1:
        raise ValueError("need even batch >= 2, symbols >= 2, hops >= 1")

    def perm(*shape):
        return torch.rand(*shape, symbols, generator=rng, device=device).argsort(-1)

    pairs = batch // 2
    starts = perm(pairs)[:, :2]
    cue = torch.randint(2, (pairs,), generator=rng, device=device).repeat_interleave(2)
    table = perm(pairs, 2 if task == "compose" else 1)
    if task == "late":
        # Same keys and cue, swap both candidate values in the donor table.
        other = table.clone()
        other[:, 0].scatter_(1, starts, table[:, 0].gather(1, starts.flip(1)))
        table = torch.stack((table, other), 1).flatten(0, 1)
        starts = starts.repeat_interleave(2, 0)
        key = starts.gather(1, cue[:, None])
    else:
        # Same bijections, different initial key, hence different endpoints.
        table = table.repeat_interleave(2, 0)
        starts = torch.stack((starts, starts.flip(1)), 1).flatten(0, 1)
        key = starts[:, :1]
    for i in range(1 if task == "late" else hops):
        key = table[:, i % table.size(1)].gather(1, key)
    return Batch(table, starts, cue, key.squeeze(1))


def deliver(queue, heads, weights):
    """Slot zero is due now. No in-place changes, including through BPTT."""
    slots = [heads * w.unsqueeze(-1) for w in weights.unbind(-1)]
    for k, old in enumerate(queue):
        slots[k] = slots[k] + old
    return slots[0], slots[1:]


def exchange(x):
    return x.unflatten(0, (-1, 2)).flip(1).flatten(0, 1)


def shuffled_indices(batch, rng, device):
    # Random cycle on independent pairs. No self or matched donor as source.
    order = torch.randperm(batch // 2, generator=rng, device=device)
    return order.roll(1)[order.argsort()].repeat_interleave(2) * 2 + torch.arange(batch, device=device) % 2


def gate_replay(routes, order):
    """Borrow a donor's delay only when it flips whether a message arrives in time."""
    depth = routes.size(0)
    remaining = torch.arange(depth, 0, -1, device=routes.device)[:, None, None, None]
    keep = routes < remaining
    return torch.where(keep != keep[:, order], routes[:, order], routes)


def timing_replay(routes, order):
    """Permute within delivered messages, holding each deadline miss fixed.

    At each loop, position and head, cycle through eligible rows in the given
    order. Using the same order preserves whole histories away from the tail.
    """
    depth = routes.size(0)
    remaining = torch.arange(depth, 0, -1, device=routes.device)[:, None, None, None]
    eligible = routes < remaining
    # Stable partition along batch, then rotate just the eligible prefix.
    sorted_rows = (~eligible[:, order]).long().argsort(dim=1, stable=True)
    source = order[sorted_rows]
    count = eligible.sum(1, keepdim=True)
    idx = torch.arange(len(order), device=routes.device)[None, :, None, None]
    rotated = torch.where(idx < count, (idx + 1) % count.clamp_min(1), idx)
    replacement = routes.gather(1, source.gather(1, rotated))
    return torch.empty_like(routes).scatter_(1, source, replacement)


@dataclass
class Run:
    logits: torch.Tensor
    routes: torch.Tensor  # [R,B,T,H]
    trace: dict
    record: dict


class Looped(nn.Module):
    def __init__(self, cfg, task, arm):
        super().__init__()
        self.cfg, self.task, self.arm = cfg, task, arm
        d = cfg.width
        self.value = nn.Embedding(cfg.symbols, d)
        self.key = nn.Embedding(cfg.symbols, d)
        self.role = nn.Embedding(3, d)
        self.second = nn.Linear(d, d, bias=False)
        self.cue = nn.Embedding(2, d)
        self.block = Block(d, cfg.heads, None)
        self.block.attn.proj.register_parameter("bias", None)
        self.norm = nn.LayerNorm(d)
        self.read = nn.Linear(d, cfg.symbols)
        # Same initial shared weights in every arm. Clock repeats past training.
        if arm == "clock":
            self.clock = nn.Embedding(cfg.loops, d)
            nn.init.normal_(self.clock.weight, std=0.1)
        if arm == "learned":
            self.router = nn.Linear(d, cfg.heads * (cfg.delay + 1))
        fixed = torch.arange(cfg.heads) % (cfg.delay + 1)
        if arm != "heads":
            fixed.fill_(int(arm == "lag"))
        self.register_buffer("fixed", fixed)

    def encode(self, batch):
        f = batch.table.size(1)
        cells = self.value(batch.table) + self.key.weight + self.role.weight[None, :f, None]
        query = self.key(batch.starts[:, 0]) + self.role.weight[2]
        if self.task == "late":
            query = query + self.second(self.key(batch.starts[:, 1]))
        return torch.cat((cells.flatten(1, 2), query[:, None]), 1)

    def route(self, x, forced):
        n = self.cfg.delay + 1
        if forced is not None:
            idx = forced
        elif self.arm == "learned":
            logits = self.router(x).float().unflatten(-1, (self.cfg.heads, n))
            idx = logits.argmax(-1)
        elif self.arm == "shuffle":
            raise ValueError("shuffle needs a permuted learned route trace")
        else:
            idx = self.fixed.expand(*x.shape[:2], -1)
        # Avoid a synchronizing CUDA one_hot range check on every iteration.
        hard = (idx[..., None] == torch.arange(n, device=x.device)).float()
        if forced is None and self.arm == "learned" and self.training:
            soft = logits.softmax(-1)
            hard = hard + (soft - soft.detach())
        return idx, hard

    def forward(self, batch, depth, *, forced=None, observe=False, cut=None, intervention=None, probes=()):
        cfg, block = self.cfg, self.block
        initial = self.encode(batch)
        h = initial
        queue, routes, record = [], [], {}
        history = [h.detach()] if observe else []
        maps, predictions = [], []
        for r in range(depth):
            if r == cut:
                # Intervene before this iteration's emissions or cue.
                if intervention == "erase":
                    queue = [torch.zeros_like(x) for x in queue]
                elif intervention == "swap":
                    queue = [exchange(x) for x in queue]
                elif intervention == "capture":
                    record = {"h": h.clone(), "queue": [x.clone() for x in queue]}
                else:
                    raise ValueError(intervention)
            if self.task == "late" and r == cfg.loops // 2:
                h = torch.cat((h[:, :-1], h[:, -1:] + self.cue(batch.cue)[:, None]), 1)
            if self.arm == "clock":
                h = h + self.clock.weight[r % cfg.loops]
            if self.arm == "inject" and r:
                h = h + initial / math.sqrt(cfg.loops)
            x = block.ln1(h)
            # All table cells are input context. The last position is the query.
            b, t, _ = x.shape
            q, k, v = (
                a.reshape(b, t, cfg.heads, -1).transpose(1, 2) for a in block.attn.qkv(x).chunk(3, -1)
            )
            msg = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2)
            sealed = self.task == "late" and cfg.seal and r >= cfg.loops // 2
            if sealed:
                # Query sees only itself. Earlier positions are causal and
                # cannot see the query. Queued pre-cue messages still arrive.
                msg = torch.cat((msg[:, :-1], v[:, :, -1:, :].transpose(1, 2)), 1)
            idx, weights = self.route(x, None if forced is None else forced[r])
            routes.append(idx)
            due, queue = deliver(queue, msg, weights.to(msg.dtype))
            # Project only the arriving heads. Empty bins must add exactly zero.
            h = h + block.attn.proj(due.flatten(2))
            h = h + block.mlp(block.ln2(h))
            if r + 1 in probes:
                record[r + 1] = self.read(self.norm(h[:, -1])).float()
            if observe:
                history.append(h.detach())
                scores = q[:, :, -1:].float() @ k.float().transpose(-1, -2)
                if sealed:
                    scores[..., :-1] = -torch.inf
                maps.append((scores.squeeze(2) / math.sqrt(q.size(-1))).softmax(-1))
                predictions.append(self.read(self.norm(h[:, -1])).float())
        logits = self.read(self.norm(h[:, -1])).float()
        trace = {"states": history, "maps": maps, "predictions": predictions} if observe else {}
        return Run(logits, torch.stack(routes), trace, record)


def generator(seed, device):
    return torch.Generator(device=device).manual_seed(seed)


def fit(cfg, task, arm, seed, device, folder):
    """Train learned and its randomly reassigned control in lockstep."""
    names = ("learned", "shuffle") if arm == "shuffle" else (arm,)
    models, optimizers = {}, {}
    for name in names:
        torch.manual_seed(seed)
        model = Looped(cfg, task, name).to(device)
        models[name] = model
        optimizers[name] = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    data = generator(seed + 10000, device)
    perm = generator(seed + 20000, device)
    start = time.monotonic()
    with (folder / "train.jsonl").open("w") as log:
        for step in range(1, cfg.steps + 1):
            batch = sample(task, cfg.batch, cfg.symbols, cfg.hops, data, device)
            targets = {}
            if cfg.teach_hops and task != "late":
                key = batch.starts[:, :1]
                for hop in range(1, cfg.hops):
                    key = batch.table[:, (hop - 1) % batch.table.size(1)].gather(1, key)
                    targets[hop * cfg.loops // cfg.hops] = key.squeeze(1)
            forced = None
            for name, model in models.items():
                opt = optimizers[name]
                opt.zero_grad(set_to_none=True)
                run = model(batch, cfg.loops, forced=forced, probes=targets)
                final = F.cross_entropy(run.logits, batch.target)
                loss = final
                if targets:
                    aux = [F.cross_entropy(run.record[r], y) for r, y in targets.items()]
                    loss = final + torch.stack(aux).mean()
                loss.backward()
                norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                if len(names) == 2 and name == "learned":
                    order = shuffled_indices(cfg.batch, perm, device)
                    forced = run.routes[:, order]
                if step == 1 or step % cfg.log_every == 0 or step == cfg.steps:
                    acc = (run.logits.argmax(1) == batch.target).float().mean().item()
                    row = {
                        "step": step,
                        "arm": name,
                        "loss": loss.item(),
                        "final_ce": final.item(),
                        "acc": acc,
                        "grad_norm": norm.item(),
                        "seconds": time.monotonic() - start,
                    }
                    print(
                        f"{task}/{seed}/{name} {step:5d}  CE {final.item():.4f}  acc {acc:.3f}", flush=True
                    )
                    print(json.dumps(row, allow_nan=False), file=log, flush=True)
    return {k: v.eval() for k, v in models.items()}


def entropy(p):
    return -(p * p.clamp_min(1e-12).log()).sum(-1)


def rank(x):
    """Effective rank from centered covariance eigenvalues, on CPU."""
    x = x.reshape(-1, x.size(-1)).double()
    x = x - x.mean(0)
    eig = torch.linalg.eigvalsh(x.T @ x).clamp_min(0)
    total = eig.sum()
    return entropy(eig / total).exp().item() if total > 0 else 0.0


def rms(x):
    return x.square().mean().sqrt().item()


def diagnostics(run, batch, cfg):
    states = [x.float().cpu() for x in run.trace["states"]]
    maps = torch.stack(run.trace["maps"]).cpu()
    routes = run.routes.cpu()
    preds = torch.stack(run.trace["predictions"]).cpu()
    target = batch.target.cpu()
    arrivals = torch.zeros_like(routes)
    for delay in range(cfg.delay + 1):
        if delay < len(routes):
            arrivals[delay:] += routes[: len(routes) - delay] == delay
    rows = []
    for i, logits in enumerate(preds):
        h = states[i + 1]
        query = h[:, -1]
        probs = logits.softmax(-1)
        hist = F.one_hot(routes[i], cfg.delay + 1).float().mean((0, 1))
        prev = maps[max(0, i - 1)]
        js = entropy((prev + maps[i]) / 2) - (entropy(prev) + entropy(maps[i])) / 2
        delta = h - states[i]

        def cos(a, b):
            return F.cosine_similarity(a, b, dim=-1).mean().item()

        row = {
            "loop": i + 1,
            "accuracy": (logits.argmax(1) == target).float().mean().item(),
            "nll": F.cross_entropy(logits, target).item(),
            "output_entropy": entropy(probs).mean().item(),
            "state_rms": rms(h),
            "update_ratio": rms(delta) / max(rms(states[i]), 1e-12),
            "rank_all": rank(h),
            "rank_query": rank(query),
            "rank_update": rank(delta[:, -1]),
            "cos1": cos(query, states[i][:, -1]),
            "cos2": cos(query, states[i - 1][:, -1]) if i else None,
            "attention_js": js.mean().item() if i else None,
            "sync": hist[:, 0].mean().item(),
            "head_entropy": entropy(hist).mean().item(),
            "empty": (arrivals[i] == 0).float().mean().item(),
            "collision": (arrivals[i] > 1).float().mean().item(),
            "past_horizon": (routes[i] + i >= cfg.loops).float().mean().item() if i < cfg.loops else None,
        }
        for j, head in enumerate(hist.tolist()):
            row.update({f"h{j}_k{k}": p for k, p in enumerate(head)})
        rows.append(row)
    return rows


def assess(logits, base, target):
    other = exchange(target)
    pred = logits.argmax(1)
    true = logits.gather(1, target[:, None])
    donor = logits.gather(1, other[:, None])
    return {
        "acc": (pred == target).float().mean().item(),
        "donor_acc": (pred == other).float().mean().item(),
        "donor_margin": (donor - true).mean().item(),
        "nll": F.cross_entropy(logits, target).item(),
        "flips": (pred != base.argmax(1)).float().mean().item(),
        "kl": F.kl_div(logits.log_softmax(1), base.softmax(1), reduction="batchmean").item(),
    }


@torch.no_grad()
def evaluate(cfg, task, models, seed, device, folder):
    batch = sample(task, cfg.eval_batch, cfg.symbols, cfg.hops, generator(seed + 30000, device), device)
    order = shuffled_indices(cfg.eval_batch, generator(seed + 40000, device), device)
    forced = None
    results = []
    for arm, model in models.items():
        run = model(batch, cfg.depth, forced=forced, observe=True)
        rows = diagnostics(run, batch, cfg)
        write_csv(folder / f"{arm}.csv", rows)
        base = run.trace["predictions"][cfg.loops - 1]
        metrics = dict(
            task=task,
            seed=seed,
            arm=arm,
            parameters=sum(p.numel() for p in model.parameters()),
            **assess(base, base, batch.target),
        )
        for r in sorted({cfg.loops // 2, cfg.loops, min(cfg.loops * 2, cfg.depth), cfg.depth}):
            metrics[f"acc_{r}"] = rows[r - 1]["accuracy"]
        for key in ("rank_query", "rank_update", "cos1", "cos2", "update_ratio", "attention_js"):
            metrics[key] = rows[cfg.loops - 1][key]
        for key in ("empty", "collision", "past_horizon", "sync", "head_entropy"):
            metrics[key] = statistics.mean(x[key] for x in rows[: cfg.loops])
        # Same starting computation. Only already pending slots change at the cut.
        for op in ("erase", "swap"):
            trial = model(batch, cfg.loops, forced=forced, cut=cfg.loops // 2, intervention=op)
            for key, value in assess(trial.logits, base, batch.target).items():
                metrics[f"{op}_{key}"] = value
        # Erasing can itself raise donor odds just by destroying confidence.
        metrics["swap_vs_erase"] = metrics["swap_donor_margin"] - metrics["erase_donor_margin"]
        metrics["swap_donor_gain"] = metrics["swap_donor_acc"] - metrics["erase_donor_acc"]
        metrics["erase_cost"] = metrics["acc"] - metrics["erase_acc"]
        metrics["swap_pull"] = metrics["swap_donor_margin"] - metrics["donor_margin"]
        metrics["tail_acc"] = (
            statistics.mean(x["accuracy"] for x in rows[-min(8, cfg.depth - cfg.loops) :])
            if cfg.depth > cfg.loops
            else None
        )
        metrics["late_gain"] = metrics["acc"] - metrics[f"acc_{cfg.loops // 2}"]
        metrics["replay_cost"] = None
        metrics["timing_cost"] = None
        metrics["timing_changed"] = None
        metrics["gate_cost"] = None
        metrics["gate_changed"] = None
        results.append(metrics)
        print(
            f"  {arm}: held out {metrics['acc']:.3f}  erase cost {metrics['erase_cost']:+.3f}"
            f"  swap pull {metrics['swap_pull']:+.3f}",
            flush=True,
        )
        if arm == "learned":
            forced = run.routes[:, order]
            # Separate reliance on the learned policy at inference from the
            # ability of a separately trained model to adapt to a noisy schedule.
            replay = model(batch, cfg.loops, forced=forced)
            metrics["replay_cost"] = metrics["acc"] - assess(replay.logits, base, batch.target)["acc"]
            original = run.routes[: cfg.loops]
            gated = gate_replay(original, order)
            trial = model(batch, cfg.loops, forced=gated)
            metrics["gate_cost"] = metrics["acc"] - assess(trial.logits, base, batch.target)["acc"]
            metrics["gate_changed"] = (original != gated).float().mean().item()
            timing_order = torch.randperm(
                cfg.eval_batch, generator=generator(seed + 50000, device), device=device
            )
            shuffled = timing_replay(original, timing_order)
            trial = model(batch, cfg.loops, forced=shuffled)
            metrics["timing_cost"] = metrics["acc"] - assess(trial.logits, base, batch.target)["acc"]
            metrics["timing_changed"] = (original != shuffled).float().mean().item()
    return results


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def summary(folder, results):
    write_csv(folder / "scores.csv", results)
    lookup = {(r["task"], r["seed"], r["arm"]): r for r in results}
    rows = []
    for task in TASKS:
        for ref in ("sync", "shuffle", "heads", "clock", "inject", "lag"):
            pairs = [
                (r, lookup[task, r["seed"], ref])
                for r in results
                if r["task"] == task and r["arm"] == "learned" and (task, r["seed"], ref) in lookup
            ]
            if not pairs:
                continue
            row = {"task": task, "contrast": f"learned-{ref}", "seeds": len(pairs)}
            for key in (
                "acc",
                "late_gain",
                "nll",
                "erase_cost",
                "swap_pull",
                "swap_vs_erase",
                "swap_donor_gain",
                "rank_query",
                "rank_update",
                "tail_acc",
            ):
                if pairs[0][0][key] is None:
                    continue
                diff = [a[key] - b[key] for a, b in pairs]
                row[key] = statistics.mean(diff)
                row[key + "_sd"] = statistics.stdev(diff) if len(diff) > 1 else None
            rows.append(row)
    if rows:
        write_csv(folder / "paired.csv", rows)


def plot_depth(path, curves, horizon):
    """Write an offline SVG of mean accuracy and query rank over depth."""
    palette = ("#3d4354", "#9c7399", "#d75637", "#d59411", "#007560", "#728bb7", "#2452bb")
    depth = len(next(iter(curves.values())))
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 510" width="900" height="510">',
        '<rect width="900" height="510" fill="white"/>',
        '<g font-family="system-ui,sans-serif" font-size="13" fill="#303848">',
    ]
    for i, (arm, color) in enumerate(zip(ARMS, palette, strict=True)):
        if any(name == arm for name, seed in curves):
            lines.append(f'<text x="{68 + i * 115}" y="26" fill="{color}" font-weight="bold">{arm}</text>')

    def x(r):
        return 65 + 810 * (r - 1) / (depth - 1)

    for key, label, bottom in (
        ("accuracy", "Accuracy", 216),
        ("rank_query", "Effective rank of query states", 442),
    ):
        ceiling = (
            1
            if key == "accuracy"
            else max(1, math.ceil(max(float(r[key]) for c in curves.values() for r in c)))
        )
        lines.append(f'<text x="65" y="{bottom - 156}" font-weight="bold">{label}</text>')
        for j in range(5):
            y = bottom - 35 * j
            tick = f"{25 * j}%" if key == "accuracy" else f"{ceiling * j / 4:g}"
            lines.append(f'<text x="55" y="{y + 4}" text-anchor="end">{tick}</text>')
            lines.append(f'<path d="M65 {y}H875" stroke="#dce1e8"/>')
        lines.append(f'<path d="M{x(horizon)} {bottom}v-140" stroke="#465364" stroke-dasharray="4,4"/>')
        for arm, color in zip(ARMS, palette, strict=True):
            selected = [c for (a, _), c in curves.items() if a == arm]
            if not selected:
                continue
            means = [
                statistics.mean(float(row[key]) for row in group) for group in zip(*selected, strict=True)
            ]
            points = " ".join(
                f"{x(r):.1f},{bottom - 140 * v / ceiling:.1f}" for r, v in enumerate(means, 1)
            )
            lines.append(
                f'<polyline points="{points}" stroke="{color}" stroke-width="2.4" fill="none"><title>{arm}</title></polyline>'
            )
    for tick in sorted({1, horizon, depth, *range(1 + depth // 4, depth, max(1, depth // 4))}):
        if tick not in (1, horizon, depth) and min(abs(x(tick) - x(v)) for v in (1, horizon, depth)) < 30:
            continue
        lines.append(f'<text x="{x(tick)}" y="464" text-anchor="middle">{tick}</text>')
    lines.append(
        f'<text x="65" y="494">Loop depth · dashed line at training depth {horizon} · means over seeds</text></g></svg>'
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def config(args=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    p.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    for name, default in {
        "steps": 2000,
        "batch": 64,
        "eval_batch": 512,
        "log_every": 250,
        "loops": 8,
        "depth": 64,
        "width": 128,
        "heads": 4,
        "delay": 3,
        "symbols": 8,
        "hops": 3,
    }.items():
        p.add_argument("--" + name.replace("_", "-"), dest=name, type=int, default=default)
    p.add_argument("--lr", type=float, default=0.0005)
    p.add_argument("--seal", action="store_true", help="late task: prevent table rereads from cue onward")
    p.add_argument(
        "--teach-hops",
        action="store_true",
        help="also supervise intermediate endpoints in pointer and compose",
    )
    p.add_argument("--save", action="store_true", help="retain final weights")
    p.add_argument("--resume", action="store_true", help="skip completed task/seed/arm groups")
    cfg = p.parse_args(args)
    if (
        min(cfg.steps, cfg.log_every, cfg.width, cfg.heads, cfg.delay, cfg.hops, cfg.lr) <= 0
        or cfg.width % cfg.heads
    ):
        p.error("positive sizes and learning rate required, width must divide evenly into heads")
    if cfg.loops < 2 or cfg.depth < cfg.loops or cfg.symbols < 2:
        p.error("need depth >= loops >= 2 and symbols >= 2")
    if any(n < 4 or n % 2 for n in (cfg.batch, cfg.eval_batch)):
        p.error("both batch sizes must be even and >= 4")
    if cfg.teach_hops and cfg.hops > cfg.loops:
        p.error("--teach-hops requires hops <= loops")
    if cfg.resume and not cfg.out:
        p.error("resume needs --out")
    if min(cfg.seeds) < 0 or any(len(set(s)) != len(s) for s in (cfg.arms, cfg.tasks, cfg.seeds)):
        p.error("nonnegative seeds only, no duplicate arms, tasks or seeds")
    return cfg


def main(args=None):
    cfg = config(args)
    device = torch.device(cfg.device)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    folder = cfg.out or Path("runs") / f"loop_shift_{time.time_ns()}"
    settings = {k: v for k, v in vars(cfg).items() if k not in ("out", "resume")}
    settings.update(
        torch=str(torch.__version__),
        hardware=torch.cuda.get_device_name(device) if device.type == "cuda" else device.type,
    )
    manifest = folder / "config.json"
    if cfg.resume:
        if json.loads(manifest.read_text()) != settings:
            raise ValueError("resume configuration mismatch")
    else:
        folder.mkdir(parents=True)
        manifest.write_text(json.dumps(settings, indent=2))
        (folder / ".gitignore").write_text("*.pt\n")
    print(folder, settings["hardware"], flush=True)
    results = []
    for task in cfg.tasks:
        curves = {}
        for seed in cfg.seeds:
            for arm in cfg.arms:
                if arm == "learned" and "shuffle" in cfg.arms:
                    continue
                sub = folder / f"{task}_s{seed}_{arm}"
                sub.mkdir(exist_ok=True)
                path = sub / "results.json"
                if not path.exists():
                    models = fit(cfg, task, arm, seed, device, sub)
                    rows = evaluate(cfg, task, models, seed, device, sub)
                    if cfg.save:
                        for name, model in models.items():
                            torch.save(model.state_dict(), sub / f"{name}.pt")
                    temp = path.with_suffix(".tmp")
                    temp.write_text(json.dumps(rows, indent=2, allow_nan=False))
                    temp.replace(path)
                group = json.loads(path.read_text())
                for row in group:
                    name = row["arm"]
                    with (sub / f"{name}.csv").open(newline="") as trace:
                        curves[name, seed] = list(csv.DictReader(trace))
                results.extend(group)
                summary(folder, results)
        plot_depth(folder / f"{task}.svg", curves, cfg.loops)


if __name__ == "__main__":
    main()
