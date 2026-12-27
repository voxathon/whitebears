"""Railway switching experiments. See RAILWAY.md for controls and metrics."""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .loop_shift import deliver

CASES = ("hold", "active", "inactive", "redundant", "rejoin", "multi", "depart", "latent", "control")
ARMS = ("sync", "lag", "heads", "learned", "shuffle", "uniform")


def oracle(edges, switches, start):
    """Follow selected edges in batch. Junction IDs 0..N-1, terminals N..N+C-1."""
    n = edges.shape[1]
    row = np.arange(len(start))
    position = start.copy()
    hops = np.zeros_like(start)
    for _ in range(n):
        live = position < n
        if not live.any():
            break
        node = np.minimum(position, n - 1)
        position = np.where(live, edges[row, node, switches[row, node]], position)
        hops += live
    if (position < n).any():
        raise ValueError("active route cycles")
    return position - n, hops


@dataclass
class Episode:
    edges: torch.Tensor  # [batch,junction,2], shuffled adjacency compiled once
    initial: torch.Tensor
    start: torch.Tensor
    # Before tick t: sparse absolute writes (-1 means no report), new read address.
    events: dict
    targets: torch.Tensor  # [ticks,batch], invisible to model
    hops: torch.Tensor


def generate(cfg, rng, length, case, ticks, edits=(), batch=None):
    """Construct a planted path in a random topological order, then hide that order."""
    n, c = cfg.nodes, cfg.terminals
    length = np.asarray(length)
    b = batch or cfg.batch
    length = np.broadcast_to(length, (b,))
    if length.min() < 1 or length.max() > n - 3 or c < 3:
        raise ValueError("allow three off-route junctions and three distinct terminals")
    if isinstance(case, str):
        case = np.full(b, case)
    else:
        case = np.asarray(case)
    if case.shape != (b,) or not np.isin(case, CASES).all():
        raise ValueError("unknown case")
    row = np.arange(b)
    nodes = np.arange(n)

    def random_order(size):
        return rng.random((b, size)).argsort(1)

    # A backbone of length L, then B (unused switch), R (rejoin) and D (distractor).
    # Noise edges always go strictly forward and the two tracks are distinct.
    size = n + c - 1 - nodes
    on = rng.integers(0, size, size=(b, n)) + nodes + 1
    off = rng.integers(0, size - 1, size=(b, n)) + nodes + 1
    off += off >= on
    on = np.where(nodes < length[:, None] - 1, nodes + 1, on)
    fork = rng.integers(0, length)
    branch, rejoin, distract = length, length + 1, length + 2
    on[row, length - 1] = n
    off = np.where(off == on, np.where(on == n, n + 1, n), off)
    # Three random terminal identities. The dormant fork has two distinct answers.
    on[row, branch], off[row, branch] = n + 1, n + 2
    off[row, fork] = branch
    on[row, rejoin], off[row, rejoin] = n, n + 1
    join = case == "rejoin"
    off[row[join], fork[join]] = rejoin[join]
    # Select a fork along the route. The rejoin detour reaches the same terminal.
    state = rng.integers(2, size=(b, n))
    node_id = random_order(n)
    ids = np.concatenate((node_id, n + random_order(c)), axis=1)
    edge = np.empty((b, n, 2), dtype=np.int64)
    edge[row[:, None], node_id, state] = ids[row[:, None], on]
    edge[row[:, None], node_id, 1 - state] = ids[row[:, None], off]
    switch = np.empty_like(state)
    switch[row[:, None], node_id] = state
    initial = switch.copy()
    start = node_id[:, 0].copy()
    current = start.copy()
    fork, branch, distract = (node_id[row, x] for x in (fork, branch, distract))
    timeline = (0, *edits, ticks)
    if any(a >= z for a, z in pairwise(timeline)):
        raise ValueError("edits must be ordered and inside episode")
    answers = np.empty((ticks, b), dtype=np.int64)
    hops = np.empty_like(answers)
    events = {}

    def tensor(x):
        return torch.as_tensor(x, device=cfg.device)

    for phase, (t, end) in enumerate(pairwise(timeline)):
        if phase:
            report = np.full_like(state, -1)

            def write(which, where, flip=True, report=report):
                mask = np.isin(case, which)
                at = (row[mask], where[mask])
                if flip:
                    switch[at] = 1 - switch[at]
                report[at] = switch[at]

            if phase == 1:
                write(["active", "rejoin", "multi"], fork)
                write(["inactive", "multi", "latent"], branch)
                write(["control"], branch, False)
                write(["redundant"], fork, False)
                current = np.where(case == "depart", branch, current)
            elif phase == 2:
                write(["latent", "control"], fork)
                write(["active", "multi", "rejoin"], fork)
                current = np.where(case == "depart", start, current)
            elif phase == 3:
                write(["latent", "control"], fork)
            events[t] = (tensor(report), tensor(current.copy()))
        ans, distance = oracle(edge, switch, current)
        answers[t:end] = ans
        hops[t:end] = distance
    if len(edits) >= 2 and edits[1] - edits[0] >= 2:
        # D is downstream of neither A nor B on either selected route.
        mid = (edits[0] + edits[1]) // 2
        report = np.full_like(state, -1)
        keep = np.isin(case, ["latent", "control"])
        at = (row[keep], distract[keep])
        report[at] = 1 - initial[at]
        events[mid] = (tensor(report), events[edits[0]][1])
    return Episode(tensor(edge), tensor(initial), tensor(start), events, tensor(answers), tensor(hops))


@dataclass
class State:
    h: torch.Tensor
    queue: list
    switches: torch.Tensor | None
    start: torch.Tensor


class Railway(nn.Module):
    """Tied two-neighbor graph attention with recurrent junction memory."""

    def __init__(self, cfg, arm):
        super().__init__()
        self.arm = arm
        self.cfg = cfg
        self.view = cfg.view
        d, h = cfg.width, cfg.heads
        self.init = nn.Embedding(2, d)
        self.write = nn.Embedding(2, d)
        self.terminal = nn.Embedding(cfg.terminals, d)
        self.norm = nn.LayerNorm(d)
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * d)
        # A junction must be able to distinguish its two outgoing tracks.
        self.side = nn.Linear(d, 2 * h)
        self.output = nn.Linear(d, d, bias=False)
        self.mlp = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.read = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, cfg.terminals))
        if arm == "learned":
            self.router = nn.Linear(d, h * (cfg.delay + 1))
        fixed = torch.arange(h) % (cfg.delay + 1)
        if arm != "heads":
            fixed.fill_(int(arm == "lag"))
        self.register_buffer("fixed", fixed)

    def initial(self, ep):
        return State(self.init(ep.initial), [], ep.initial if self.view == "open" else None, ep.start)

    def step(self, state, edges, event=None, forced=None):
        cfg = self.cfg
        h, sw, start = state.h, state.switches, state.start
        if event is not None:
            update, start = event
            mask = update >= 0
            if self.view == "open":
                sw = torch.where(mask, update, sw)
            else:
                h = h + mask.unsqueeze(-1) * self.write(update.clamp_min(0))
        if self.view == "open":
            h = h + self.init(sw)
        b, n, d = h.shape
        heads = cfg.heads
        x = self.norm(h)
        nodes = torch.cat((x, self.terminal.weight.expand(b, -1, -1)), dim=1)
        kv = self.kv(nodes)
        paired = kv.gather(1, edges.reshape(b, -1, 1).expand(-1, -1, 2 * d))
        k, v = paired.reshape(b, n, 2, 2, heads, d // heads).unbind(3)
        q = self.q(x).reshape(b, n, 1, heads, d // heads)
        score = (q * k).sum(-1) / (d // heads) ** 0.5 + self.side(x).reshape(b, n, 2, heads)
        msg = (score.softmax(2).unsqueeze(-1) * v).sum(2)
        choices = cfg.delay + 1
        if forced is not None:
            idx = forced
        elif self.arm == "learned":
            logits = self.router(x).view(b, n, heads, choices)
            idx = logits.argmax(-1)
        elif self.arm in ("uniform", "shuffle"):
            raise ValueError("external schedule required")
        else:
            idx = self.fixed.expand(b, n, -1)
        w = (idx[..., None] == torch.arange(choices, device=h.device)).to(h.dtype)
        if self.arm == "learned" and forced is None and self.training:
            soft = logits.softmax(-1)
            w = w + (soft - soft.detach())
        due, queue = deliver(state.queue, msg, w)
        h = h + self.output(due.flatten(2))
        h = h + self.mlp(h)
        out = self.read(h.gather(1, start[:, None, None].expand(-1, 1, d)).squeeze(1))
        return State(h, queue, sw, start), out, idx


def external_schedule(cfg, ep, arm, rng):
    if arm != "uniform":
        return None
    return torch.randint(
        cfg.delay + 1, (*ep.targets.shape, cfg.nodes, cfg.heads), generator=rng, device=cfg.device
    )


def run(model, ep, forced=None, shock=None, probe=None):
    state = model.initial(ep)
    outputs, choices = [], []
    for t in range(len(ep.targets)):
        if shock and t == shock[0]:
            _, part, scale, rng = shock

            def disturb(x, rng=rng, scale=scale):
                noise = torch.randn(x.shape, generator=rng, device=x.device)
                return x + scale * noise * x.square().mean(tuple(range(1, x.ndim)), keepdim=True).sqrt()

            if part == "residual":
                state.h = disturb(state.h)
            elif part == "queue":
                state.queue = [disturb(x) for x in state.queue]
            else:
                raise ValueError(part)
        state, out, idx = model.step(
            state, ep.edges, ep.events.get(t), None if forced is None else forced[t]
        )
        if probe is not None and t == probe[0]:
            # Same trained readout at the dormant switch, without modifying state.
            sub = state.h.gather(1, probe[1][:, None, None].expand(-1, 1, state.h.size(-1)))
            probe[2].append(model.read(sub.squeeze(1)).argmax(-1).cpu())
        outputs.append(out)
        choices.append(idx)
    return torch.stack(outputs), torch.stack(choices)


def make_models(cfg, seed, arm):
    models = {}
    for name in ("learned", "shuffle") if arm == "shuffle" else (arm,):
        torch.manual_seed(seed)
        models[name] = Railway(cfg, name).to(cfg.device)
    return models


def train(cfg, models, seed, log):
    rng = np.random.default_rng(seed + 100)
    permutations = np.random.default_rng(seed + 300)
    routes = torch.Generator(device=cfg.device).manual_seed(seed + 200)
    opt = {name: torch.optim.AdamW(m.parameters(), lr=cfg.lr) for name, m in models.items()}
    for i in range(1, cfg.steps + 1):
        span = cfg.loops
        # Independently sample route length, event and unannounced readout.
        lengths = rng.integers(1, cfg.train_hops + 1, cfg.batch)
        cases = rng.choice(CASES, cfg.batch)
        # Keep some answer-changing edits in effect through the final readout.
        edits = (span,) if rng.random() < 0.35 else (span, 2 * span)
        ep = generate(cfg, rng, lengths, cases, 3 * span, edits)
        # Draw the same times under either objective to keep the graph stream paired.
        times = [int(rng.integers((p + 1) * span - span // 2, (p + 1) * span)) for p in range(3)]
        if cfg.loss == "final":
            times = [3 * span - 1]
        forced = None
        for name, m in models.items():
            opt[name].zero_grad(set_to_none=True)
            if name == "uniform":
                forced = external_schedule(cfg, ep, name, routes)
            output, idx = run(m, ep, forced)
            scores, target = output[times].flatten(0, 1), ep.targets[times].flatten()
            loss = F.cross_entropy(scores, target)
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt[name].step()
            if name == "learned" and "shuffle" in models:
                forced = idx.roll(int(permutations.integers(1, cfg.batch)), 1)
            if i == 1 or i % cfg.log_every == 0 or i == cfg.steps:
                acc = (scores.argmax(1) == target).float().mean().item()
                line = {"step": i, "arm": name, "ce": loss.item(), "acc": acc}
                print(json.dumps(line, allow_nan=False), file=log, flush=True)
                print(f"{cfg.view}/{seed}/{name} {i:5d}  CE {loss.item():.4f} acc {acc:.3f}", flush=True)
    for m in models.values():
        m.eval()


def config(args=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--views", nargs="+", choices=["open", "sealed"], default=["sealed"])
    p.add_argument("--arms", nargs="+", choices=ARMS, default=["sync", "shuffle"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--loss", choices=["random", "final"], default="random")
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--shock", type=float, default=0.5)
    p.add_argument("--save", action="store_true")
    p.add_argument("--resume", action="store_true")
    for key, value in {
        "nodes": 16,
        "terminals": 8,
        "width": 64,
        "heads": 4,
        "delay": 3,
        "steps": 2000,
        "batch": 32,
        "eval_batch": 128,
        "loops": 6,
        "train_hops": 4,
        "depth": 64,
        "log_every": 100,
    }.items():
        p.add_argument("--" + key.replace("_", "-"), type=int, default=value)
    cfg = p.parse_args(args)
    if cfg.nodes < cfg.train_hops + 3 or cfg.terminals < 3:
        p.error("need nodes >= train-hops + 3 and at least 3 terminals")
    if cfg.loops < 2 or cfg.depth < 4 * cfg.loops:
        p.error("need loops >= 2 and depth >= 4*loops")
    if (
        min(cfg.steps, cfg.train_hops, cfg.width, cfg.heads, cfg.delay, cfg.log_every, cfg.lr, cfg.shock)
        <= 0
        or cfg.width % cfg.heads
    ):
        p.error("positive sizes, lr and shock required, width must be divisible by heads")
    if min(cfg.batch, cfg.eval_batch) < 2 or min(cfg.seeds) < 0:
        p.error("batch sizes >= 2 and nonnegative seeds required")
    if any(len(s) != len(set(s)) for s in (cfg.arms, cfg.views, cfg.seeds)):
        p.error("no duplicate arms, views or seeds")
    if cfg.resume and not cfg.out:
        p.error("resume requires --out")
    return cfg


def mean(values):
    return float(values.mean()) if values.size else None


def segment(correct, start, end):
    """Zero-based, half-open window. Latency counts the first post-event tick as 1."""
    hit = correct[start:end]
    prev = correct[start - 1] if start else np.ones(hit.shape[1], dtype=bool)
    success = hit.any(0)
    seen = np.logical_or.accumulate(hit)
    lost = np.logical_or.accumulate(seen & ~hit)
    recovered = (lost & hit).any(0)
    streak = (seen & ~lost).sum(0)
    first = hit.argmax(0) + 1
    # Failing examples contribute window length + 1 to the censored mean.
    return {
        "before": mean(prev) if start else None,
        "end_acc": mean(hit[-1]),
        "ever_correct": mean(success),
        "first_hit": mean(first[success]),
        "censored_latency": mean(np.where(success, first, len(hit) + 1)),
        "unbroken_if_correct": mean(hit.all(0)[prev]) if start else None,
        "solved_then_kept": mean(~lost[-1, success]),
        "first_streak": mean(streak[success]),
        "regained": mean(recovered[lost[-1]]),
    }


def recovery(clean, trial, cut):
    """Exclude mistakes the clean continuation would also have made."""
    damaged = clean[cut - 1] & clean[cut] & ~trial[cut]
    return {
        "damaged": int(damaged.sum()),
        "recovered": mean(trial[cut + 1 :, damaged].any(0)),
        "recovered_at_end": mean(trial[-1, damaged]),
    }


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def example(ep, logits):
    """One real graph and its predictions, for visual replay."""
    return {
        "edges": ep.edges[0].tolist(),
        "initial": ep.initial[0].tolist(),
        "start": int(ep.start[0]),
        "events": {t: [v[0].tolist(), int(s[0])] for t, (v, s) in ep.events.items()},
        "truth": ep.targets[:, 0].tolist(),
        "prob": logits[:, 0].softmax(-1).tolist(),
    }


@torch.no_grad()
def evaluate(cfg, models, seed, folder):
    # Restrict reductions to CPU. No per-example GPU synchronization.
    depth, span = cfg.depth, cfg.loops
    batch = cfg.eval_batch
    n = cfg.nodes - 3
    lengths = sorted(
        {*range(1, cfg.train_hops + 1), n, *[2**i for i in range(n.bit_length()) if 2**i <= n]}
    )
    scores, curves, examples = [], [], {}

    def trial(ep, offset, part=None, overrides=None, probe_at=None):
        g = torch.Generator(device=cfg.device).manual_seed(seed + 500 + offset)
        order = 1 + offset % (batch - 1)
        results = {}
        for name, m in models.items():
            forced = external_schedule(cfg, ep, name, g)
            if name == "shuffle":
                forced = results["learned"][1].roll(order, 1)
            if overrides and name in ("shuffle", "uniform"):
                forced = overrides[name][1]
            shock = None
            if part:
                noise = torch.Generator(device=cfg.device).manual_seed(seed + 1000 + offset)
                shock = (span, part, cfg.shock, noise)
            probe = None
            if probe_at is not None:
                branch = ep.events[span][0].argmax(1)
                probe = (probe_at, branch, [])
            logits, idx = run(m, ep, forced, shock, probe)
            results[name] = (logits.cpu(), idx, probe[2][0] if probe else None)
        return results

    def record(name, case, ep, logits):
        truth = ep.targets.cpu()
        pred = logits.argmax(-1)
        correct = (pred == truth).numpy()
        nll = (
            F.cross_entropy(logits.flatten(0, 1), truth.flatten(), reduction="none").view_as(truth).mean(1)
        )
        dist = ep.hops.cpu().float().mean(1)
        for t in range(len(truth)):
            curves.append(
                {
                    "arm": name,
                    "case": case,
                    "loop": t + 1,
                    "accuracy": mean(correct[t]),
                    "nll": float(nll[t]),
                    "mean_hops": float(dist[t]),
                }
            )
        return correct

    for hops in lengths:
        ep = generate(cfg, np.random.default_rng(seed + 2000 + hops), hops, "hold", depth, batch=batch)
        for name, (logits, _, _) in trial(ep, hops).items():
            correct = record(name, f"hold_{hops}", ep, logits)
            scores.append(
                {
                    "arm": name,
                    "case": "hold",
                    "hops": hops,
                    "at_span": mean(correct[span - 1]),
                    "at_train_end": mean(correct[3 * span - 1]),
                    "survival": mean(correct[3 * span :].all(0)[correct[3 * span - 1]]),
                    **segment(correct, 0, depth),
                }
            )
    rng = np.random.default_rng(seed + 3000)
    lengths = rng.integers(1, cfg.train_hops + 1, batch)
    for case in CASES[1:7]:
        ep = generate(
            cfg, np.random.default_rng(seed + 4000), lengths, case, 3 * span, (span, 2 * span), batch
        )
        for name, (logits, _, _) in trial(ep, 0).items():
            correct = record(name, case, ep, logits)
            scores.append(
                {
                    "arm": name,
                    "case": case,
                    "restored": mean(correct[-1]),
                    **segment(correct, span, 2 * span),
                }
            )

    # Matched counterfactuals vary only the report about B. Reuse the same
    # external schedules so a correlated change in donor traffic cannot help.
    for gap in sorted({span, depth - 3 * span}):
        reveal = span + gap
        deadline = reveal + span
        restore = reveal + 4 * span

        def paired(case, reveal=reveal, restore=restore):
            return generate(
                cfg,
                np.random.default_rng(seed + 5000),
                lengths,
                case,
                restore + span,
                (span, reveal, restore),
                batch,
            )

        ep = paired("latent")
        other = paired("control")
        primary = trial(ep, 1, probe_at=reveal - 1)
        control = trial(other, 1, overrides=primary, probe_at=reveal - 1)
        for name, (logits, _, _) in primary.items():
            label = f"latent_{gap}"
            correct = record(name, label, ep, logits)
            alt = control[name][0]
            matched = record(name, f"control_{gap}", other, alt)
            local = (primary[name][2] == ep.targets[reveal].cpu()) & (
                control[name][2] == other.targets[reveal].cpu()
            )
            pair_curve = correct & matched
            both = pair_curve[deadline - 1]
            scores.append(
                {
                    "arm": name,
                    "case": label,
                    "local_pair": mean(local.numpy()),
                    "paired_if_local": mean(both[local.numpy()]),
                    "restored": mean(correct[-1]),
                    "control_acc": mean(matched[deadline - 1]),
                    "paired_2x": mean(pair_curve[reveal + 2 * span - 1]),
                    "paired_4x": mean(pair_curve[restore - 1]),
                    "paired_acc": mean(both),
                    "pre_diversion": mean(correct[reveal - 1] & matched[reveal - 1]),
                    **segment(correct, reveal, deadline),
                }
            )
            examples[name] = [example(ep, logits), example(other, alt)]
            for sample in examples[name]:
                sample["deadline"] = deadline

    ep = generate(cfg, np.random.default_rng(seed + 6000), lengths, "hold", depth, batch=batch)
    clean = trial(ep, 2)
    for part in ("residual", "queue"):
        perturbed = trial(ep, 2, part, clean)
        for name, (logits, _, _) in perturbed.items():
            if part == "queue" and name == "sync":
                continue
            base = (clean[name][0].argmax(-1) == ep.targets.cpu()).numpy()
            correct = record(name, part, ep, logits)
            scores.append(
                {
                    "arm": name,
                    "case": part,
                    "clean_end": mean(base[-1]),
                    **recovery(base, correct, span),
                    **segment(correct, span, depth),
                }
            )
    write_csv(folder / "curves.csv", curves)
    traces = json.dumps(examples, allow_nan=False, separators=(",", ":"))
    (folder / "examples.json").write_text(traces)
    layout = Path(__file__).with_name("railway.html").read_text(encoding="utf-8")
    (folder / "replay.html").write_text(layout.replace("/*DATA*/", traces), encoding="utf-8")
    frontier = []
    for name in models:
        valid = [
            r
            for r in curves
            if r["arm"] == name and r["case"].startswith("hold_") and r["accuracy"] >= 0.95
        ]
        for tick in range(1, depth + 1):
            best = max((int(r["case"][5:]) for r in valid if r["loop"] == tick), default=0)
            frontier.append({"arm": name, "loop": tick, "longest_tested_at_95": best})
    write_csv(folder / "frontier.csv", frontier)
    return [dict(view=cfg.view, seed=seed, **r) for r in scores]


def main(args=None):
    cfg = config(args)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    folder = cfg.out or Path("runs") / f"railway_{time.time_ns()}"
    settings = {k: v for k, v in vars(cfg).items() if k not in ("out", "resume")}
    settings.update(torch=str(torch.__version__), threads=torch.get_num_threads())
    manifest = folder / "config.json"
    if cfg.resume:
        if json.loads(manifest.read_text()) != settings:
            raise ValueError("resume configuration mismatch")
    else:
        folder.mkdir(parents=True)
        manifest.write_text(json.dumps(settings, indent=2))
        (folder / ".gitignore").write_text("*.pt\n")
    print(folder, cfg.device, flush=True)
    all_rows = []
    for view in cfg.views:
        cfg.view = view
        for seed in cfg.seeds:
            for arm in cfg.arms:
                if arm == "learned" and "shuffle" in cfg.arms:
                    continue
                sub = folder / f"{view}_s{seed}_{arm}"
                sub.mkdir(exist_ok=True)
                path = sub / "scores.json"
                if not path.exists():
                    models = make_models(cfg, seed, arm)
                    with (sub / "train.jsonl").open("w") as log:
                        train(cfg, models, seed, log)
                    if cfg.save:
                        for name, m in models.items():
                            torch.save(m.state_dict(), sub / f"{name}.pt")
                    rows = evaluate(cfg, models, seed, sub)
                    temp = path.with_suffix(".tmp")
                    temp.write_text(json.dumps(rows, indent=2, allow_nan=False))
                    temp.replace(path)
                results = json.loads(path.read_text())
                for r in results:
                    if r.get("paired_acc") is not None:
                        print(f"  {r['arm']} {r['case']} both correct {r['paired_acc']:.3f}", flush=True)
                all_rows.extend(results)
                write_csv(folder / "scores.csv", all_rows)


if __name__ == "__main__":
    main()
