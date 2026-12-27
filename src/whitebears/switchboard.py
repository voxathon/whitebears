"""Models and counterfactuals for the overnight battery. No CLI side effects."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from . import loop_shift as ls
from . import railway as rail

# The following policies use a separate trained donor with no gradient path.
DONOR = {"shuffle", "scramble", "marginal", "matched_drop"}
RANDOM = {"uniform", "jitter", "fixed_sample"}
DENSE = {"addresses", "tape", "slots4", "slots12", "stream"}
MODS = {"unit", "leak", "strong", "overwrite", "placebo", "refresh"}


def gen(seed, device):
    return torch.Generator(device=device).manual_seed(seed)


def schedule(policy, shape, cfg, rng, donor=None, paired=False):
    """Shape [iterations,batch,positions,heads]. -1 means no delivery (LM only)."""
    r, b, t, h = shape
    device = cfg.device

    def rand(n, dims):
        return torch.randint(n, dims, generator=rng, device=device)

    if policy == "uniform":
        return rand(cfg.delay + 1, shape)
    if policy == "jitter":
        return (torch.arange(h, device=device) % (cfg.delay + 1) + rand(3, shape) - 1).clamp(0, cfg.delay)
    if policy == "fixed_sample":
        return rand(cfg.delay + 1, (1, b, t, h)).expand(shape)
    if policy not in DONOR:
        return None
    if donor is None or tuple(donor.shape) != tuple(shape):
        raise ValueError("missing or incompatible donor")
    # Whole histories, or different offsets for each time/site/head. Use
    # nonzero pair offsets on late so no route comes from a matched twin.
    stride = 2 if paired else 1
    count = b // stride
    dims = (1, 1, 1, 1) if policy in {"shuffle", "matched_drop"} else (r, 1, t, h)
    offset = stride * (1 + rand(count - 1, dims))
    ids = (torch.arange(b, device=device)[None, :, None, None] + offset) % b
    result = donor.gather(1, ids.expand(shape))
    if policy == "marginal":
        # Independent uniform time permutation per site and head. Exact
        # per-head counts, including late arrivals, but destroy the clock.
        perm = torch.rand((r, 1, t, h), generator=rng, device=device).argsort(0)
        result = result.gather(0, perm.expand(shape))
    if policy == "matched_drop":
        # Match the donor's final-horizon gates with immediate delivery.
        deadline = torch.arange(r, 0, -1, device=device)[:, None, None, None]
        result = torch.where(result < deadline, 0, -1)
    return result


class Late(ls.Looped):
    """Additional controls, otherwise identical to loop_shift.Looped."""

    def __init__(self, cfg, policy):
        super().__init__(cfg, "late", policy if policy in ls.ARMS else "sync")
        self.policy = policy
        if policy == "binary":
            self.gate = nn.Linear(cfg.width, cfg.heads)
        if policy == "static":
            self.router = nn.Linear(cfg.width, cfg.heads * (cfg.delay + 1))
            self.arm = "learned"

    def forward(self, *args, **kwargs):
        self.initial_route = None
        return super().forward(*args, **kwargs)

    def route(self, x, forced):
        if forced is not None:
            return super().route(x, forced)
        if self.policy == "static":
            if self.initial_route is None:
                self.initial_route = super().route(x, None)
            return self.initial_route
        if self.policy == "binary":
            p = self.gate(x).sigmoid()
            hard = p >= 0.5
            w = hard.float() + (p - p.detach()) if self.training else hard.float()
            return hard.long() - 1, F.pad(w.unsqueeze(-1), (0, self.cfg.delay))
        return super().route(x, None)


def gather(h, idx):
    return h.gather(1, idx.unsqueeze(-1).expand(-1, -1, h.shape[-1]))


class Wired(rail.Railway):
    def __init__(self, cfg, policy):
        super().__init__(cfg, policy if policy in rail.ARMS else "sync")
        self.policy = policy

    def read_at(self, state, idx):
        return self.read(gather(state.h, idx[:, None]).squeeze(1))

    def step(self, state, edges, event=None, forced=None):
        h = state.h
        if self.policy == "placebo":
            # Match repeated embedding magnitude without refreshing switch identity.
            h = h + self.init.weight.mean(0) * math.sqrt(2)
        if self.policy == "refresh":
            h = h + self.init(state.switches)
        if event is not None and self.policy in {"overwrite", "strong"}:
            report, start = event
            value = report.clamp_min(0)
            if self.policy == "overwrite":
                changed = self.init(value)
            else:
                scale = h.square().mean(-1, keepdim=True).sqrt().detach().clamp_min(1)
                changed = h + scale * self.write(value)
            h = torch.where(report.unsqueeze(-1) >= 0, changed, h)
            state = replace(state, start=start)
            event = None
        tmp, output, idx = super().step(replace(state, h=h), edges, event, forced)
        bound = getattr(self.cfg, "bound", 0)
        if self.policy in {"unit", "leak"} or bound:
            if self.policy == "unit" or bound:
                updated = F.normalize(tmp.h, dim=-1) * math.sqrt(tmp.h.shape[-1]) * (bound or 1)
            else:
                updated = tmp.h - 0.1 * h
            tmp = replace(tmp, h=updated)
            output = self.read_at(tmp, tmp.start)
        return tmp, output, idx

    def initial(self, ep):
        state = super().initial(ep)
        if self.policy == "refresh":
            state.switches = ep.initial
        return state


class Unwired(nn.Module):
    """No adjacency gather after encoding. Dense cells, flat fields or fixed memory."""

    def __init__(self, cfg, policy):
        super().__init__()
        self.cfg, self.policy = cfg, policy
        d = cfg.width
        self.identity = nn.Embedding(cfg.nodes + cfg.terminals, d)
        self.side = nn.Embedding(4, d)
        self.bit = nn.Embedding(2, d)
        self.position = nn.Embedding(4 * cfg.nodes, d)
        self.input_map = nn.Linear(4 * d, d)
        self.write = nn.Linear(2 * d, d)
        self.block = nn.TransformerEncoderLayer(
            d, cfg.heads, 2 * d, dropout=0, batch_first=True, norm_first=True, activation="gelu"
        )
        self.cross = nn.MultiheadAttention(d, cfg.heads, batch_first=True)
        self.readout = nn.MultiheadAttention(d, cfg.heads, batch_first=True)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, cfg.terminals)
        if policy.startswith("slots") or policy == "stream":
            count = 6 if policy == "stream" else int(policy[5:])
            self.bank = nn.Parameter(torch.randn(count, d))
        if policy == "stream":
            self.gru = nn.GRUCell(d, d)
        self.register_buffer("ids", torch.arange(cfg.nodes))

    def initial(self, ep):
        b, _n = ep.initial.shape
        ids = self.identity(self.ids).expand(b, -1, -1)
        legs = self.identity(ep.edges)
        fields = torch.stack((ids, legs[:, :, 0], legs[:, :, 1], self.bit(ep.initial)), 2)
        if self.policy == "tape":
            # One symbol per field, fixed record order and absolute positions.
            h = (fields + self.side.weight).flatten(1, 2) + self.position.weight
        else:
            rows = self.input_map(fields.flatten(2))
            if self.policy == "addresses":
                h = rows
            else:
                h = self.bank.expand(b, -1, -1)
                if self.policy == "stream":
                    for record in rows.unbind(1):
                        msg = record[:, None].expand_as(h)
                        h = self.gru(msg.flatten(0, 1), h.flatten(0, 1)).view_as(h)
                else:
                    h = h + self.cross(h, rows, rows, need_weights=False)[0]
        return rail.State(h, [], None, ep.start)

    def read_at(self, state, idx):
        if self.policy == "addresses":
            x = gather(state.h, idx[:, None])
        else:
            q = self.identity(idx[:, None])
            mem = self.norm(state.h)
            x = self.readout(q, mem, mem, need_weights=False)[0]
        return self.head(self.norm(x[:, 0]))

    def step(self, state, edges, event=None, forced=None):
        # Deliberately ignore edges here. Reports for latent memory carry an ID,
        # and the only access to an unreported row is through the existing state.
        h, start = state.h, state.start
        if event is not None:
            report, start = event
            bit = self.bit(report.clamp_min(0))
            if self.policy == "addresses":
                h = h + (report >= 0).unsqueeze(-1) * bit
            else:
                ids = self.identity(self.ids).expand_as(bit)
                msgs = self.write(torch.cat((ids, bit), -1))
                msgs = msgs * (report >= 0).unsqueeze(-1)
                # Mask absent records and include a null key for no-op rows.
                msgs = F.pad(msgs, (0, 0, 0, 1))
                mask = F.pad(report < 0, (0, 1), value=False)
                update = self.cross(self.norm(h), msgs, msgs, key_padding_mask=mask, need_weights=False)[0]
                h = h + update * (report >= 0).any(1)[:, None, None]
        h = self.block(h)
        if self.cfg.bound:
            h = F.normalize(h, dim=-1) * math.sqrt(h.shape[-1]) * self.cfg.bound
        state = rail.State(h, [], None, start)
        return state, self.read_at(state, start), None


def build(cfg, policy):
    models = {}
    for name in ("learned", policy) if policy in DONOR else (policy,):
        torch.manual_seed(cfg.seed)
        cls = Late if cfg.task == "late" else Unwired if name in DENSE else Wired
        models[name] = cls(cfg, name).to(cfg.device)
    return models


def rail_forward(model, ep, forced=None, *, cut=-1, op=None, seed=0, probe=None):
    """No partial reset at observation boundaries. op acts just before tick cut."""
    state = model.initial(ep)
    outputs, choices, local = [], [], None
    for t in range(len(ep.targets)):
        if t == cut:
            if op == "erase":
                state.queue = []
            elif op == "noise":
                x = state.h
                scale = x.square().mean((1, 2), keepdim=True).sqrt()
                state.h = x + 0.5 * scale * torch.randn(
                    x.shape, generator=gen(seed, x.device), device=x.device
                )
            elif op == "rescale":
                state.h = F.normalize(state.h, dim=-1) * math.sqrt(state.h.shape[-1])
            elif op == "pulse":
                # Re-apply only the diversion report, not the old dormant switch.
                report, _ = ep.events[t]
                state.h = state.h + 3 * (report >= 0).unsqueeze(-1) * model.write(report.clamp_min(0))
            else:
                raise ValueError(op)
        if probe is not None and t == probe[0]:
            local = model.read_at(state, probe[1]).argmax(1)
        state, out, idx = model.step(
            state, ep.edges, ep.events.get(t), None if forced is None else forced[t]
        )
        outputs.append(out)
        if idx is not None:
            choices.append(idx)
    return torch.stack(outputs), torch.stack(choices) if choices else None, local


def learning_step(cfg, models, optimizers, step):
    # Stateless data streams make resumed jobs independent of execution order.
    root = cfg.seed * 10000000 + step
    rng = np.random.default_rng(root)
    span = cfg.loops
    if cfg.task == "rail":
        sizes = rng.integers(1, cfg.train_hops + 1, cfg.batch)
        cases = rng.choice(rail.CASES, cfg.batch)
        edits = (span,) if rng.random() < 0.35 else (span, 2 * span)
        times = [int(rng.integers((i + 1) * span - span // 2, (i + 1) * span)) for i in range(3)]
        if cfg.loss == "final":
            times = [3 * span - 1]
        if cfg.loss == "variable":
            a, b, c = rng.integers(span - 1, span + 2, size=3).tolist()
            edits = (a,) if len(edits) == 1 else (a, a + b)
            times = [a - 1, a + b - 1, a + b + c - 1]
        ep = rail.generate(
            cfg, rng, sizes, cases, times[-1] + 1 if cfg.loss == "variable" else 3 * span, edits
        )
        target = ep.targets[times].flatten()
        shape = (*ep.targets.shape, cfg.nodes, cfg.heads)
    else:
        batch = ls.sample("late", cfg.batch, cfg.symbols, 1, gen(root, cfg.device), cfg.device)
        depth = span if cfg.loss == "final" else int(rng.integers(span // 2 + 2, span * 2 + 1))
        shape = (depth, cfg.batch, cfg.symbols + 1, cfg.heads)
        target = batch.target
    donor = None
    stats = []
    for name, model in models.items():
        forced = schedule(name, shape, cfg, gen(root + 1000000000, cfg.device), donor, cfg.task == "late")
        opt = optimizers[name]
        opt.zero_grad(set_to_none=True)
        if cfg.task == "rail":
            output, idx, _ = rail_forward(model, ep, forced)
            logits = output[times].flatten(0, 1)
        else:
            result = model(batch, depth, forced=forced)
            logits, idx = result.logits, result.routes
        if name == "learned":
            donor = idx.detach()
        loss = F.cross_entropy(logits, target)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        stats.append(
            torch.stack((loss.detach(), (logits.detach().argmax(-1) == target).float().mean(), norm))
        )
    return torch.stack(stats)


def accuracy(logits, y):
    return (logits.argmax(-1) == y).float().mean().item()


def hold_metrics(rows, curves, logits, y, start, label):
    x = logits.float().cpu()
    if not torch.isfinite(x).all():
        raise FloatingPointError(f"nonfinite {label} logits")
    y = y.cpu()
    correct = (x.argmax(-1) == y).numpy()
    acc = correct.mean(1)
    passed = correct[start - 1]
    nll = F.cross_entropy(x.flatten(0, 1), y.flatten(), reduction="none").view_as(y).mean(1)
    for i in range(len(x)):
        curves.append({"test": label, "loop": i + 1, "accuracy": float(acc[i]), "nll": float(nll[i])})
    # Fixed confidence policy. Decisions see only current logits, never labels.
    # Late task must wait for the cue. All cases fall back to the last step.
    confidence = x.softmax(-1).amax(-1)
    for pct in (80, 95, 99):
        accept = confidence >= pct / 100
        if label == "late":
            accept[: start // 2] = False
        accept[-1] = True
        halt = accept.long().argmax(0).numpy()
        rows[f"{label}_halt{pct}_acc"] = float(correct[halt, np.arange(len(halt))].mean())
        rows[f"{label}_halt{pct}_loops"] = float(halt.mean() + 1)
    rows.update(
        {
            label + "_train": float(acc[start - 1]),
            label + "_end": float(acc[-1]),
            label + "_tail": float(acc[-8:].mean()),
            label + "_survival": rail.mean(correct[start:].all(0)[passed]),
            label + "_nll": float(nll[-1]),
        }
    )


@torch.no_grad()
def assess_late(cfg, models):
    n = cfg.eval_batch
    seed = cfg.seed + 3000000000
    batch = ls.sample("late", n, cfg.symbols, 1, gen(seed, cfg.device), cfg.device)
    m = models[cfg.policy]
    span = cfg.loops
    shape = (cfg.depth, n, cfg.symbols + 1, cfg.heads)
    donor = None
    if cfg.policy in DONOR:
        donor = models["learned"](batch, cfg.depth).routes
    forced = schedule(cfg.policy, shape, cfg, gen(seed + 1, cfg.device), donor, True)
    if cfg.policy == "matched_drop":
        # Repeat the known training-window boundary during extrapolation.
        deadline = span - torch.arange(cfg.depth, device=cfg.device) % span
        delayed = schedule("shuffle", shape, cfg, gen(seed + 1, cfg.device), donor, True)
        forced = torch.where(delayed < deadline[:, None, None, None], 0, -1)
    run = m(batch, cfg.depth, forced=forced, observe=True)
    y = batch.target
    scores, curves = {}, []
    hold_metrics(
        scores, curves, torch.stack(run.trace["predictions"]), y.expand(cfg.depth, -1), span, "late"
    )
    idx = run.routes.clone()
    cut = span // 2
    original = run.trace["predictions"][span - 1]
    scores["late_rank"] = ls.rank(run.trace["states"][-1][:, -1].cpu())
    scores["late_train_rank"] = ls.rank(run.trace["states"][span][:, -1].cpu())
    scores["opposite_rate"] = accuracy(original, ls.exchange(y))
    scores["suppressed"] = (
        (
            (idx[:span] < 0)
            | (idx[:span] + torch.arange(span, device=cfg.device)[:, None, None, None] >= span)
        )
        .float()
        .mean()
        .item()
    )
    for op in ("erase", "swap"):
        out = m(batch, span, forced=forced, cut=cut, intervention=op)
        scores[op] = accuracy(out.logits, y)
        scores[op + "_donor"] = accuracy(out.logits, ls.exchange(y))
    for label, sch in (("freeze", idx[span - 1 : span]), ("sync", torch.zeros_like(idx[:1]))):
        edited = idx.clone()
        edited[span:] = sch
        val = m(batch, cfg.depth, forced=edited)
        scores[label + "_end"] = accuracy(val.logits, y)
    if cfg.policy in RANDOM | DONOR:
        scores["clean_end"] = accuracy(m(batch, cfg.depth, forced=torch.zeros_like(idx)).logits, y)
    if cfg.policy == "learned":
        first = idx[:span]
        order = ls.shuffled_indices(n, gen(seed + 3, cfg.device), cfg.device)
        opposite = m(replace(batch, cue=1 - batch.cue), span)
        for label, sch in (
            ("donor", first[:, order]),
            ("timing", ls.timing_replay(first, order)),
            ("gate", ls.gate_replay(first, order)),
            ("opposite", opposite.routes),
        ):
            val = m(batch, span, forced=sch)
            scores[label + "_cost"] = scores["late_train"] - accuracy(val.logits, y)
            scores[label + "_changed"] = (first != sch).float().mean().item()
            if label == "opposite":
                scores["cue_follow"] = accuracy(val.logits, ls.exchange(y))
    return scores, curves


def unplanted(cfg, seed):
    """Sample distinct successors, then make two ID permutations of the same DAG."""
    b, n, c = cfg.eval_batch, cfg.nodes, cfg.terminals
    rng = np.random.default_rng(seed)
    row = np.arange(b)
    size = n + c - 1 - np.arange(n)
    left = rng.integers(0, size, (b, n))
    right = rng.integers(0, size - 1, (b, n))
    right += right >= left
    edge = np.stack((left, right), 2) + 1 + np.arange(n)[None, :, None]
    sw = rng.integers(2, size=(b, n))
    start = rng.integers(n, size=b)
    y, hops = rail.oracle(edge, sw, start)

    def episode():
        old_to_new = rng.random((b, n)).argsort(1)
        ids = np.concatenate((old_to_new, np.broadcast_to(n + np.arange(c), (b, c))), 1)
        a = np.empty_like(edge)
        s = np.empty_like(sw)
        a[row[:, None], old_to_new] = ids[row[:, None, None], edge]
        s[row[:, None], old_to_new] = sw

        def tensor(x):
            return torch.as_tensor(x, device=cfg.device)

        ep = rail.Episode(
            tensor(a),
            tensor(s),
            tensor(ids[row, start]),
            {},
            tensor(y).expand(3 * cfg.loops, -1),
            tensor(hops).expand(3 * cfg.loops, -1),
        )

        return ep, tensor(old_to_new)

    first, x = episode()
    second, y = episode()
    return first, second, x.gather(1, y.argsort(1))


@torch.no_grad()
def assess_rail(cfg, models):
    seed = cfg.seed + 4000000000
    span, depth, b = cfg.loops, cfg.depth, cfg.eval_batch
    model = models[cfg.policy]
    scores, curves = {}, []
    lengths = np.random.default_rng(seed).integers(1, cfg.train_hops + 1, b)

    def make(case, ticks, edits=(), length=lengths, key=0):
        return rail.generate(cfg, np.random.default_rng(seed + key), length, case, ticks, edits, b)

    def routes(ep):
        donor = None
        if cfg.policy in DONOR:
            donor = rail_forward(models["learned"], ep)[1]
        return schedule(
            cfg.policy, (*ep.targets.shape, cfg.nodes, cfg.heads), cfg, gen(seed + 5, cfg.device), donor
        )

    for label, size in (("hold", lengths), ("long", cfg.nodes - 3)):
        ep = make("hold", depth, length=size, key=1)
        forced = routes(ep)
        logits, idx, _ = rail_forward(model, ep, forced)
        hold_metrics(scores, curves, logits, ep.targets, 3 * span, label)
        if label == "hold":
            if idx is not None:
                scores["immediate"] = float((idx == 0).float().mean())
                scores["mean_delay"] = float(idx.float().mean())
                if cfg.policy in DONOR | RANDOM | {"learned"}:
                    clean = rail_forward(model, ep, torch.zeros_like(idx))[0]
                    scores["clean_end"] = accuracy(clean[-1], ep.targets[-1])
                    fixed = idx.clone()
                    fixed[3 * span :] = idx[3 * span - 1 : 3 * span]
                    scores["freeze_end"] = accuracy(rail_forward(model, ep, fixed)[0][-1], ep.targets[-1])
            for op in ("noise", "erase", "rescale"):
                pert = rail_forward(model, ep, forced, cut=3 * span, op=op, seed=seed + 4)[0]
                ok = (logits.argmax(-1) == ep.targets).cpu().numpy()
                changed = (pert.argmax(-1) == ep.targets).cpu().numpy()
                scores[op + "_end"] = float(changed[-1].mean())
                scores.update({op + "_" + k: v for k, v in rail.recovery(ok, changed, 3 * span).items()})
    # OOD: independently sampled DAG without the planted alternate branch.
    # Renumber it without changing any edge, switch setting or terminal identity.
    wild, renamed, permutation = unplanted(cfg, seed + 17)
    forced = routes(wild)
    test = rail_forward(model, wild, forced)[0]
    if forced is not None:
        # Retain the delivery pattern of physical junctions, not their row numbers.
        forced = forced.gather(2, permutation[None, :, :, None].expand_as(forced))
    other = rail_forward(model, renamed, forced)[0]
    scores["wild"] = accuracy(test[-1], wild.targets[-1])
    scores["renamed"] = accuracy(other[-1], renamed.targets[-1])
    scores["id_agreement"] = accuracy(other[-1], test[-1].argmax(-1))
    for case in ("active", "inactive", "multi", "rejoin", "depart", "redundant"):
        ep = make(case, 3 * span, (span, 2 * span))
        pred = rail_forward(model, ep, routes(ep))[0].argmax(-1)
        check = (pred == ep.targets).cpu().numpy()
        stats = rail.segment(check, span, 2 * span)
        scores[case] = stats["end_acc"]
        scores[case + "_latency"] = stats["censored_latency"]
        scores[case + "_kept"] = stats["unbroken_if_correct"]
        scores[case + "_restored"] = float(check[-1].mean())

    # Same graphs, events, distractor and external schedules within each pair.
    # Intervention variants hold the waiting time fixed.
    end_gap = depth - 3 * span
    for gap in sorted({span, min(4 * span, end_gap), end_gap}):
        reveal = span + gap
        edits = (span, reveal, reveal + 4 * span)
        primary, control = [make(case, reveal + 5 * span, edits, key=7) for case in ("latent", "control")]
        branch = primary.events[span][0].argmax(1)
        forced = routes(primary)
        label = "short" if gap == span else "wait" if gap == end_gap else "mid"
        ops = ["baseline"]
        if gap == end_gap:
            ops += ["rescale", "erase", "fresh", "repeat"]
            if (
                isinstance(model, Wired)
                and model.view == "sealed"
                and model.policy not in {"overwrite", "strong"}
            ):
                ops.append("pulse")
        for op in ops:
            correct, local = [], []
            for ep in (primary, control):
                if op in {"fresh", "repeat"}:
                    # No change to departure targets: B is unused until reveal.
                    events = ep.events.copy()
                    events[reveal - 1] = events[span]
                    if op == "fresh":
                        del events[span]
                    ep = replace(ep, events=events)
                pred, _, at_b = rail_forward(
                    model,
                    ep,
                    forced,
                    probe=(reveal, branch),
                    cut=reveal if op in {"erase", "rescale", "pulse"} else -1,
                    op=op,
                )
                if not torch.isfinite(pred).all():
                    raise FloatingPointError("nonfinite paired predictions")
                correct.append((pred.argmax(-1) == ep.targets).cpu().numpy())
                local.append((at_b == ep.targets[reveal]).cpu().numpy())
            paired = correct[0] & correct[1]
            here = local[0] & local[1]
            prefix = label if op == "baseline" else op
            scores[prefix + "_pair"] = float(paired[reveal + span - 1].mean())
            scores[prefix + "_local"] = float(here.mean())
            scores[prefix + "_given_local"] = rail.mean(paired[reveal + span - 1, here])
            scores[prefix + "_4x"] = float(paired[reveal + 4 * span - 1].mean())
            if op == "baseline":
                scores[prefix + "_before"] = float(paired[reveal - 1].mean())
                scores[prefix + "_restored"] = float(paired[-1].mean())
                for t, a in enumerate(paired.mean(1)):
                    curves.append({"test": label, "loop": t + 1, "accuracy": float(a), "nll": None})
    return scores, curves


def evaluate(cfg, models):
    for model in models.values():
        model.eval()
    if cfg.task == "rail":
        return assess_rail(cfg, models)
    return assess_late(cfg, models)
