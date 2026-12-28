"""Teach waiting gradually with random cue times, then test much longer waits. See PATIENCE.md."""

from __future__ import annotations

import argparse
import statistics
import time
import zipfile
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from . import collapse as c
from . import loop_shift as ls
from . import overnight as night
from . import switchboard as sw
from .reuse import mean_rms, quartets

POLICIES = ("learned", "shuffle", "sync")
EDITS = ("plain", "rescale")
WAITS = (0, 4, 12, 28, 60, 124, 252)
MARKS = (1, 2, 4, 8, 16)


def advance(model, block, h, queue, external=None):
    """One sealed update of the query. It can only attend to itself, so attention is V."""
    x = block.ln1(h)
    v = block.attn.qkv(x).chunk(3, dim=-1)[2].unflatten(-1, (model.cfg.heads, -1))
    idx, weights = model.route(x, external)
    due, queue = ls.deliver(queue, v, weights.to(v.dtype))
    h = h + block.attn.proj(due.flatten(2))
    return h + block.mlp(block.ln2(h)), queue, idx


def read_table(model, batch, forced=None):
    """Ordinary full-sequence loops up to the seal. Return the query just before any cue.

    The forward pass computes one loop past the capture, which we discard.
    """
    seal = model.cfg.loops // 2
    run = model(batch, seal + 1, forced=forced, cut=seal, intervention="capture")
    queue = [q[:, -1:] for q in run.record["queue"]]
    return run.record["h"][:, -1:], queue, run.routes


def answer(model, batch, wait, forced=None):
    """Seal the table, wait, hear the cue, take the usual number of updates, read out."""
    first, later = (None, None) if forced is None else forced
    h, queue, first = read_table(model, batch, first)
    routes = []
    for i in range(wait + model.cfg.loops - model.cfg.loops // 2):
        if i == wait:
            h = h + model.cue(batch.cue)[:, None]
        external = None if later is None else later[i]
        h, queue, idx = advance(model, model.block, h, queue, external)
        routes.append(idx)
    logits = model.read(model.norm(h[:, 0])).float()
    return logits, (first.detach(), torch.stack(routes).detach())


def longest(step, max_wait, warmup, ramp):
    """Longest wait allowed at this step. Zero through warmup, then a linear climb."""
    done = min(max(step - warmup, 0), ramp)
    return -(-max_wait * done // ramp)


def train(cfg, max_wait, warmup, ramp, log):
    """Shuffle trains beside a learned donor that waits equally long on every batch."""
    models = sw.build(cfg, cfg.policy)
    optimizers = {
        k: torch.optim.AdamW(m.parameters(), lr=cfg.lr) for k, m in models.items()
    }
    began = time.monotonic()
    for step in range(1, cfg.steps + 1):
        # Data and waits depend only on seed and step, so every policy gets the same ones.
        root = cfg.seed * 10_000_000 + step
        batch = ls.sample(
            "late", cfg.batch, cfg.symbols, 1, sw.gen(root, cfg.device), cfg.device
        )
        draw = sw.gen(root + 1_000_000_000, "cpu")
        limit = longest(step, max_wait, warmup, ramp)
        wait = int(torch.randint(limit + 1, (), generator=draw))
        forced, line = None, []
        for name, model in models.items():
            optimizers[name].zero_grad(set_to_none=True)
            logits, routes = answer(
                model, batch, wait, forced if name == "shuffle" else None
            )
            loss = F.cross_entropy(logits, batch.target)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizers[name].step()
            if name == "learned":
                rng = sw.gen(root + 2_000_000_000, cfg.device)
                order = ls.shuffled_indices(cfg.batch, rng, cfg.device)
                forced = tuple(r[:, order] for r in routes)
            if step == 1 or step % 250 == 0 or step == cfg.steps:
                value = loss.item()
                if value != value:
                    raise FloatingPointError(f"nonfinite loss in {name}")
                acc = sw.accuracy(logits, batch.target)
                line.append(f"{name} CE {value:.3f} acc {100 * acc:5.1f}")
        if line:
            text = f"s{cfg.seed} step {step:5d} wait {wait:2d}/{limit:<2d}  " + "  ".join(line)
            text += f"  {time.monotonic() - began:.0f}s"
            print(text, flush=True)
            print(text, file=log, flush=True)
    return models


class Bank:
    """Shared examples and one fixed reassignment of learned delay histories."""

    def __init__(self, cfg, count, seed):
        d = cfg.device
        self.batch = ls.sample("late", count, cfg.symbols, 1, sw.gen(seed, d), d)
        self.candidates = self.batch.table[:, 0].gather(1, self.batch.starts)
        rng = sw.gen(seed + 1, d)
        # Always a different context, so a borrowed schedule cannot carry the answer.
        self.order = ls.shuffled_indices(count, rng, d)
        # As in training, the donor's cue is independent of the recipient's.
        other = torch.randint(2, (count // 2,), generator=rng, device=d)
        other = other.repeat_interleave(2)
        self.donors = torch.cat([self.order + count * (other ^ f) for f in (0, 1)])

    @property
    def target(self):
        """Rows are [cue, context, twin], flattened."""
        return self.candidates.T.flatten()


class Track:
    """One frozen network on one bank, saved after each wait with no cue yet."""

    def __init__(self, model, bank, waits, donor=None):
        self.model, self.bank, self.donor = model, bank, donor
        self.replies = {}
        first = later = None
        if donor is not None:
            first = donor.first[:, bank.order]
            later = donor.held[:, bank.order]
        h, queue, self.first = read_table(model, bank.batch, first)
        self.states, routes = {}, []
        for i in range(max(waits) + 1):
            if i in waits:
                self.states[i] = (h, queue)
            if i < max(waits):
                external = None if later is None else later[i]
                h, queue, idx = advance(model, model.block, h, queue, external)
                routes.append(idx)
        self.held = torch.stack(routes)

    def reply(self, wait, edit, ref, block=None):
        """Fork every state across both cues. Return state before, states after, routes."""
        h, queue = self.states[wait]
        if edit == "rescale":
            h = h * ref / h.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-10)
        before = h.repeat(2, 1, 1)
        h = torch.cat([h + w for w in self.model.cue.weight])
        queue = [q.repeat(2, 1, 1, 1) for q in queue]
        external = None
        if self.donor is not None:
            # The donor waited equally long and had the same kind of edit.
            external = self.donor.replies[wait, edit][:, self.bank.donors]
        after, routes = {}, []
        for i in range(max(MARKS)):
            h, queue, idx = advance(
                self.model,
                self.model.block if block is None else block,
                h,
                queue,
                None if external is None else external[i],
            )
            routes.append(idx)
            if i + 1 in MARKS:
                after[i + 1] = h[:, 0]
        if block is None:
            self.replies[wait, edit] = torch.stack(routes)
        return before[:, 0], after

    def moved(self, wait, edit, updates):
        """Fraction of the query's delays that borrowing actually changed."""
        d, seal = self.donor, self.model.cfg.loops // 2
        parts = [
            (d.first[:seal, :, -1:], self.bank.order),
            (d.held[:wait], self.bank.order),
            (d.replies[wait, edit][:updates], self.bank.donors),
        ]
        return torch.cat([(r != r[:, k]).float().flatten() for r, k in parts]).mean().item()


def holding(model, fit, test, wait):
    """Fraction of contexts where a fresh probe recovers both candidates before the cue."""
    a, b = (model.norm(t.states[wait][0][:, 0]).double() for t in (fit, test))
    ok = torch.ones(len(b), dtype=torch.bool, device=b.device)
    for i in (0, 1):
        read = c.ridge([a], fit.bank.candidates[:, i], model.cfg.symbols)
        ok &= read([b]).argmax(1) == test.bank.candidates[:, i]
    return ok.float().mean().item()


@torch.inference_mode()
def evaluate(cfg, models, waits, fit_count, test_count, seed):
    updates = cfg.loops - cfg.loops // 2
    banks = Bank(cfg, fit_count, seed), Bank(cfg, test_count, seed + 10)
    y, z = (b.target for b in banks)
    rows, tracks = [], {}
    # Learned comes first because shuffle borrows from it.
    for name, model in models.items():
        model.eval()
        donors = tracks["learned"] if name == "shuffle" else (None, None)
        fit, test = tracks[name] = tuple(
            Track(model, b, waits, d) for b, d in zip(banks, donors, strict=True)
        )
        torch.manual_seed(cfg.seed + 7000)
        fresh = type(model.block)(cfg.width, cfg.heads, None).to(cfg.device).eval()
        fresh.attn.proj.register_parameter("bias", None)
        ref = mean_rms(fit.states[0][0])
        for wait in waits:
            held = holding(model, fit, test, wait)
            growth = mean_rms(test.states[wait][0]) / ref
            for edit in EDITS:
                row = {
                    "policy": name,
                    "seed": cfg.seed,
                    "wait": wait,
                    "edit": edit,
                    "held": held,
                    "rms_ratio": growth,
                }
                # Trained first. It records the routes that shuffle borrows.
                for source, block in (("trained", None), ("random", fresh)):
                    a, after = fit.reply(wait, edit, ref, block)
                    b, result = test.reply(wait, edit, ref, block)
                    read = c.ridge(
                        [a.double(), (after[updates] - a).double()], y, cfg.symbols
                    )
                    guess = read([b.double(), (result[updates] - b).double()]).argmax(1)
                    row[f"probe_{source}"] = quartets(guess == z)
                    if block is None:
                        for k, h in result.items():
                            pred = model.read(model.norm(h)).argmax(1)
                            row[f"head_{k}"] = quartets(pred == z)
                            if k == updates:
                                row["accuracy"] = (pred == z).float().mean().item()
                                # Either candidate counts, whatever the cue said.
                                pair = test.bank.candidates.repeat(2, 1)
                                near = (pred[:, None] == pair).any(1)
                                row["picked"] = near.float().mean().item()
                row["moved"] = (
                    test.moved(wait, edit, updates) if name == "shuffle" else None
                )
                rows.append(row)
    return rows


def solved(rows, max_wait):
    """Policy and seed pairs with >=90% accuracy at every tested wait seen in training."""
    good = {}
    for r in rows:
        if r["edit"] == "plain" and r["wait"] <= max_wait:
            key = r["policy"], r["seed"]
            good[key] = good.get(key, True) and r["accuracy"] >= 0.9
    return {k for k, v in good.items() if v}


def show(rows, max_wait, updates):
    good = solved(rows, max_wait)
    waits = sorted({r["wait"] for r in rows})
    seeds = {p: {r["seed"] for r in rows if r["policy"] == p} for p in POLICIES}
    print(f"\nTrained on waits 0-{max_wait}. Solved those waits (accuracy >= 90%):")
    for p in POLICIES:
        print(f"  {p:<8} {sum((p, s) in good for s in seeds[p])}/{len(seeds[p])} seeds")

    def table(title, metric, edits=EDITS, everyone=False):
        print(f"\n{title}")
        print(f"{'wait':<18}" + "".join(f"{w:>7}" for w in waits))
        for p in POLICIES:
            for e in edits:
                cells = []
                for w in waits:
                    values = [
                        r[metric]
                        for r in rows
                        if (everyone or (r["policy"], r["seed"]) in good)
                        and (r["policy"], r["wait"], r["edit"]) == (p, w, e)
                        and r[metric] is not None
                    ]
                    cells.append(f"{100 * statistics.median(values):7.1f}" if values else "      -")
                if any(x.strip() != "-" for x in cells):
                    label = p if len(edits) == 1 else f"{p} {e}"
                    print(f"{label:<18}" + "".join(cells))

    print("\nMedians over every seed, solved or not, in percent.")
    table("Accuracy, own head", "accuracy", ("plain",), True)
    table("Own head names either candidate, cue ignored or not", "picked", ("plain",), True)
    table("Both candidates still decodable before the cue", "held", ("plain",), True)
    table("Delays that borrowing changed", "moved", ("plain",), True)
    if not good:
        print("\nNo seed solved the training waits, so there is nothing to compare.")
        return

    print("\nEverything below is a median over solved seeds only.")
    table(f"OWN HEAD: all four cases right, {updates} updates after the cue", f"head_{updates}")
    table("Probe on the trained block: all four right", "probe_trained")
    table("Probe on a random block: all four right", "probe_random")

    score = {(r["policy"], r["seed"], r["wait"]): r for r in rows if r["edit"] == "plain"}
    both = sorted(s for s in seeds["learned"] if {("learned", s), ("shuffle", s)} <= good)
    print("\nLearned minus shuffle, own head, plain, seeds where both solved the task")
    if not both:
        print("none yet")
        return
    print(f"{'wait':<18}" + "".join(f"{w:>7}" for w in waits))
    for s in both:
        gaps = [
            100
            * (
                score["learned", s, w][f"head_{updates}"]
                - score["shuffle", s, w][f"head_{updates}"]
            )
            for w in waits
        ]
        print(f"{'seed ' + str(s):<18}" + "".join(f"{g:+7.1f}" for g in gaps))


def write_report(out, manifest, rows):
    text = night.encode_table(rows)
    night.atomic(
        out / "scores.csv", lambda p: p.write_text(text, encoding="utf-8", newline="")
    )
    night.save_json(out / "manifest.json", manifest)

    def pack(path):
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            for name in ("scores.csv", "manifest.json"):
                z.write(out / name, name)

    night.atomic(out / "patience.zip", pack)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/patience_ramp"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--steps", type=int, default=8000)
    p.add_argument("--warmup", type=int, default=2000, help="steps with no wait")
    p.add_argument("--ramp", type=int, default=3000, help="steps to reach the longest wait")
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--train-wait", type=int, default=12, help="longest wait in training")
    p.add_argument("--waits", type=int, nargs="+", default=list(WAITS))
    p.add_argument("--fit", type=int, default=2048)
    p.add_argument("--test", type=int, default=1024)
    p.add_argument("--bank", type=int, default=8_800_000_000)
    args = p.parse_args(argv)
    waits = sorted(set(args.waits))
    if waits[0] != 0 or waits[-1] < 1:
        p.error("waits must include 0 and something longer, none negative")
    if any(n < 4 or n % 2 for n in (args.fit, args.test)):
        p.error("fit and test counts must be even and >=4")
    if args.train_wait < 0 or args.steps < 1 or min(args.seeds) < 0:
        p.error("train-wait and seeds must be nonnegative, steps positive")
    if args.warmup < 0 or args.ramp < 1 or args.warmup + args.ramp > args.steps:
        p.error("need warmup >=0, ramp >=1, and warmup + ramp no longer than steps")
    if torch.device(args.device).type == "cpu":
        torch.set_num_threads(1)
    recipe = {
        "steps": args.steps,
        "width": args.width,
        "train_wait": args.train_wait,
        "warmup": args.warmup,
        "ramp": args.ramp,
        "device": args.device,
        "code": night.fingerprint(),
    }
    manifest = {
        **recipe,
        "torch": str(torch.__version__),
        "waits": waits,
        "fit": args.fit,
        "test": args.test,
        "bank": args.bank,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / ".gitignore").write_text("*.pt\n.lock\n", encoding="utf-8")
    rows = []
    with night.lock(args.out):
        for seed in dict.fromkeys(args.seeds):
            # The shuffle job contains the learned network too.
            for policy in ("shuffle", "sync"):
                cfg = night.Job(
                    "patience",
                    seed,
                    policy,
                    args.device,
                    task="late",
                    loss="variable",
                    width=args.width,
                    batch=64,
                    loops=8,
                    steps=args.steps,
                    lr=0.0005,
                )
                folder = args.out / f"{policy}-s{seed}"
                folder.mkdir(exist_ok=True)
                done, weights = folder / "done.json", folder / "weights.pt"
                if done.is_file():
                    if night.read(done) != recipe:
                        p.error(f"{folder} was trained differently, use a fresh --out")
                    models = sw.build(cfg, policy)
                    saved = torch.load(weights, map_location="cpu", weights_only=True)
                    for k, m in models.items():
                        m.load_state_dict(saved[k])
                else:
                    with (folder / "train.txt").open("w", encoding="utf-8") as log:
                        models = train(cfg, args.train_wait, args.warmup, args.ramp, log)
                    night.atomic(
                        weights,
                        lambda path, models=models: torch.save(
                            {k: m.state_dict() for k, m in models.items()}, path
                        ),
                    )
                    night.save_json(done, recipe)
                rows += evaluate(cfg, models, waits, args.fit, args.test, args.bank)
                write_report(args.out, {**manifest, "finished": folder.name}, rows)
    show(rows, args.train_wait, 4)
    print(f"\n{args.out / 'patience.zip'}")


if __name__ == "__main__":
    main()
