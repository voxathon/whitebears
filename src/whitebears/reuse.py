"""Can the frozen block still use what it is holding? See REUSE.md."""

from __future__ import annotations

import argparse
import hashlib
import statistics
import zipfile
from dataclasses import asdict, replace
from pathlib import Path

import torch

from . import collapse as c
from . import loop_shift as ls
from . import overnight as night
from . import switchboard as sw

EDITS = ("plain", "rescale", "loud")
BLOCKS = ("trained", "random")
WAITS = (0, 4, 12, 28, 60, 124, 252)
MARKS = (0, 1, 2, 4, 8, 16)
GROUP = ["key", "test", "wait", "block", "edit", "updates"]


def siblings(cfg, count, seed):
    """Late-cue batch whose two candidate values differ only in their lowest bit.

    Adjacent rows are twins with the candidates exchanged, as in loop_shift.
    """
    if cfg.symbols % 2:
        raise ValueError("flipping the lowest bit needs an even symbol count")
    batch = ls.sample("late", count, cfg.symbols, 1, sw.gen(seed, cfg.device), cfg.device)
    table, starts = batch.table[::2, 0].clone(), batch.starts[::2]
    first, second = starts[:, :1], starts[:, 1:]
    partner = table.gather(1, first) ^ 1
    # Swap the partner symbol into the second candidate's cell. Still a bijection.
    where = (table == partner).long().argmax(1, keepdim=True)
    moved = table.gather(1, second)
    table = table.scatter(1, where, moved).scatter(1, second, partner)
    other = table.scatter(1, starts, table.gather(1, starts.flip(1)))
    table = torch.stack((table, other), 1).flatten(0, 1)[:, None]
    key = batch.starts.gather(1, batch.cue[:, None])
    return ls.Batch(table, batch.starts, batch.cue, table[:, 0].gather(1, key).squeeze(1))


def advance(model, block, h, queue, external):
    """One sealed update of the query. It can only attend to itself, so attention is V."""
    x = block.ln1(h)
    v = block.attn.qkv(x).chunk(3, dim=-1)[2].unflatten(-1, (model.cfg.heads, -1))
    _, weights = model.route(x, external)
    due, queue = ls.deliver(queue, v, weights.to(v.dtype))
    h = h + block.attn.proj(due.flatten(2))
    return h + block.mlp(block.ln2(h)), queue


class Bank:
    """Examples, their delivery schedule, and frozen states saved after each wait."""

    def __init__(self, cfg, model, count, waits, seed):
        self.model, seal = model, cfg.loops // 2
        self.batch = batch = siblings(cfg, count, seed)
        depth = cfg.loops + max(waits) + max(MARKS) + 1
        self.forced = c.schedule(cfg, {cfg.policy: model}, batch, depth, seed + 1)
        run = model(batch, seal + 1, forced=self.forced, cut=seal, intervention="capture")
        # Captured before the cue is added, with the table already sealed off.
        h = run.record["h"][:, -1:]
        queue = [q[:, -1:] for q in run.record["queue"]]
        self.static = run.routes[0, :, -1:] if cfg.policy == "static" else None
        self.candidates = batch.table[:, 0].gather(1, batch.starts)
        # late: still waiting for its first cue. flip: cued on time, already answered.
        self.start = {"late": seal, "flip": cfg.loops}
        self.states = {
            "late": self.wait(h, queue, seal, seal, waits),
            "flip": self.wait(h + model.cue(batch.cue)[:, None], queue, seal, cfg.loops, waits),
        }

    def route(self, r, copies=1):
        idx = self.static if self.forced is None else self.forced[r, :, -1:]
        return None if idx is None else idx.repeat(copies, 1, 1)

    def wait(self, h, queue, now, start, waits):
        saved = {}
        for r in range(now, start + max(waits) + 1):
            if r - start in waits:
                saved[r - start] = (h, queue)
            h, queue = advance(self.model, self.model.block, h, queue, self.route(r))
        return saved

    def targets(self, test):
        if test == "late":
            return self.candidates.T.flatten().cpu()
        y = self.batch.target
        return torch.cat((y, y ^ 1)).cpu()

    def respond(self, test, wait, block, words, edit, ref, gain):
        """Fork each state across both instructions. Yield (updates, before, after)."""
        h, queue = self.states[test][wait]
        if edit == "rescale":
            h = h * ref / h.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-10)
        words = words * gain if edit == "loud" else words
        before = h.repeat(2, 1, 1)
        h = torch.cat([h + w for w in words])
        queue = [q.repeat(2, 1, 1, 1) for q in queue]
        r = self.start[test] + wait
        for k in range(max(MARKS) + 1):
            if k in MARKS:
                yield k, before[:, 0], h[:, 0]
            h, queue = advance(self.model, block, h, queue, self.route(r + k, 2))


def mean_rms(h):
    return h.square().mean(-1).sqrt().mean().item()


def wide(x):
    return x.double().cpu()


def quartets(ok):
    """Rows are [instruction, context, twin]. All four must be right."""
    return ok.view(2, -1, 2).all(0).all(-1).float().mean().item()


def new_words(model, count, seed):
    """Two opposite unfamiliar vectors per pair, as far apart as the trained cues."""
    cue = model.cue.weight
    apart = cue[1] - cue[0]
    axis = apart / apart.norm()
    for i in range(count):
        # Drawn on CPU so that a seed means the same words on every device.
        u = torch.randn(len(axis), generator=sw.gen(seed + i, "cpu")).to(axis)
        u = u - (u @ axis) * axis
        u = u / u.norm() * apart.norm() / 2
        yield torch.stack((-u, u))


def holding(model, fit, test, name, wait):
    """Fraction decodable just before the instruction. Late needs both candidates."""
    a = wide(model.norm(fit.states[name][wait][0][:, 0]))
    b = wide(model.norm(test.states[name][wait][0][:, 0]))
    ok = torch.ones(len(b), dtype=torch.bool)
    for i in range(2 if name == "late" else 1):
        y, z = (
            (s.candidates[:, i] if name == "late" else s.batch.target).cpu()
            for s in (fit, test)
        )
        ok &= c.ridge([a], y, model.cfg.symbols)([b]).argmax(1) == z
    return ok.float().mean().item()


@torch.inference_mode()
def evaluate(cfg, model, waits, fit_count, test_count, words, seed):
    fit = Bank(cfg, model, fit_count, waits, seed)
    test = Bank(cfg, model, test_count, waits, seed + 10)
    # Same architecture and init scheme, never trained. Used only after the instruction.
    fresh = sw.build(replace(cfg, seed=cfg.seed + 7000), cfg.policy)[cfg.policy].eval()
    blocks = {"trained": model.block, "random": fresh.block}
    vocab = {
        "late": [model.cue.weight],
        "flip": list(new_words(model, words, seed + 20)),
    }
    rows = []
    for name in ("late", "flip"):
        y, z = fit.targets(name), test.targets(name)
        ref = mean_rms(fit.states[name][0][0])
        for wait in waits:
            held = holding(model, fit, test, name, wait)
            # One gain for every example, so the instruction stays purely additive.
            gain = mean_rms(fit.states[name][wait][0]) / ref
            for word, pair in enumerate(vocab[name]):
                for source, block in blocks.items():
                    for edit in EDITS:
                        args = (name, wait, block, pair, edit, ref, gain)
                        streams = zip(fit.respond(*args), test.respond(*args), strict=True)
                        for (k, a, b), (_, d, e) in streams:
                            read = c.ridge([wide(a), wide(b - a)], y, cfg.symbols)
                            ok = read([wide(d), wide(e - d)]).argmax(1) == z
                            row = {
                                "test": name,
                                "wait": wait,
                                "block": source,
                                "edit": edit,
                                "updates": k,
                                "word": word,
                                "held": held,
                                "rms_ratio": gain,
                                "probe": ok.float().mean().item(),
                                "probe_quartet": quartets(ok),
                                "native": None,
                                "native_quartet": None,
                            }
                            if name == "late" and source == "trained":
                                got = model.read(model.norm(e)).argmax(1).cpu() == z
                                row["native"] = got.float().mean().item()
                                row["native_quartet"] = quartets(got)
                            rows.append(row)
    return rows


def nominal(rows, updates):
    """Native accuracy with the cue on time. Did this checkpoint learn the task?"""
    return next(
        r["native"]
        for r in rows
        if (r["test"], r["wait"], r["block"], r["edit"], r["updates"])
        == ("late", 0, "trained", "plain", updates)
    )


def summarize(rows):
    """Average over words within a seed first, then over seeds."""
    per_seed = []
    metrics = ("held", "rms_ratio", "probe", "probe_quartet", "native", "native_quartet")
    for values, items in night.grouped(rows, [*GROUP, "seed"]).items():
        row = dict(zip([*GROUP, "seed"], values, strict=True))
        for m in metrics:
            row[m] = None if items[0][m] is None else statistics.mean(i[m] for i in items)
        per_seed.append(row)
    result = []
    for values, items in night.grouped(per_seed, GROUP).items():
        row = dict(zip(GROUP, values, strict=True), seeds=len(items))
        for m in metrics:
            row[m] = None if items[0][m] is None else statistics.mean(i[m] for i in items)
        result.append(row)
    return result


def show(rows, updates):
    """Medians over checkpoints that solved the original task."""
    good = [r for r in rows if r["nominal"] >= 0.9 and r["updates"] == updates]
    if not good:
        print("No checkpoint reached 90% on time, so there is nothing to summarize.")
        return
    count = len({(r["key"], r["seed"]) for r in good})
    print(f"\nMedian % of quartets fully correct, {updates} updates after the instruction,")
    print(f"{count} checkpoints that scored at least 90% on time")
    columns = [(b, e) for b in BLOCKS for e in EDITS]
    print("test  wait   held " + " ".join(f"{b[:5] + '/' + e:>14}" for b, e in columns))
    for (name, wait), items in night.grouped(good, ["test", "wait"]).items():
        cells = [
            statistics.median(
                r["probe_quartet"] for r in items if (r["block"], r["edit"]) == column
            )
            for column in columns
        ]
        held = statistics.median(r["held"] for r in items)
        print(f"{name:<5}{wait:>5}{100 * held:>7.1f} " + " ".join(f"{100 * x:>14.1f}" for x in cells))


def write_report(out, manifest, rows):
    tables = {"scores.csv": rows, "means.csv": summarize(rows)}
    for name, table in tables.items():
        text = night.encode_table(table)
        night.atomic(
            out / name,
            lambda p, text=text: p.write_text(text, encoding="utf-8", newline=""),
        )
    night.save_json(out / "manifest.json", manifest)

    def pack(path):
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            for name in (*tables, "manifest.json"):
                z.write(out / name, name)

    night.atomic(out / "reuse.zip", pack)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=Path("runs/night"))
    p.add_argument("--out", type=Path, default=Path("runs/reuse"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--waits", type=int, nargs="+", default=list(WAITS))
    p.add_argument("--fit", type=int, default=2048)
    p.add_argument("--test", type=int, default=1024)
    p.add_argument("--words", type=int, default=3)
    p.add_argument("--bank", type=int, default=604417000)
    p.add_argument("--limit", type=int, help="stop after this many checkpoints")
    args = p.parse_args(argv)
    if args.run.resolve() in (args.out.resolve(), *args.out.resolve().parents):
        p.error("choose an output directory outside the training run")
    if any(n < 4 or n % 2 for n in (args.fit, args.test)):
        p.error("fit and test counts must be even and >=4")
    waits = sorted(set(args.waits))
    if waits[0] != 0 or args.words < 1 or args.bank < 0:
        p.error("waits must include 0 and not be negative, words >=1, bank >=0")
    if not (args.run / "plan.json").is_file():
        p.error("no plan.json there. Point --run at an overnight run made with --keep")
    try:
        code, jobs = c.sources(args.run)
    except ValueError as e:
        p.error(str(e))
    # Donor controls need a second network's routes for a cue it never waited for.
    jobs = [item for item in jobs if item[0].policy not in sw.DONOR]
    if torch.device(args.device).type == "cpu":
        torch.set_num_threads(1)
    options = {
        "training": code,
        "local": night.fingerprint(),
        "probe": hashlib.sha256(
            Path(__file__).read_bytes() + Path(c.__file__).read_bytes()
        ).hexdigest(),
        "torch": str(torch.__version__),
        "device": args.device,
        "waits": waits,
        "fit": args.fit,
        "test": args.test,
        "words": args.words,
        "bank": args.bank,
    }
    cache = args.out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    rows, checkpoints, updates = [], {}, None
    with night.lock(args.out):
        for j, folder, files in jobs:
            weights = folder / files["bundle"]
            if not (folder / "done.json").is_file() or not weights.is_file():
                continue
            if args.limit and len(checkpoints) >= args.limit:
                break
            updates = j.loops - j.loops // 2
            if updates not in MARKS:
                p.error(f"{j.tag} needs {updates} updates after its cue, not measured")
            data = weights.read_bytes()
            entry = {"job": asdict(j), "sha256": hashlib.sha256(data).hexdigest()}
            path = cache / (j.tag + ".json")
            saved = night.read(path) if path.is_file() else {}
            if saved.get("source") != [options, entry]:
                cfg = replace(j, device=args.device)
                model = c.load_models(cfg, {"bundle": data})[j.policy]
                scores = evaluate(
                    cfg, model, waits, args.fit, args.test, args.words, args.bank
                )
                saved = {"source": [options, entry], "rows": scores}
                night.save_json(path, saved)
            checkpoints[j.tag] = entry
            base = nominal(saved["rows"], updates)
            rows.extend(
                {"key": j.key, "seed": j.seed, "nominal": base, **r} for r in saved["rows"]
            )
            print(f"{j.tag}  on time {100 * base:.1f}%", flush=True)
        if not rows:
            p.error("no finished sealed late-cue checkpoints with weights in this run")
        write_report(args.out, {**options, "checkpoints": checkpoints}, rows)
    show(rows, updates)
    print(f"\n{len(checkpoints)}/{len(jobs)} checkpoints | {args.out / 'reuse.zip'}")


if __name__ == "__main__":
    main()
