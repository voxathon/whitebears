"""Frozen late-cue experiments. See SURPRISE.md."""

from __future__ import annotations

import argparse
import hashlib
import math
import zipfile
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch
import torch.nn.functional as F

from . import collapse as audit
from . import loop_shift as ls
from . import overnight as night
from . import switchboard as sw
from .toy import Block


@dataclass
class State:
    h: torch.Tensor  # [examples, width]
    q: list[torch.Tensor]  # [examples, heads, head width]


def repeat(x, copies):
    return x.repeat(copies, *([1] * (x.ndim - 1)))


def stack(states):
    return State(
        torch.cat([s.h for s in states]),
        [torch.cat(slot) for slot in zip(*(s.q for s in states), strict=True)],
    )


def radius(h):
    return h.square().mean(-1, keepdim=True).sqrt()


class World:
    """Only the query is active after the seal. Branches share the external draws."""

    def __init__(self, cfg, models, count, depth, seed):
        self.cfg = cfg
        self.m = models[cfg.policy]
        self.batch = ls.sample(
            "late", count, cfg.symbols, 1, sw.gen(seed, cfg.device), cfg.device
        )
        self.seal = cfg.loops // 2
        forced = audit.schedule(cfg, models, self.batch, depth, seed + 1)
        pre = self.m(
            self.batch,
            self.seal + 1,
            forced=forced,
            cut=self.seal,
            intervention="capture",
        )
        self.first = State(
            pre.record["h"][:, -1], [x[:, -1] for x in pre.record["queue"]]
        )
        self.routes = forced[:, :, -1] if forced is not None else None
        if cfg.policy == "static":
            self.routes = pre.routes[0, :, -1].expand(depth, -1, -1)
        self.inject = (
            self.m.encode(self.batch)[:, -1] / math.sqrt(cfg.loops)
            if self.m.arm == "inject"
            else None
        )

    def route(self, x, override):
        # Preserve the singleton position dimension expected by fixed schedules.
        idx, weights = self.m.route(
            x[:, None], None if override is None else override[:, None]
        )
        return idx[:, 0], weights[:, 0]

    def step(self, state, tick, *, override=None, block=None):
        """tick is the number of completed updates. No access to the input table."""
        h = state.h
        copies = len(h) // len(self.first.h)
        if self.m.arm == "clock":
            h = h + self.m.clock.weight[tick % self.cfg.loops]
        if self.inject is not None:
            h = h + repeat(self.inject, copies)
        if block is None:
            block = self.m.block
        x = block.ln1(h)
        if override is None and self.routes is not None:
            override = repeat(self.routes[tick], copies)
        idx, w = self.route(x, override)
        values = block.attn.qkv(x).chunk(3, -1)[2].unflatten(-1, (self.cfg.heads, -1))
        due, q = ls.deliver(state.q, values, w.to(values.dtype))
        h = h + block.attn.proj(due.flatten(1))
        return State(h + block.mlp(block.ln2(h)), q), idx

    def histories(self, ages, horizon):
        """Two counterfactual histories. Only the ordinary one gets the cue on time."""
        ordinary = replace(self.first, h=self.first.h + self.m.cue(self.batch.cue))
        state = stack([self.first, ordinary])
        snapshots = {self.seal: {"choose": self.first}}
        routes = []
        for tick in range(self.seal, max(ages) + horizon):
            state, idx = self.step(state, tick)
            routes.append(idx)
            if tick + 1 in ages:
                snapshots[tick + 1] = {
                    name: State(state.h.chunk(2)[i], [q.chunk(2)[i] for q in state.q])
                    for i, name in enumerate(("choose", "xor"))
                }
        self.no_command = torch.stack(routes)
        return snapshots

    def cohort(self, task):
        """Choose uses all twins. XOR uses pairs differing in the selected bit."""
        if task == "choose":
            return torch.ones_like(self.batch.target, dtype=torch.bool)
        bit = self.batch.target % 2
        return bit != ls.exchange(bit)

    def labels(self, task):
        if task == "choose":
            b = self.batch
            return b.table[:, 0].gather(1, b.starts).T
        bit = self.batch.target % 2
        return torch.stack([bit, 1 - bit])

    def challenge(self, state, task, age, scale, gain, steps, random_block):
        """Issue both commands to each state. Stack arms, then commands, then examples."""
        cue = self.m.cue.weight
        target = self.labels(task)
        mask = self.cohort(task).nonzero().flatten()
        y = target[:, mask].cpu()
        variants = (
            "live",
            "empty",
            "sync",
            "replay",
            "radius",
            "radius_replay",
            "louder",
            "louder_replay",
        )
        scaled = state.h * (scale / radius(state.h).clamp_min(1e-8))

        def branch(mode):
            h = scaled if mode.startswith("radius") else state.h
            q = [torch.zeros_like(v) if mode == "empty" else v for v in state.q]
            return State(
                (
                    h[None] + cue[:, None] * (gain if mode.startswith("louder") else 1)
                ).flatten(0, 1),
                [repeat(v, 2) for v in q],
            )

        start = stack([branch(mode) for mode in variants])
        trial = start
        random_start = stack([branch("live"), branch("radius"), branch("louder")])
        rand = random_start
        out = {}

        def record(name, tick, h, initial):
            x = h.view(2, -1, h.size(-1))[:, mask]
            raw = x.flatten(0, 1)
            normalized = self.m.norm(raw)
            delta = (h - initial).view(2, -1, h.size(-1))[:, mask]
            out[name, tick] = (
                raw.cpu(),
                normalized.cpu(),
                delta.flatten(0, 1).cpu(),
                self.m.read(normalized).argmax(1).cpu(),
            )

        for t in range(steps + 1):
            if t in (0, 1, steps):
                for mode, h, h0 in zip(
                    variants,
                    trial.h.chunk(len(variants)),
                    start.h.chunk(len(variants)),
                    strict=True,
                ):
                    if t or mode in ("live", "radius", "louder"):
                        record(mode, t, h, h0)
                if t:
                    for mode, h, h0 in zip(
                        ("random", "radius_random", "louder_random"),
                        rand.h.chunk(3),
                        random_start.h.chunk(3),
                        strict=True,
                    ):
                        record(mode, t, h, h0)
            if t == steps:
                break
            tick = age + t
            # Replay the same schedule that the undisturbed waiting state used.
            idx = self.no_command[tick - self.seal].chunk(2)[int(task == "xor")]
            fixed = repeat(idx, 2)
            chunks = []
            for mode, h in zip(variants, trial.h.chunk(len(variants)), strict=True):
                if mode == "sync":
                    route = torch.zeros_like(fixed)
                elif mode.endswith("replay") or self.routes is not None:
                    route = fixed
                else:
                    route = self.route(self.m.block.ln1(h), None)[0]
                chunks.append(route)
            trial, _ = self.step(trial, tick, override=torch.cat(chunks))
            rand, _ = self.step(
                rand, tick, override=repeat(fixed, 3), block=random_block
            )
        return y, out


def quartet(pred, y):
    """Order is command, independent pair, twin. Both commands must work for both twins."""
    ok = pred.reshape_as(y) == y
    return ok.reshape(2, -1, 2).all(0).all(1)


def fit_reader(train, labels, classes):
    return audit.ridge([train], labels.flatten(), classes)


def score(train, test, classes, task, age, reference, missed):
    ty, train_data = train
    y, test_data = test
    if min(ty.size(1), y.size(1)) < 2:
        raise ValueError("empty opposite-parity cohort, increase --fit or --test")
    for (mode, t), features in test_data.items():
        row = {
            "task": task,
            "age": age,
            "mode": mode,
            "steps": t,
            "fit_pairs": ty.size(1) // 2,
            "test_pairs": y.size(1) // 2,
        }
        for i, name in enumerate(("raw", "norm", "delta", "native")):
            if name == "native":
                if task != "choose":
                    continue
                pred = features[i]
            else:
                if name == "delta" and t == 0:
                    continue
                probe = fit_reader(train_data[mode, t][i], ty, classes)
                pred = probe([features[i]]).argmax(1)
                if mode == "live":
                    if name not in reference or t not in reference[name]:
                        reference.setdefault(name, {})[t] = probe
                    frozen = reference[name][t]([features[i]]).argmax(1)
                    row[name + "_early_quartet"] = (
                        quartet(frozen, y).float().mean().item()
                    )
            row[name + "_acc"] = (pred == y.flatten()).float().mean().item()
            ok = quartet(pred, y)
            row[name + "_quartet"] = ok.float().mean().item()
            if missed is not None:
                row["both_missed"] = int(missed.sum())
                row[name + "_solved_missed"] = int((ok & missed).sum())
        yield row


def drift(model, old, now, fit, labels, y, age):
    a, b = old.h, now.h
    features = model.norm(b).cpu()
    probe = fit_reader(model.norm(fit.h).cpu(), labels, model.cfg.symbols)
    return {
        "age": age,
        "native": sw.accuracy(model.read(model.norm(b)).cpu(), y),
        "fresh": sw.accuracy(probe([features]), y),
        "rms": ls.rms(b),
        "cos_young": F.cosine_similarity(a, b).mean().item(),
    }


@torch.inference_mode()
def evaluate(cfg, models, ages, fit, test, bank):
    steps = cfg.loops - cfg.loops // 2
    ages = sorted(set(ages) | {cfg.loops})
    model = models[cfg.policy]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(813775 + cfg.seed)
        random_block = Block(cfg.width, cfg.heads, None).to(cfg.device).eval()
    worlds = [
        World(cfg, models, n, max(ages) + steps, seed)
        for n, seed in ((fit, bank), (test, bank + 10))
    ]
    histories = [w.histories(ages, steps) for w in worlds]
    rows, states = [], []
    for task in ("choose", "xor"):
        reference = {}
        early = cfg.loops // 2 if task == "choose" else cfg.loops
        scale = radius(histories[0][early][task].h).median()
        for age in sorted(set(ages) | {early}):
            train, val = [h[age][task] for h in histories]
            gain = radius(train.h).median() / scale.clamp_min(1e-8)
            missed = None
            if task == "xor":
                metrics = drift(
                    model,
                    histories[1][early][task],
                    val,
                    train,
                    *(w.batch.target.cpu() for w in worlds),
                    age,
                )
                if age % 4 == 0 and age // 2 in ages and age // 4 in ages:
                    a, b, c = [
                        histories[1][t][task].h for t in (age // 4, age // 2, age)
                    ]
                    metrics["cos_secants"] = (
                        F.cosine_similarity(b - a, c - b).mean().item()
                    )
                    metrics["linear_error"] = ls.rms(c - (b + 2 * (b - a))) / max(
                        ls.rms(c - b), 1e-8
                    )
                y = worlds[1].batch.target
                wrong = model.read(model.norm(val.h)).argmax(1) != y
                missed = wrong[worlds[1].cohort(task)].view(-1, 2).all(1).cpu()
                metrics["xor_gain"] = gain.item()
                states.append(metrics)
            else:
                # How many of the two unselected options remain independently readable?
                ty, y = [w.labels(task).cpu() for w in worlds]
                choices = []
                for i in range(2):
                    reader = fit_reader(model.norm(train.h).cpu(), ty[i], cfg.symbols)
                    choices.append(reader([model.norm(val.h).cpu()]).argmax(1) == y[i])
                stats = {
                    "choose_gain": gain.item(),
                    "age": age,
                    "candidate_both": (choices[0] & choices[1]).float().mean().item(),
                    "waiting_rms": ls.rms(val.h),
                }
                states.append(stats)
            results = [
                w.challenge(s, task, age, scale, gain, steps, random_block)
                for w, s in zip(worlds, (train, val), strict=True)
            ]
            rows.extend(
                score(
                    *results,
                    cfg.symbols if task == "choose" else 2,
                    task,
                    age,
                    reference,
                    missed,
                )
            )
    merged = {}
    for row in states:
        merged.setdefault(row["age"], {}).update(row)
    return rows, list(merged.values())


def means(rows, keys):
    result = []
    for group, items in night.grouped(rows, keys).items():
        row = dict(zip(keys, group, strict=True))
        row["seeds"] = len(items)
        for k in items[0]:
            if k not in keys and k != "seed":
                row[k] = sum(i[k] for i in items) / len(items)
        result.append(row)
    return result


def report(out, manifest, scores, states):
    tables = {
        "scores.csv": scores,
        "states.csv": states,
        "means.csv": means(scores, ["key", "task", "age", "mode", "steps"]),
        "state_means.csv": means(states, ["key", "age"]),
    }
    for name, table in tables.items():
        night.atomic(
            out / name,
            lambda p, table=table: p.write_text(
                night.encode_table(table), encoding="utf-8", newline=""
            ),
        )
    night.save_json(out / "manifest.json", manifest)

    def pack(path):
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            for name in [*tables, "manifest.json"]:
                z.write(out / name, name)

    night.atomic(out / "surprise.zip", pack)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=Path("runs/night"))
    p.add_argument("--out", type=Path, default=Path("runs/surprise"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--fit", type=int, default=1024)
    p.add_argument("--test", type=int, default=512)
    p.add_argument("--ages", type=int, nargs="+", default=[8, 16, 32, 64, 128, 256])
    p.add_argument("--bank", type=int, default=28371000)
    args = p.parse_args(argv)
    if args.run.resolve() in (args.out.resolve(), *args.out.resolve().parents):
        p.error("choose an output directory outside the training run")
    try:
        source, jobs = audit.sources(args.run)
    except (FileNotFoundError, ValueError) as e:
        p.error(f"{e}. Point --run at the original overnight or loop_shift directory.")
    if not jobs or min(args.ages) < max(j.loops for j, _, _ in jobs):
        p.error("need sealed late jobs and ages at least the nominal horizon")
    if any(n < 32 or n % 2 for n in (args.fit, args.test)) or args.bank < 0:
        p.error("fit and test counts must be even and >=32, bank nonnegative")
    if torch.device(args.device).type == "cpu":
        torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    options = {k: v for k, v in vars(args).items() if k not in ("run", "out")}
    manifest = {
        "training": source,
        "local": night.fingerprint(),
        "torch": str(torch.__version__),
        "audit": hashlib.sha256(
            Path(__file__).read_bytes() + Path(audit.__file__).read_bytes()
        ).hexdigest(),
        **options,
    }
    rows, states, checkpoints = [], [], {}
    with night.lock(args.out):
        if not (args.out / "surprise.zip").exists() and any(
            (args.out / f).exists()
            for f in (
                "scores.csv",
                "means.csv",
                "manifest.json",
                "states.csv",
                "state_means.csv",
            )
        ):
            p.error("output contains another experiment, use a fresh --out")
        folder = args.out / "cache"
        folder.mkdir(exist_ok=True)
        for job, root, files in jobs:
            marker = "results.json" if job.suite == "legacy" else "done.json"
            if not (root / marker).is_file() or not all(
                (root / f).is_file() for f in files.values()
            ):
                continue
            blobs = {k: (root / f).read_bytes() for k, f in files.items()}
            entry = {
                "job": asdict(job),
                "sha256": {k: hashlib.sha256(b).hexdigest() for k, b in blobs.items()},
            }
            checkpoints[job.tag] = entry
            cache = folder / (job.tag + ".json")
            saved = night.read(cache) if cache.is_file() else {}
            if saved.get("source") != [manifest, entry]:
                cfg = replace(job, device=args.device)
                models = audit.load_models(cfg, blobs)
                results, waiting = evaluate(
                    cfg, models, args.ages, args.fit, args.test, args.bank
                )
                saved = {
                    "source": [manifest, entry],
                    "results": results,
                    "waiting": waiting,
                }
                night.save_json(cache, saved)
            for key, table in (("results", rows), ("waiting", states)):
                table.extend(dict(key=job.key, seed=job.seed, **r) for r in saved[key])
            last = states[-1]
            end = {
                r["mode"]: r["delta_quartet"]
                for r in saved["results"]
                if r["age"] == last["age"]
                and r["task"] == "xor"
                and r["steps"] == job.loops - job.loops // 2
            }
            print(
                f"{job.tag} at {last['age']}  old {last['native']:.3f}  probe {last['fresh']:.3f}  "
                f"XOR delta quartets live {end['live']:.3f}  radius {end['radius']:.3f}  "
                f"random at radius {end['radius_random']:.3f}",
                flush=True,
            )
        if not rows:
            p.error("no completed sealed late-cue checkpoints with weights")
        report(args.out, {**manifest, "checkpoints": checkpoints}, rows, states)
        print(
            f"{len(checkpoints)}/{len(jobs)} checkpoints | {args.out / 'surprise.zip'}"
        )


if __name__ == "__main__":
    main()
