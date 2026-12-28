"""Audit sealed late-cue checkpoints without training. See COLLAPSE.md."""

from __future__ import annotations

import argparse
import hashlib
import io
import math
import statistics
import zipfile
from dataclasses import asdict, replace
from pathlib import Path

import torch
import torch.nn.functional as F

from . import loop_shift as ls
from . import overnight as night
from . import switchboard as sw

EDITS = ("clean", "erase", "drain", "clear", "ramp", "noise")


def rollout(model, batch, depth, forced=None, *, fork=False, seed=0):
    """Yield (loop, residual, pending, delay). After the cut stack edits on batch.

    Capture the real prefix. Once sealed the query can only read itself, so
    attention reduces to V. No table position can affect its future updates.
    """
    cfg, block = model.cfg, model.block
    seal, cut = cfg.loops // 2, cfg.loops
    prefix = model(batch, seal + 1, forced=forced, cut=seal, intervention="capture")
    h = prefix.record["h"][:, -1:]
    queue = [v[:, -1:] for v in prefix.record["queue"]]
    initial = model.encode(batch)[:, -1:] if model.arm == "inject" else None
    static = (
        prefix.routes[0, :, -1:] if getattr(model, "policy", None) == "static" else None
    )
    for r in range(seal):
        yield r + 1, None, None, prefix.routes[r, :, -1:]
    for r in range(seal, depth):
        if r == seal:
            h = h + model.cue(batch.cue)[:, None]
        if fork and r == cut:
            noise = torch.randn(
                h.shape, generator=sw.gen(seed, h.device), device=h.device
            )
            damaged = h + 0.5 * h.square().mean(-1, keepdim=True).sqrt() * noise
            h = torch.cat([damaged if op == "noise" else h for op in EDITS])
            queue = [
                torch.cat(
                    [
                        torch.zeros_like(v) if op in ("clear", "erase") else v
                        for op in EDITS
                    ]
                )
                for v in queue
            ]
            # Report the immediate damage before any opportunity to repair.
            yield cut, h[:, 0], None, None
        copies = len(EDITS) if fork and r >= cut else 1
        if model.arm == "clock":
            h = h + model.clock.weight[r % cut]
        if initial is not None:
            h = h + initial.repeat(copies, 1, 1) / math.sqrt(cut)
        x = block.ln1(h)
        v = block.attn.qkv(x).chunk(3, dim=-1)[2].unflatten(-1, (cfg.heads, -1))
        external = static if forced is None else forced[r, :, -1:]
        if external is not None:
            external = external.repeat(copies, 1, 1)
        idx, weights = model.route(x, external)
        if copies > 1:
            # Ramp one additional head to immediate delivery on each tick.
            chunks = dict(zip(EDITS, idx.chunk(copies), strict=True))
            now = torch.zeros_like(chunks["clean"])
            chunks["drain"] = chunks["clear"] = now
            chunks["ramp"] = torch.where(
                torch.arange(cfg.heads, device=h.device) <= r - cut, now, chunks["ramp"]
            )
            idx, weights = model.route(x, torch.cat(list(chunks.values())))
        due, queue = ls.deliver(queue, v, weights.to(v.dtype))
        h = h + block.attn.proj(due.flatten(2))
        h = h + block.mlp(block.ln2(h))
        yield r + 1, h[:, 0], [q[:, 0].flatten(1) for q in queue], idx


def schedule(cfg, models, batch, depth, seed):
    """Only query routes matter after sealing. Preserve original RNG shapes."""
    name = cfg.policy
    if name not in sw.DONOR | sw.RANDOM:
        return None
    n = len(batch.target)
    shape = (depth, n, cfg.symbols + 1, cfg.heads)
    donor = None
    if name in sw.DONOR:
        # Marginal can move *future table routes* back before sealing.
        # It therefore needs the donor's original full-position trace.
        donor = models["learned"](batch, depth).routes
    rng = sw.gen(seed, cfg.device)
    if cfg.suite == "legacy" and name == "shuffle":
        return donor[:, ls.shuffled_indices(n, rng, cfg.device)]
    if name == "matched_drop":
        delayed = sw.schedule("shuffle", shape, cfg, rng, donor, True)
        remaining = cfg.loops - torch.arange(depth, device=cfg.device) % cfg.loops
        return torch.where(delayed < remaining[:, None, None, None], 0, -1)
    return sw.schedule(name, shape, cfg, rng, donor, True)


def ridge(parts, target, classes):
    """Fit centered ridge with one training-only scalar scale per block."""
    centers = [a.mean(0) for a in parts]
    scales = [
        (a - c).square().sum(1).mean().sqrt().clamp_min(1e-8)
        for a, c in zip(parts, centers)
    ]

    def features(xs):
        return torch.cat([(x - c) / s for x, c, s in zip(xs, centers, scales)], 1)

    x = features(parts)
    y = F.one_hot(target, classes).to(x.dtype)
    base = y.mean(0)
    gram = x.T @ x
    gram.diagonal().add_(0.01 * len(x) / parts[0].size(1))
    w = torch.linalg.solve(gram, x.T @ (y - base))
    return lambda xs: features(xs) @ w + base


def geometry(parts, y, classes):
    z = torch.cat(parts, 1)
    centered = z - z.mean(0)
    labels = F.one_hot(y, classes).to(z.dtype)
    means = labels.T @ centered / labels.sum(0).clamp_min(1)[:, None]
    between = (labels @ means).square().sum()
    # Paired examples differ only by exchanging the two candidate values.
    twin = (z[::2] - z[1::2]).square().sum(1).mean().sqrt()
    return {
        "rank": ls.rank(z),
        "rms": ls.rms(z),
        "class_fraction": (between / centered.square().sum().clamp_min(1e-12)).item(),
        "twin_distance": (
            twin / z.square().sum(1).mean().sqrt().clamp_min(1e-12)
        ).item(),
    }


def trajectory(cfg, models, count, depth, seed, fork):
    batch = ls.sample(
        "late", count, cfg.symbols, 1, sw.gen(seed, cfg.device), cfg.device
    )
    forced = schedule(cfg, models, batch, depth, seed + 1)
    stream = rollout(models[cfg.policy], batch, depth, forced, fork=fork, seed=seed + 2)
    return batch, stream


@torch.inference_mode()
def evaluate(cfg, models, fit, test, depth, bank):
    """Fit and test on disjoint RNG streams, including separate donor banks."""
    model = models[cfg.policy]
    cut = cfg.loops
    marks = {cut, cut + 1, cut + cfg.delay, depth}
    marks.update(range(cut // 2 + 1, cut))
    k = cut
    while k < depth:
        k *= 2
        marks.add(k)
    training_batch, train = trajectory(cfg, models, fit, depth, bank, False)
    test_batch, stream = trajectory(cfg, models, test, depth, bank + 10, True)
    train_y, y = training_batch.target.cpu(), test_batch.target.cpu()
    immediate = torch.zeros((), device=cfg.device, dtype=torch.long).expand(
        depth, test, cfg.symbols + 1, cfg.heads
    )
    always_sync = rollout(model, test_batch, depth, immediate)
    rows, interventions = [], []
    previous = []
    frozen = frozen_norm = damaged = at_cut = None
    for t, h, pending, idx in stream:
        if idx is None:
            noise = h.chunk(len(EDITS))[-1]
            damaged = at_cut & (model.read(model.norm(noise)).argmax(1).cpu() != y)
            continue
        u, train_h, train_q, _ = next(train)
        v, sync_h, _, _ = next(always_sync)
        assert u == v == t
        if h is None:
            continue
        clean = h[:test]
        z = torch.cat([clean] + [q[:test] for q in pending], 1)
        if t in marks:
            a = [p.float().cpu() for p in [train_h, *train_q]]
            b = [p[:test].float().cpu() for p in [h, *pending]]
            norm = model.norm(h)
            pred = model.read(norm).argmax(1).view(-1, test).cpu()
            got = pred == y
            norm_test = [norm[:test].float().cpu()]
            norm_probe = ridge(
                [model.norm(train_h).float().cpu()], train_y, cfg.symbols
            )
            norm_ok = norm_probe(norm_test).argmax(1) == y
            if t == cut:
                at_cut = got[0]
            probe = ridge(a[:1], train_y, cfg.symbols)
            if t == cut:
                frozen = probe
                frozen_norm = norm_probe
            row = {
                "loop": t,
                "accuracy": got[0].float().mean().item(),
                "sync_from_start": sw.accuracy(model.read(model.norm(sync_h)).cpu(), y),
                "twin_both": got[0].view(-1, 2).all(1).float().mean().item(),
                "opposite": (pred[0] == ls.exchange(y)).float().mean().item(),
                "probe": sw.accuracy(probe(b[:1]), y),
                "norm_probe": norm_ok.float().mean().item(),
                "norm_rescued": int((~got[0] & norm_ok).sum()),
                "norm_lost": int((got[0] & ~norm_ok).sum()),
                "frozen_norm_probe": sw.accuracy(frozen_norm(norm_test), y)
                if frozen_norm
                else None,
                "joint_probe": sw.accuracy(ridge(a, train_y, cfg.symbols)(b), y),
                "frozen_probe": sw.accuracy(frozen(b[:1]), y) if frozen else None,
            }
            row.update(geometry(b[:1], y, cfg.symbols))
            row.update(
                {"joint_" + k: v for k, v in geometry(b, y, cfg.symbols).items()}
            )
            for lag in (1, 2):
                change = ls.rms(z - previous[-lag]) if len(previous) >= lag else None
                row[f"absolute_lag{lag}"] = change
                row[f"relative_lag{lag}"] = (
                    change / max(row["joint_rms"], 1e-12)
                    if change is not None
                    else None
                )
            rows.append(row)
            if t > cut:
                for op, correct in zip(EDITS, got, strict=True):
                    eligible = damaged & got[0] if op == "noise" else None
                    interventions.append(
                        {
                            "loop": t,
                            "edit": op,
                            "accuracy": correct.float().mean().item(),
                            "gain": (correct.float() - got[0].float()).mean().item(),
                            "flips": (pred[EDITS.index(op)] != pred[0])
                            .float()
                            .mean()
                            .item(),
                            "lost": (got[0] & ~correct).sum().item(),
                            "saved": (~got[0] & correct).sum().item(),
                            "cut_correct": int(at_cut.sum()),
                            "damaged": int(damaged.sum()),
                            "recoverable": int(eligible.sum())
                            if eligible is not None
                            else None,
                            "recovered": int((eligible & correct).sum())
                            if eligible is not None
                            else None,
                        }
                    )
        previous = [*previous[-1:], z]
    return rows, interventions


def sources(root):
    """Return one entry per target, with the donor path for legacy shuffle."""
    if (root / "plan.json").is_file():
        meta = night.read(root / "plan.json")
        if not meta["keep"]:
            raise ValueError("overnight must have been run with --keep")
        jobs = []
        for item in meta["jobs"]:
            j = night.Job(**item)
            if j.task == "late" and j.seal:
                jobs.append((j, root / j.tag, {"bundle": "weights.pt"}))
        return meta["code"], jobs
    cfg = night.read(root / "config.json")
    if not cfg["seal"] or not cfg["save"] or "late" not in cfg["tasks"]:
        raise ValueError("loop_shift requires --tasks late --seal --save")
    jobs = []
    keys = (
        "width",
        "loops",
        "steps",
        "heads",
        "symbols",
        "delay",
        "depth",
        "lr",
        "batch",
        "eval_batch",
    )
    for seed in cfg["seeds"]:
        arms = list(cfg["arms"])
        if "shuffle" in arms and "learned" not in arms:
            arms.append("learned")
        for arm in arms:
            group = "shuffle" if arm == "learned" and "shuffle" in arms else arm
            job = night.Job(
                "legacy",
                seed,
                arm,
                cfg["device"],
                task="late",
                loss="final",
                **{k: cfg[k] for k in keys},
            )
            files = {arm: arm + ".pt"}
            if arm == "shuffle":
                files["learned"] = "learned.pt"
            jobs.append((job, root / f"late_s{seed}_{group}", files))
    return cfg, jobs


def load_models(cfg, blobs):
    def read(data):
        return torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)

    if cfg.suite == "legacy":
        weights = {k: read(data) for k, data in blobs.items()}
        models = {k: ls.Looped(cfg, "late", k).to(cfg.device) for k in weights}
    else:
        weights = read(blobs["bundle"])
        models = sw.build(cfg, cfg.policy)
    if set(models) != set(weights):
        raise ValueError(f"incompatible weights for {cfg.tag}")
    for k, model in models.items():
        model.load_state_dict(weights[k], strict=True)
        model.eval()
    return models


def summary(rows, keys):
    result = []
    for group, items in night.grouped(rows, keys).items():
        row = dict(zip(keys, group, strict=True), seeds=len(items))
        for k in items[0]:
            if k not in keys and k != "seed" and items[0][k] is not None:
                row[k] = statistics.mean(i[k] for i in items)
        result.append(row)
    return result


def write_report(out, manifest, rows, edits):
    tables = {
        "scores.csv": rows,
        "edits.csv": edits,
        "means.csv": summary(rows, ["key", "loop"]),
        "edit_means.csv": summary(edits, ["key", "loop", "edit"]),
    }
    for name, values in tables.items():
        night.atomic(
            out / name,
            lambda p, values=values: p.write_text(
                night.encode_table(values), encoding="utf-8", newline=""
            ),
        )
    night.save_json(out / "manifest.json", manifest)

    def pack(path):
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            for name in [*tables, "manifest.json"]:
                z.write(out / name, name)

    night.atomic(out / "collapse.zip", pack)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=Path("runs/night"))
    p.add_argument("--out", type=Path, default=Path("runs/collapse"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--fit", type=int, default=1024)
    p.add_argument("--test", type=int, default=512)
    p.add_argument("--depth", type=int, default=256)
    p.add_argument("--bank", type=int, default=870321000)
    args = p.parse_args(argv)
    if args.run.resolve() in (args.out.resolve(), *args.out.resolve().parents):
        p.error("choose an output directory outside the training run")
    try:
        source, jobs = sources(args.run)
    except (FileNotFoundError, ValueError) as e:
        p.error(f"{e}. Point --run at the original overnight or loop_shift directory.")
    if not jobs or any(args.depth <= j.loops for j, _, _ in jobs):
        p.error("need sealed late jobs and a depth greater than the nominal horizon")
    if any(n < 4 or n % 2 for n in (args.fit, args.test)) or args.bank < 0:
        p.error("fit and test counts must be even and >=4, bank nonnegative")
    if torch.device(args.device).type == "cpu":
        torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    options = {k: v for k, v in vars(args).items() if k not in ("run", "out")}
    manifest = dict(
        training=source,
        local=night.fingerprint(),
        torch=str(torch.__version__),
        audit=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        **options,
    )
    rows, edits, checkpoints = [], [], {}
    with night.lock(args.out):
        if not (args.out / "collapse.zip").exists() and any(
            (args.out / f).exists()
            for f in ("scores.csv", "means.csv", "manifest.json", "edits.csv")
        ):
            p.error("output contains another experiment, use a fresh --out")
        cache_dir = args.out / "cache"
        cache_dir.mkdir(exist_ok=True)
        for j, folder, files in jobs:
            marker = "results.json" if j.suite == "legacy" else "done.json"
            if not (folder / marker).is_file() or not all(
                (folder / f).is_file() for f in files.values()
            ):
                continue
            blobs = {k: (folder / f).read_bytes() for k, f in files.items()}
            entry = {
                "job": asdict(j),
                "sha256": {k: hashlib.sha256(v).hexdigest() for k, v in blobs.items()},
            }
            checkpoints[j.tag] = entry
            cache = cache_dir / (j.tag + ".json")
            saved = night.read(cache) if cache.is_file() else {}
            if saved.get("source") != [manifest, entry]:
                cfg = replace(j, device=args.device)
                models = load_models(cfg, blobs)
                clean, interventions = evaluate(
                    cfg, models, args.fit, args.test, args.depth, args.bank
                )
                saved = {
                    "source": [manifest, entry],
                    "clean": clean,
                    "edits": interventions,
                }
                night.save_json(cache, saved)
            for key, table in (("clean", rows), ("edits", edits)):
                table.extend(dict(key=j.key, seed=j.seed, **r) for r in saved[key])
            end = rows[-1]
            acc = next(r["accuracy"] for r in saved["clean"] if r["loop"] == j.loops)
            print(
                f"{j.tag}  acc {acc:.3f} -> {end['accuracy']:.3f}  "
                f"probe {end['probe']:.3f}  joint {end['joint_probe']:.3f}",
                flush=True,
            )
        if not rows:
            p.error("no completed sealed late-cue jobs with weights in this directory")
        write_report(args.out, dict(**manifest, checkpoints=checkpoints), rows, edits)
        print(
            f"{len(checkpoints)}/{len(jobs)} checkpoints | {args.out / 'collapse.zip'}"
        )


if __name__ == "__main__":
    main()
