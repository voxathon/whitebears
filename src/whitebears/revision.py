"""Paired, inference-only revision probes for overnight railway checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import io
import statistics
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from . import overnight as night
from . import railway as rail
from . import switchboard as sw


def worlds(cfg, batch, seed):
    """Two histories share topology and departure, then disagree only on B."""
    l = cfg.loops
    lengths = np.random.default_rng(seed).integers(1, cfg.train_hops + 1, batch)
    pair = [
        rail.generate(
            cfg,
            np.random.default_rng(seed + 7),
            lengths,
            case,
            2 * l + 1,
            (l, 2 * l),
            batch,
        )
        for case in ("latent", "control")
    ]

    def cat(attr, dim=0):
        return torch.cat([getattr(ep, attr) for ep in pair], dim)

    events = {
        t: tuple(torch.cat(v) for v in zip(*(ep.events[t] for ep in pair), strict=True))
        for t in pair[0].events
    }
    ep = rail.Episode(
        cat("edges"),
        cat("initial"),
        cat("start"),
        events,
        cat("targets", 1),
        cat("hops", 1),
    )
    if not (ep.targets[-1, :batch] != ep.targets[-1, batch:]).all():
        raise ValueError("the two switch settings must have different destinations")
    return ep


def prefix(model, ep, age, timing):
    """Vary time before the first report or between reports. Stop just before diversion."""
    l = model.cfg.loops
    if age < 2 * l or timing not in {"early", "late"}:
        raise ValueError("invalid report time")
    b = l if timing == "early" else age - l
    events = {b: ep.events[l], (b + age) // 2: ep.events[l + l // 2]}
    state = model.initial(ep)
    for t in range(age):
        state = model.step(state, ep.edges, events.get(t))[0]
    return state


def masks(ep, l):
    fork = ep.events[2 * l][0] >= 0
    branch = ep.events[l][0] >= 0
    # Start through the predecessor of the fork, possibly empty.
    path = torch.zeros_like(fork)
    node = ep.start.clone()
    live = torch.ones_like(node, dtype=torch.bool)
    row = torch.arange(len(node), device=node.device)
    for _ in range(ep.initial.size(1)):
        live = live & ~fork[row, node]
        path[row, node] |= live
        dest = ep.edges[row, node, ep.initial[row, node]]
        node = torch.where(live, dest, node)
    if live.any():
        raise ValueError("fork off the initial route")
    return {
        "all": torch.ones_like(fork),
        "fork": fork,
        "branch": branch,
        "upstream": path,
    }


def rms(x):
    return x.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-10)


def interventions(old, young, regions, learned):
    a, b = old.h, young.h
    ra, rb = rms(a), rms(b)
    edits = {"aged": old, "young": young, "unit": replace(old, h=a / ra)}
    for name, mask in regions.items():
        for mode, h in (
            ("radius", a / ra * rb),
            ("direction", b / rb * ra),
            ("both", b),
        ):
            edits[f"{mode}_{name}"] = replace(old, h=torch.where(mask[..., None], h, a))
    if learned:
        edits["queue"] = replace(old, queue=young.queue)
        edits["erase"] = replace(old, queue=[torch.zeros_like(x) for x in old.queue])
    return edits


def responses(model, ep, edits):
    """Batch edits and matched no-change controls. Same state until the event."""
    l = model.cfg.loops
    states = list(edits.values()) * 2

    def cat(name):
        return torch.cat([getattr(s, name) for s in states])

    queue = [torch.cat(q) for q in zip(*(s.queue for s in states), strict=True)]
    state = rail.State(
        cat("h"),
        queue,
        None if states[0].switches is None else cat("switches"),
        cat("start"),
    )
    edges = ep.edges.repeat(len(states), 1, 1)
    update = ep.events[2 * l][0].repeat(len(edits), 1)
    event = (torch.cat((update, torch.full_like(update, -1))), state.start)
    target = torch.stack((ep.targets[-1], ep.targets[-2])).reshape(2, 1, 2, -1)
    trace = []
    finite = []
    for step in range(4 * l):
        state, logits, _ = model.step(state, edges, event if step == 0 else None)
        finite.append(torch.isfinite(logits).all())
        pred = logits.argmax(-1).reshape(2, len(edits), 2, -1)
        trace.append((pred == target).all(2))
    if not torch.stack(finite).all():
        raise FloatingPointError("nonfinite revision logits")
    return torch.stack(trace).cpu().numpy()


def metrics(trace, l):
    changed, held = trace[:, 0], trace[:, 1]
    both = changed & held
    base = both[l - 1, 0]
    hit = both[:-1] & both[1:]
    latency = np.where(hit.any(0), hit.argmax(0) + 1, len(both) + 1)
    for i in range(both.shape[1]):
        clean = both[l - 1, i]
        yield {
            "change": changed[l - 1, i].mean(),
            "hold": held[l - 1, i].mean(),
            "clean": clean.mean(),
            "gain": clean.mean() - base.mean(),
            "rescued": (clean & ~base).mean(),
            "broken": (~clean & base).mean(),
            "clean_end": both[-1, i].mean(),
            "latency": latency[i].mean(),
            "miss": (~hit[:, i].any(0)).mean(),
        }


@torch.inference_mode()
def evaluate(cfg, model, ages, batch, seed):
    model.eval()
    l = cfg.loops
    ep = worlds(cfg, batch, seed)
    regions = masks(ep, l)
    young = prefix(model, ep, 2 * l, "early")
    rows = []
    for age in ages:
        for timing in ("early", "late"):
            old = prefix(model, ep, age, timing)
            if old.switches is not None and not torch.equal(
                old.switches, young.switches
            ):
                raise ValueError("unmatched external state")
            branch = ep.events[l][0].argmax(1)
            local = model.read_at(old, branch).argmax(1)
            before = model.read_at(old, old.start).argmax(1)

            def paired(pred, target):
                return (pred == target).reshape(2, -1).all(0).float().mean().item()

            diag = {
                "local": paired(local, ep.targets[-1]),
                "before": paired(before, ep.targets[-2]),
            }
            for name in ("fork", "branch"):
                a, b = old.h[regions[name]], young.h[regions[name]]
                diag[name + "_rms_ratio"] = (rms(a) / rms(b)).mean().item()
                diag[name + "_cos"] = (
                    torch.nn.functional.cosine_similarity(a, b).mean().item()
                )
            edits = interventions(old, young, regions, cfg.policy == "learned")
            trace = responses(model, ep, edits)
            for edit, stats in zip(edits, metrics(trace, l), strict=True):
                rows.append(
                    dict(
                        key=cfg.key,
                        seed=cfg.seed,
                        age=age,
                        timing=timing,
                        edit=edit,
                        graphs=batch,
                        bank=seed,
                        **diag,
                        **stats,
                    )
                )
    return rows


def selected(j):
    return (
        j.task == "rail"
        and j.loss == "random"
        and (
            (j.suite == "scale" and j.bound == 0 and j.policy in {"sync", "unit"})
            or (j.suite == "access" and j.view == "open" and j.policy == "sync")
            or (j.suite == "routing" and j.policy == "learned")
        )
    )


def summarize(rows):
    group = ["key", "age", "timing", "edit"]
    means = []
    for values, items in night.grouped(rows, group).items():
        r = dict(zip(group, values, strict=True))
        gains = [x["gain"] for x in items]
        r.update(
            n=len(items),
            wins=sum(g > 0 for g in gains),
            gain_sd=statistics.stdev(gains) if len(gains) > 1 else None,
        )
        for key in items[0]:
            if key not in group and key != "seed":
                r[key] = statistics.mean(float(x[key]) for x in items)
        means.append(r)
    return means


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=Path("runs/night"))
    p.add_argument("--out", type=Path, default=Path("runs/revision"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--ages", type=int, nargs="+", default=[56, 256])
    p.add_argument("--graphs", type=int, default=128)
    p.add_argument("--bank", type=int, default=731900)
    args = p.parse_args(argv)
    if args.run.resolve() in (args.out.resolve(), *args.out.resolve().parents):
        p.error("choose an output directory outside the training run")
    meta = night.read(args.run / "plan.json")
    jobs = [j for j in (night.Job(**d) for d in meta["jobs"]) if selected(j)]
    if not jobs or not meta["keep"]:
        p.error("requires the overnight run with --keep and compatible railway jobs")
    if (
        args.graphs < 1
        or args.bank < 0
        or min(args.ages) <= 2 * max(j.loops for j in jobs)
        or len(set(args.ages)) != len(args.ages)
    ):
        p.error(
            "use positive graph count, nonnegative bank and distinct ages beyond the young state"
        )
    if args.device == "cpu":
        torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    manifest = {
        "training_code": meta["code"],
        "local_code": night.fingerprint(),
        "device": args.device,
        "probe": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "torch": str(torch.__version__),
        "graphs": args.graphs,
        "ages": args.ages,
        "bank": args.bank,
        "checkpoints": {},
    }
    with night.lock(args.out):
        if not (args.out / "revision.zip").exists() and any(
            (args.out / f).exists()
            for f in ("scores.csv", "means.csv", "manifest.json")
        ):
            p.error("this output directory contains another experiment")
        for j in jobs:
            d = args.run / j.tag
            if not (d / "done.json").is_file() or not (d / "weights.pt").is_file():
                continue
            print(j.tag, flush=True)
            cfg = replace(j, device=args.device)
            data = (d / "weights.pt").read_bytes()
            manifest["checkpoints"][j.tag] = hashlib.sha256(data).hexdigest()
            weights = torch.load(
                io.BytesIO(data), weights_only=True, map_location="cpu"
            )
            model = sw.build(cfg, j.policy)[j.policy]
            model.load_state_dict(weights[j.policy])
            rows.extend(evaluate(cfg, model, args.ages, args.graphs, args.bank))
        if not rows:
            p.error("no completed checkpoints with weights.pt in this run")
        means = summarize(rows)
        for name, table in (("scores.csv", rows), ("means.csv", means)):
            night.atomic(
                args.out / name,
                lambda path, table=table: path.write_text(
                    night.encode_table(table), encoding="utf-8", newline=""
                ),
            )
        night.save_json(args.out / "manifest.json", manifest)

        def pack(path):
            with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
                for name in ("manifest.json", "scores.csv", "means.csv"):
                    z.write(args.out / name, name)

        night.atomic(args.out / "revision.zip", pack)
        print(
            "Clean response (%) | key, age, reports, seeds, aged, radius, direction, both, young"
        )
        for values, items in night.grouped(means, ["key", "age", "timing"]).items():
            v = {r["edit"]: r["clean"] for r in items}
            print(
                *values,
                items[0]["n"],
                *[
                    f"{100 * v[e]:5.1f}"
                    for e in (
                        "aged",
                        "radius_all",
                        "direction_all",
                        "both_all",
                        "young",
                    )
                ],
            )
        print(
            f"{len(manifest['checkpoints'])}/{len(jobs)} checkpoints | {args.out / 'revision.zip'}"
        )


if __name__ == "__main__":
    main()
