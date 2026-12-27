"""Evaluate saved railway weights on equal-length, paired departures. See CROSSINGS.md."""

from __future__ import annotations

import argparse
import hashlib
import io
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from . import overnight as night
from . import railway as rail
from . import switchboard as sw


def crossings(cfg, count, seed):
    """Rows are grouped by graph, original first, then one swap per layer.

    Each layer selects an independent random bijection onto the next layer.
    The two switches implementing it have separately randomized port labels.
    """
    n = cfg.nodes
    if n % 2 or n < 2 or cfg.terminals < 2:
        raise ValueError("need an even number of junctions and two or more terminals")
    h = n // 2
    rng = np.random.default_rng(seed)
    ids = rng.random((count, n)).argsort(1).reshape(count, h, 2)
    exits = n + rng.random((count, cfg.terminals)).argsort(1)[:, :2]
    next_ids = np.concatenate((ids[:, 1:], exits[:, None]), axis=1)
    ports = rng.integers(2, size=ids.shape)
    turns = rng.integers(2, size=(count, h, 1))
    edge = np.empty((count, n, 2), dtype=np.int64)
    row = np.arange(count)[:, None, None]
    edge[row, ids, ports] = next_ids
    edge[row, ids, 1 - ports] = next_ids[:, :, ::-1]
    state = np.empty((count, n), dtype=np.int64)
    state[row, ids] = ports ^ turns
    state = np.repeat(state[:, None], h + 1, axis=1)
    state[row, np.arange(1, h + 1)[None, :, None], ids] ^= 1
    state = state.reshape(-1, n)
    edge = edge.repeat(h + 1, axis=0)
    starts = ids[:, 0].repeat(h + 1, axis=0)
    # Independently walk both paths. Nothing in the model sees the walk.
    answers = []
    for start in starts.T:
        dest, distance = rail.oracle(edge, state, start)
        if not np.all(distance == h):
            raise AssertionError("unequal paths")
        answers.append(dest)
    y = np.stack(answers, axis=1).reshape(count, h + 1, 2)
    if (y[:, 0, 0] == y[:, 0, 1]).any() or not (y[:, 1:] == y[:, :1, ::-1]).all():
        raise AssertionError("broken counterfactual")

    def tensor(a):
        return torch.as_tensor(a, device=cfg.device)

    starts = tensor(starts)
    y = tensor(y)
    first = y[:, :, 0].reshape(1, -1).expand(cfg.depth, -1)
    ep = rail.Episode(
        tensor(edge), tensor(state), starts[:, 0], {}, first, torch.full_like(first, h)
    )
    queries = {h: (starts, y)}
    # A shorter journey on the very same graph controls for a change of topology.
    k = cfg.train_hops
    if 0 < k < h:
        suffix = ids[:, -k].repeat(h + 1, axis=0)
        ys = np.stack(
            [rail.oracle(edge, state, start)[0] for start in suffix.T], axis=1
        )
        queries[k] = (tensor(suffix), tensor(ys.reshape(count, h + 1, 2)))
    return ep, queries


def external(cfg, models, ep, count, seed):
    """One external schedule per graph. Each sibling uses the same draws."""
    size = cfg.nodes // 2 + 1
    donor = None
    if cfg.policy in sw.DONOR:
        # Take one original from each group. schedule() deranges across groups,
        # so no member can receive a schedule from its own graph.
        base = rail.Episode(
            ep.edges[::size],
            ep.initial[::size],
            ep.start[::size],
            {},
            ep.targets[:, ::size],
            ep.hops[:, ::size],
        )
        donor = sw.rail_forward(models["learned"], base)[1]
    shape = (cfg.depth, count, cfg.nodes, cfg.heads)
    plan = sw.schedule(cfg.policy, shape, cfg, sw.gen(seed, cfg.device), donor)
    return None if plan is None else plan.repeat_interleave(size, dim=1)


def measure(pred, y):
    correct = pred.eq(y)
    both = correct.all(-1)
    paired = both[:, :1] & both[:, 1:]
    return {
        "single": correct[:, 0].float().mean(),
        "both": both[:, 0].float().mean(),
        "quartet": paired.float().mean(),
        "first": paired[:, 0].float().mean(),
        "last": paired[:, -1].float().mean(),
        "all_swaps": paired.all(1).float().mean(),
    }


@torch.inference_mode()
def evaluate(cfg, models, count):
    # Reuse the same graph bank across architectures AND training seeds.
    seed = 718203 + cfg.nodes
    ep, queries = crossings(cfg, count, seed)
    plan = external(cfg, models, ep, count, seed + 10000)
    model = models[cfg.policy]
    state = model.initial(ep)
    hops = cfg.nodes // 2
    train = cfg.loops * 3
    ticks = {hops, train, 2 * train, cfg.depth}
    rows = []
    for t in range(cfg.depth):
        schedule = None if plan is None else plan[t]
        state, _, _ = model.step(state, ep.edges, forced=schedule)
        if t + 1 in ticks:
            for length, (starts, y) in queries.items():
                logits = torch.stack([model.read_at(state, idx) for idx in starts.T], 1)
                if not torch.isfinite(logits).all():
                    raise FloatingPointError("nonfinite logits")
                pred = logits.argmax(-1).reshape_as(y)
                # Only crossings downstream of this departure change its answer.
                keep = [0, *range(hops - length + 1, hops + 1)]
                scores = measure(pred[:, keep], y[:, keep])
                rows.append(
                    dict(
                        nodes=cfg.nodes,
                        hops=length,
                        loop=t + 1,
                        graphs=count,
                        **{k: v.item() for k, v in scores.items()},
                    )
                )
    return rows


def audit(job, weights, count):
    sizes = [job.nodes]
    # Only the wired architecture has no learned size-dependent parameters.
    if job.policy not in sw.DENSE and 2 * (job.nodes - 3) > job.nodes:
        sizes.append(2 * (job.nodes - 3))
    result = []
    for size in sizes:
        cfg = replace(job, nodes=size)
        models = sw.build(cfg, cfg.policy)
        if set(models) != set(weights):
            raise ValueError(f"wrong checkpoint for {job.tag}")
        for name, m in models.items():
            m.load_state_dict(weights[name], strict=True)
            m.eval()
        for row in evaluate(cfg, models, count):
            result.append(dict(key=job.key, seed=job.seed, **row))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("runs/night"))
    parser.add_argument("--out", type=Path, default=Path("runs/crossings"))
    parser.add_argument("--graphs", type=int, default=32)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args(argv)
    if args.graphs < 2:
        parser.error("use at least two graphs")
    if args.run.resolve() in (args.out.resolve(), *args.out.resolve().parents):
        parser.error("keep audit outputs outside the overnight run")
    meta = night.read(args.run / "plan.json")
    if not meta["keep"]:
        parser.error("this evaluation requires an overnight run with --keep")
    jobs = [night.Job(**r) for r in meta["jobs"] if r["task"] == "rail"]
    args.out.mkdir(parents=True, exist_ok=True)
    signature = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    table = []
    with night.lock(args.out):
        for j in jobs:
            folder = args.run / j.tag
            path = folder / "weights.pt"
            if not (folder / "done.json").exists() or not path.is_file():
                continue
            cache = args.out / (j.tag + ".json")
            data = path.read_bytes()
            code = hashlib.sha256(data).hexdigest()
            key = [
                signature,
                night.fingerprint(),
                meta["code"],
                code,
                args.device,
                str(torch.__version__),
                args.graphs,
                vars(j),
            ]
            saved = night.read(cache) if cache.exists() else {}
            if saved.get("source") != key:
                print("Checking", j.tag, flush=True)
                weights = torch.load(
                    io.BytesIO(data), map_location="cpu", weights_only=True
                )
                rows = audit(replace(j, device=args.device), weights, args.graphs)
                saved = {"source": key, "rows": rows}
                night.save_json(cache, saved)
            table.extend(saved["rows"])
        if not table:
            parser.error(
                "no completed railway checkpoints found in the original run directory"
            )
        summary = []
        for (key, nodes, hops, tick), rows in night.grouped(
            table, ["key", "nodes", "hops", "loop"]
        ).items():
            mean = {
                k: sum(r[k] for r in rows) / len(rows)
                for k in ("single", "both", "quartet", "first", "last", "all_swaps")
            }
            summary.append(
                dict(
                    key=key, nodes=nodes, hops=hops, loop=tick, seeds=len(rows), **mean
                )
            )
        for name, rows in (("scores.csv", table), ("means.csv", summary)):
            night.atomic(
                args.out / name,
                lambda p, rows=rows: p.write_text(
                    night.encode_table(rows), encoding="utf-8", newline=""
                ),
            )
        done = len({(r["key"], r["seed"]) for r in table})
        print(
            f"{done}/{len(jobs)} railway checkpoints scored | {args.out / 'means.csv'}"
        )


if __name__ == "__main__":
    main()
