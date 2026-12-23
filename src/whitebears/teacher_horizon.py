"""Frozen teacher future marginals. See TEACHER_HORIZON.md for the estimands."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from .block_head import windows
from .horizon import heatmap


def select(ids, horizon, count, limit):
    # Sample the complete original set before taking a subset. Otherwise the
    # second randint in windows() would use a different generator offset.
    indices = torch.arange(ids.numel()).view(*ids.shape, 1)
    flat, labels = windows((indices, ids), horizon, count, torch.Generator().manual_seed(42))
    for i in range(limit):
        row, t = divmod(int(flat[i, 0]), ids.size(1))
        yield row, t, ids[row, :t+1], labels[i, 1:]


def step(model, inputs, past, temperature):
    out = model.base_model(input_ids=inputs, past_key_values=past, use_cache=True)
    logits = model.get_output_embeddings()(out.last_hidden_state[:, -1])
    return (logits.float() / temperature).softmax(-1), out.past_key_values


@torch.inference_mode()
def estimate(model, prefix, horizon, draws, batch, temperature, seed):
    """Two independent estimates of p(+2), ..., p(+H), averaging conditional PMFs."""
    device = model.device
    rng = torch.Generator(device=device).manual_seed(seed)
    first, cache = step(model, prefix[None].to(device), None, temperature)
    means = first.new_zeros(2, horizon-1, first.size(-1))
    for half in means:
        for start in range(0, draws // 2, batch):
            size = min(batch, draws // 2 - start)
            past = copy.deepcopy(cache)
            if hasattr(past, "batch_repeat_interleave"):
                past.batch_repeat_interleave(size)
            else:
                past = tuple(tuple(v.repeat_interleave(size, dim=0) for v in layer)
                             for layer in past)
            p = first.expand(size, -1)
            for position in half:
                # Exponential race samples each row independently without a
                # CPU sync for probability validation on every CUDA step.
                noise = torch.empty_like(p).exponential_(generator=rng)
                token = (p / noise.clamp_min_(1e-30)).argmax(1, keepdim=True)
                p, past = step(model, token, past, temperature)
                position.add_(p.sum(0))
            del past
    means.div_(draws // 2)
    if not torch.isfinite(means).all():
        raise ValueError("Invalid teacher probabilities")
    return means


def logp(p):
    return p.clamp_min(1e-30).log()


def analyze(means, gold):
    """Rows predict offsets, columns score offsets. Never score a half on itself."""
    a, b = means
    total = (a + b) * .5
    cross = -(logp(a) @ b.T + logp(b) @ a.T) * .5
    text = -logp(total.index_select(1, gold.to(total.device)))
    result = {"teacher": cross.cpu().double().numpy(), "text": text.cpu().double().numpy()}
    h = len(a) + 1
    for lo, hi in dict.fromkeys([(2, h), (2, min(4, h)), (5, min(16, h)), (17, h)]):
        if lo > hi:
            continue
        s = slice(lo-2, hi-1)
        u, v = a[s], b[s]
        um, vm = u.mean(0), v.mean(0)
        # Independent halves cancel the positive noise floor of squared distances.
        signal = ((u - um) * (v - vm)).sum(1).mean()
        mix = -0.5 * (logp(um).dot(vm) + logp(vm).dot(um))
        mix_text = -logp(total[s].mean(0)[gold[s].to(total.device)]).mean()
        band = f"{lo}-{hi}"
        result[band + "/teacher/l2"] = signal.item()
        for label, mixture in (("teacher", mix), ("text", mix_text)):
            m = result[label][s, s]
            nll = m.diagonal().mean()
            stem = f"{band}/{label}/"
            result[stem + "nll"] = nll
            result[stem + "perm"] = m.mean() - nll
            result[stem + "reverse"] = m[::-1].diagonal().mean() - nll
            result[stem + "mix"] = mixture.item() - nll
    return result


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def summarize(folder, records, rows):
    def average(k):
        return np.mean([r[k] for r in records], axis=0)

    report = dict(prefixes=len(rows), segments=len(set(rows)), metrics={}, matrices={})
    print("band    target       NLL       perm Δ     rev Δ     mix Δ      L2")
    for key in records[0]:
        if "/" not in key:
            m = torch.from_numpy(average(key))
            heatmap(folder / f"{key}.svg", m)
            report["matrices"][key] = m.tolist()
        else:
            band, target, field = key.split("/")
            stats = report["metrics"].setdefault(band, {}).setdefault(target, {})
            stats[field] = float(average(key))
    for band, targets in report["metrics"].items():
        for target, s in targets.items():
            print(f"{band:7} {target:8} {s['nll']:8.4f} {s['perm']:+11.6f} "
                  f"{s['reverse']:+10.6f} {s['mix']:+10.6f} " +
                  (f"{s['l2']:+.3e}" if "l2" in s else ""))
    write_json(folder / "results.json", report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path, help="Original block_head run folder")
    p.add_argument("--cache", type=Path, help="Override original cache location")
    p.add_argument("--prefixes", type=int, help="First N evaluation prefixes, default all")
    p.add_argument("--draws", type=int, default=128, help="Total trajectories per prefix, split equally")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--temperature", type=float, default=1.)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"),
                   default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    meta = json.loads((args.run / "results.json").read_text())
    cfg = meta["args"]
    path = args.cache or cfg.get("cache")
    count, horizon = cfg["examples"], cfg["horizon"]
    limit = count if args.prefixes is None else args.prefixes
    if not path or not Path(path).is_file():
        p.error("Supply the block_head cache via --cache")
    if not (0 < limit <= count and args.batch > 0 and args.draws >= 2 and
            args.draws % 2 == 0 and 0 < args.temperature < float("inf")):
        p.error("Check prefix count, positive batch and temperature, and even positive draws")
    data = torch.load(path, map_location="cpu", weights_only=True)
    ids = data["valid"][1]
    src = dict(shape=list(ids.shape), sha256=hashlib.sha256(ids.numpy().tobytes()).hexdigest())
    if (src != meta["source"]["valid"] or data["model"] != meta["model"]
            or data["revision"] != meta.get("revision")):
        p.error("Validation tokens, model or revision differ from this run")
    del data
    dtype = torch.float32
    if args.device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    folder = args.out or args.run / f"teacher_d{args.draws}_s{args.seed}"
    folder.mkdir(exist_ok=True, parents=True)
    manifest = dict(version=1, model=meta["model"], revision=meta.get("revision"),
                    source=src, horizon=horizon, examples=count, seed=args.seed,
                    temperature=args.temperature, draws=args.draws, batch=args.batch,
                    device=args.device, dtype=str(dtype), torch=str(torch.__version__))
    config = folder / "config.json"
    if config.exists() and json.loads(config.read_text()) != manifest:
        p.error("Different experiment in this directory. Use --out with a fresh path.")
    write_json(config, manifest)
    print(f"{folder} | {limit} prefixes x {args.draws} draws | {dtype}", flush=True)
    model, records, rows = None, [], []
    start = time.perf_counter()
    completed = 0
    for i, (row, t, prefix, gold) in enumerate(select(ids, horizon, count, limit)):
        file = folder / f"prefix_{i:05d}.npz"
        if not file.exists():
            if model is None:
                from transformers import AutoModelForCausalLM
                model = AutoModelForCausalLM.from_pretrained(
                    meta["model"], revision=manifest["revision"], torch_dtype=dtype
                ).eval().requires_grad_(False).to(args.device)
                start = time.perf_counter()
            pmf = estimate(model, prefix, horizon, args.draws, args.batch,
                           args.temperature, args.seed+i)
            record = analyze(pmf, gold)
            del pmf
            tmp = file.with_suffix(".tmp")
            with tmp.open("wb") as stream:
                np.savez(stream, row=row, t=t, **record)
            tmp.replace(file)
            completed += 1
            elapsed = time.perf_counter() - start
            print(f"{i+1}/{limit} | {elapsed/completed:.2f}s/prefix | "
                  f"17+ perm Δ {record.get('17-'+str(horizon)+'/teacher/perm', 0):+.6f}",
                  flush=True)
        with np.load(file, allow_pickle=False) as saved:
            if (int(saved["row"]), int(saved["t"])) != (row, t):
                raise ValueError(f"Prefix mismatch at {file}")
            records.append({k: saved[k] for k in saved.files if k not in ("row", "t")})
        rows.append(row)
    summarize(folder, records, rows)


if __name__ == "__main__":
    main()
