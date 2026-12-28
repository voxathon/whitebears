"""Persistent recurrent language modeling. See STREAM.md."""

from __future__ import annotations

import argparse
import hashlib
import math
import platform
import time
from dataclasses import asdict, replace
from pathlib import Path

import torch

from . import overnight as io
from .dispatch_lm import corpus
from .stream_audit import Audit, evaluate
from .stream_lm import ARMS
from .stream_report import report
from .stream_train import Shape, Trainer, digest, lanes

PROFILES = {
    "smoke": (
        Shape(16, 3, 4, 4, 3, 0.001, lifetime=8, rest=2),
        Audit(6, 6, 12, 8, 8, 4),
    ),
    "pilot": (
        Shape(64, 6, 16, 12, 400, 0.001, lifetime=512),
        Audit(64, 256, 512, 2048, 256, 32),
    ),
    "screen": (
        Shape(384, 8, 64, 32, 2000, 0.0003, lifetime=4096),
        Audit(prefix=2048),
    ),
}


def arguments(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", choices=PROFILES, default="screen")
    p.add_argument(
        "--device",
        choices=("cuda", "cpu"),
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--awake", action="store_true")
    p.add_argument("--seeds", type=int, nargs="+")
    p.add_argument("--arms", choices=ARMS, nargs="+", default=list(ARMS))
    p.add_argument("--out", type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--text", type=Path)
    g.add_argument("--corpus", choices=("wikitext", "stdlib"))
    p.add_argument("--hours", type=float, default=0)
    p.add_argument("--every", type=int, default=100)
    for key in (
        "steps",
        "width",
        "slots",
        "ticks",
        "lifetime",
        "rest",
        "chunk",
        "batch",
        "silence",
        "length",
        "generate",
        "prefix",
        "fork",
        "eval-batch",
    ):
        p.add_argument("--" + key, type=int)
    a = p.parse_args(argv)
    if a.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable")
    if a.bf16 and (a.device != "cuda" or not torch.cuda.is_bf16_supported()):
        p.error("BF16 training requires supported CUDA hardware")
    a.seeds = a.seeds or (list(range(5)) if a.profile == "screen" else [0])
    if (
        min(a.seeds) < 0
        or max(a.seeds) > 10**9
        or len(set(a.seeds)) != len(a.seeds)
        or len(set(a.arms)) != len(a.arms)
    ):
        p.error("use distinct arms and seeds with seeds in 0..1000000000")
    if "shuffle" in a.arms and "learned" not in a.arms:
        a.arms.append("learned")
    if not a.text and not a.corpus:
        a.corpus = "wikitext" if a.profile == "screen" else "stdlib"
    a.out = a.out or Path("runs") / (
        "stream" if a.profile == "screen" else "stream_" + a.profile
    )
    train, audit = PROFILES[a.profile]
    a.train = replace(
        train, **{k: v for k in asdict(train) if (v := getattr(a, k, None)) is not None}
    )
    a.audit = replace(
        audit,
        **{
            k: v
            for k in asdict(audit)
            if (v := getattr(a, "eval_batch" if k == "batch" else k)) is not None
        },
    )
    if (
        not math.isfinite(a.hours)
        or a.hours < 0
        or a.every < 1
        or min(v for k, v in asdict(a.train).items() if k not in ("lifetime", "rest"))
        <= 0
        or min(a.train.lifetime, a.train.rest) < 0
        or 0 < a.train.lifetime < a.train.chunk
        or min(asdict(a.audit).values()) <= 0
    ):
        p.error(
            "positive sizes, nonnegative rest and finite hours, and lifetime 0 or >= chunk"
        )
    if (
        min(a.train.slots, a.train.batch, a.audit.batch) < 2
        or a.train.width % 4
        or a.audit.fork > a.audit.length
        or a.audit.generate < 4
    ):
        p.error(
            "need >=2 slots/lanes, width divisible by four, fork <= length and generate >=4"
        )
    return a


def jobs(a):
    order = ("shuffle", "learned", "sync", "fixed", "free", "lag")
    return {
        f"{seed}-{arm}": (seed, arm)
        for seed in a.seeds
        for arm in order
        if arm in a.arms and not (arm == "learned" and "shuffle" in a.arms)
    }


def manifest(a, pair):
    sources = ("stream_lm", "stream_train", "stream_audit", "dispatch_lm")
    return {
        "train": asdict(a.train),
        "audit": asdict(a.audit),
        "seeds": a.seeds,
        "arms": a.arms,
        "device": a.device,
        "gpu": torch.cuda.get_device_name() if a.device == "cuda" else None,
        "bf16": a.bf16,
        "torch": str(torch.__version__),
        "python": platform.python_version(),
        "corpus": a.corpus or "local",
        "sha256": digest(pair),
        "bytes": list(map(len, pair)),
        "code": {
            k: hashlib.sha256(
                Path(__file__).with_name(k + ".py").read_bytes().replace(b"\r\n", b"\n")
            ).hexdigest()
            for k in sources
        },
    }


def setup(a, pair):
    if (
        len(pair[0]) // a.train.batch < a.train.chunk + 1
        or len(pair[1]) // a.audit.batch < a.audit.prefix + a.audit.length + 1
    ):
        raise ValueError(
            "text splits too small for requested train and validation lanes"
        )
    path = a.out / "manifest.json"
    record = manifest(a, pair)
    if path.exists():
        if io.read(path) != record:
            raise ValueError("Changed run, sources or corpus. Use another --out.")
    else:
        if any(p.name not in {".lock", "manifest.json.tmp"} for p in a.out.iterdir()):
            raise ValueError("Choose an empty --out")
        io.save_json(path, record)
    (a.out / ".gitignore").write_text("*.pt\n*.tmp\n.lock\n", encoding="utf-8")
    return lanes(pair[0], a.train.batch, a.device), lanes(
        pair[1], a.audit.batch, a.device
    )


def synchronize(device):
    if device == "cuda":
        torch.cuda.synchronize()


def score(tr, valid, cfg):
    units = tr.cfg.batch * tr.cfg.chunk * tr.cfg.steps
    rows = evaluate(tr.models, valid, cfg)
    for r in rows["scores"]:
        m = tr.models[r["arm"]]
        r.update(
            parameters=sum(p.numel() for p in m.parameters()),
            train_targets=units,
            job_models=len(tr.models),
            job_train_seconds=tr.seconds,
            job_peak_bytes=tr.peak or None,
            job_targets_per_second=len(tr.models) * units / tr.seconds
            if tr.seconds
            else None,
        )
    rows["training"] = tr.curve
    for table in rows.values():
        for row in table:
            row["seed"] = tr.seed
            for field, x in row.items():
                if isinstance(x, float) and not math.isfinite(x):
                    raise FloatingPointError(f"non-finite {field} for {row['arm']}")
    return rows


def run(a, key, spec, data, valid, deadline):
    seed, arm = spec
    folder = a.out / key
    folder.mkdir(exist_ok=True)
    path = folder / "state.pt"
    if a.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    tr = Trainer(data, a.train, arm, seed, a.bf16)
    if path.exists():
        tr.restore(path)
    pending = []
    synchronize(a.device)
    start = time.monotonic()
    while tr.step < a.train.steps:
        pending.append(tr.update())
        if (
            tr.step % a.every
            and tr.step < a.train.steps
            and time.monotonic() < deadline
        ):
            continue
        stats = torch.stack(pending)
        finite = torch.isfinite(stats)
        if not finite.all():
            i, j, col = (~finite).nonzero()[0].tolist()
            field = ("bpb", "gradient norm", "state", "queue")[col]
            raise FloatingPointError(
                f"{list(tr.models)[j]} non-finite {field} at step {tr.step - len(pending) + 1 + i}"
            )
        tr.seconds += time.monotonic() - start
        if a.device == "cuda":
            tr.peak = max(tr.peak, torch.cuda.max_memory_allocated())
        values = stats.mean(0).tolist()
        for name, (loss, grad, h, q) in zip(tr.models, values, strict=True):
            tr.curve.append(
                {
                    "arm": name,
                    "step": tr.step,
                    "updates": len(pending),
                    "train_bpb": loss,
                    "grad_norm": grad,
                    "state_absmax": h,
                    "queue_absmax": q,
                }
            )
        pending.clear()
        print(
            f"{key} {tr.step}/{a.train.steps} BPB {[round(v[0], 4) for v in values]} {tr.seconds:.1f}s",
            flush=True,
        )
        tr.save(path)
        if time.monotonic() >= deadline:
            return False
        start = time.monotonic()
    print(key, "running held-out streams, silence and generation", flush=True)
    result = score(tr, valid, a.audit)
    io.save_json(folder / "done.json", result)
    print(
        key,
        "validation BPB",
        [(r["arm"], round(r["bpb"], 5)) for r in result["scores"]],
        flush=True,
    )
    return True


def main(argv=None):
    a = arguments(argv)
    if a.device == "cpu":
        torch.set_num_threads(1)
    deadline = time.monotonic() + 3600 * a.hours if a.hours else math.inf
    a.out.mkdir(parents=True, exist_ok=True)
    plan = jobs(a)
    print(a.out, a.device, a.train, a.audit, flush=True)
    with io.lock(a.out), io.awake(a.awake):
        data, valid = setup(a, corpus(a.text or a.corpus))
        done, failed = report(a.out, plan)
        for i, (key, spec) in enumerate(plan.items(), 1):
            folder = a.out / key
            if (folder / "done.json").exists() or (folder / "failed.json").exists():
                continue
            if time.monotonic() >= deadline:
                break
            print(f"[{i}/{len(plan)}] {key}", flush=True)
            try:
                if not run(a, key, spec, data, valid, deadline):
                    break
            except FloatingPointError as exc:
                io.save_json(folder / "failed.json", {"job": key, "reason": str(exc)})
                print("Failed", key, exc, flush=True)
            done, failed = report(a.out, plan)
        print(
            f"{done}/{len(plan)} scored, {failed} numerical failures",
            a.out / "stream.zip",
        )
        if done + failed < len(plan):
            print("Repeat the command to resume.")


if __name__ == "__main__":
    main()
