"""Run the Dispatch battery. See DISPATCH.md. Rerun the same command to resume."""

from __future__ import annotations

import argparse
import hashlib
import math
import platform
import time
from pathlib import Path

import torch

from . import dispatch_lm as lm
from . import dispatch_policy as policy
from . import dispatch_train as train
from . import dispatch_vm as vm
from . import overnight as io
from .dispatch_core import ARMS, borrow
from .dispatch_report import report

# width, heads, steps, batch, training programs or context, eval programs or batches
SIZES = {
    "smoke": {"vm": (16, 2, 2, 4, 16, 8), "lm": (16, 2, 2, 4, 16, 2)},
    "pilot": {"vm": (48, 4, 400, 32, 2048, 256), "lm": (64, 4, 300, 8, 64, 16)},
    "screen": {"vm": (64, 4, 1200, 32, 8192, 512), "lm": (384, 6, 2000, 16, 128, 64)},
}
ORDER = (
    "shuffle",
    "hybrid",
    "receiver",
    "shift",
    "direct",
    "dispatch",
    "dispatch_now",
    "sync",
    "shift_hold",
    "damp",
    "delay",
    "random",
    "untied",
)


def arguments(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", choices=SIZES, default="screen")
    p.add_argument(
        "--device",
        choices=["cuda", "cpu"],
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    p.add_argument(
        "--bf16",
        action="store_true",
        help="autocast training on supported CUDA devices",
    )
    p.add_argument("--tasks", nargs="+", choices=["vm", "lm"], default=["vm", "lm"])
    p.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    p.add_argument("--seeds", nargs="+", type=int)
    group = p.add_mutually_exclusive_group()
    group.add_argument(
        "--text", type=Path, help="raw bytes in a local file, contiguous 90/10 split"
    )
    group.add_argument("--corpus", choices=["stdlib", "wikitext"])
    p.add_argument("--out", type=Path)
    p.add_argument(
        "--hours",
        type=float,
        default=0,
        help="soft time budget for this invocation, zero is unlimited",
    )
    p.add_argument(
        "--every", type=int, default=200, help="checkpoint interval in steps"
    )
    p.add_argument(
        "--keep",
        action="store_true",
        help="retain final checkpoints including Adam state",
    )
    p.add_argument(
        "--awake", action="store_true", help="request Windows keep-awake during the run"
    )
    a = p.parse_args(argv)
    if not math.isfinite(a.hours) or a.hours < 0 or a.every < 1:
        p.error("invalid hours or checkpoint interval")
    if a.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable in this torch environment")
    if a.bf16 and (a.device != "cuda" or not torch.cuda.is_bf16_supported()):
        p.error("--bf16 requires a compatible CUDA device")
    a.seeds = a.seeds or (list(range(5)) if a.profile == "screen" else [0])
    if (
        min(a.seeds) < 0
        or max(a.seeds) > 10**9
        or any(len(v) != len(set(v)) for v in (a.tasks, a.arms, a.seeds))
    ):
        p.error("use distinct tasks, arms and seeds with seeds in 0..1000000000")
    if "shuffle" in a.arms and "hybrid" not in a.arms:
        a.arms.append("hybrid")
    if not a.text and not a.corpus:
        a.corpus = "wikitext" if a.profile == "screen" else "stdlib"
    a.out = a.out or Path("runs") / (
        "dispatch" if a.profile == "screen" else f"dispatch_{a.profile}"
    )
    return a


def plan(a):
    # Prioritize complete primary comparisons before spending time on secondary arms.
    return {
        f"{task}-{seed}-{arm}": (task, seed, arm)
        for phase in (ORDER[:3], ORDER[3:])
        for seed in a.seeds
        for task in a.tasks
        for arm in phase
        if arm in a.arms and not (arm == "hybrid" and "shuffle" in a.arms)
    }


def signature(a, data):
    sources = [
        "dispatch",
        "dispatch_core",
        "dispatch_lm",
        "dispatch_policy",
        "dispatch_train",
        "dispatch_vm",
    ]
    config = {
        key: getattr(a, key)
        for key in ("profile", "device", "bf16", "tasks", "arms", "seeds", "keep")
    }
    config.update(
        sizes={task: list(SIZES[a.profile][task]) for task in a.tasks},
        python=platform.python_version(),
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name() if a.device == "cuda" else None,
        code={
            n: hashlib.sha256(
                Path(__file__).with_name(n + ".py").read_bytes()
            ).hexdigest()
            for n in sources
        },
    )
    if data is not None:
        config.update(
            corpus=a.corpus or "local",
            sha256=data.hashes,
            split_bytes=[data.train.numel(), data.valid.numel()],
        )
    return config


# Exact previous dispatch.py bytes on LF and CRLF checkouts. This migration
# changes reporting and failure handling only. Keep the original manifest.
LEGACY_RUNNERS = {
    "d66cf6704a3346c3a62fa9b16cfa8cd3ecd97141086708afb14d91b8c0379955",
    "184aa2c5e3f2b29e448d4c06ef11d42bed352cd1141ab1bacb0142b35c6d93b5",
}


def compatible(root, config):
    original = io.read(root / "manifest.json")
    resume = root / "resume.json"
    if original == config:
        return not resume.exists() or io.read(resume) == config
    if original.get("code", {}).get("dispatch") not in LEGACY_RUNNERS:
        return False
    original["code"]["dispatch"] = config["code"]["dispatch"]
    if original != config:
        return False
    if resume.exists():
        return io.read(resume) == config
    io.save_json(resume, config)
    print(
        "Resuming original Dispatch run with numerical failure reporting.", flush=True
    )
    return True


def prepare(a):
    data = None
    if "lm" in a.tasks:
        _, _, _, batch, length, _ = SIZES[a.profile]["lm"]
        try:
            data = lm.Bytes(lm.corpus(a.text or a.corpus), a.device, length, batch)
        except Exception as e:
            raise RuntimeError(
                "Could not prepare LM data. Offline options are --corpus stdlib, "
                "--text FILE, or --tasks vm. Use a separate --out for different data."
            ) from e
    config = signature(a, data)
    path = a.out / "manifest.json"
    if path.exists():
        if not compatible(a.out, config):
            raise ValueError(
                "Run configuration, source or corpus changed. Choose a fresh --out."
            )
    else:
        if any(f.name not in {".lock", "manifest.json.tmp"} for f in a.out.iterdir()):
            raise ValueError(
                "Choose an empty output directory or a matching Dispatch run."
            )
        io.save_json(path, config)
    (a.out / ".gitignore").write_text("*.pt\n*.tmp\n.lock\n", encoding="utf-8")
    banks = {}
    if "vm" in a.tasks:
        *_, count = SIZES[a.profile]["vm"]
        banks = {
            w: [vm.generate(2000000 + i, w) for i in range(count)] for w in vm.WORLDS
        }
        target = a.out / "controls.json"
        if not target.exists():
            print("Scoring planners on held-out programs", flush=True)
            io.save_json(
                target,
                [{"world": w, **policy.controls(bank)} for w, bank in banks.items()],
            )
    return config, data, banks


def vm_data(a):
    cache = a.out / "teacher.pt"
    count = SIZES[a.profile]["vm"][4]
    if not cache.exists():
        print(f"Building {count} teacher trajectories", flush=True)
        io.atomic(cache, lambda tmp: torch.save(policy.dataset(count), tmp))
    return torch.load(cache, map_location=a.device, weights_only=True)


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


@torch.inference_mode()
def latency(model, donor, batch, device, repeats):
    # Forward with loss on a resident batch. Exclude synthesis of donor schedules.
    forced = borrow(policy.stack_routes(donor(batch)[1])) if donor is not None else None
    g = torch.Generator(device=device).manual_seed(777)
    for _ in range(2):
        model(batch, forced, g)
    sync(device)
    start = time.monotonic()
    for _ in range(repeats):
        model(batch, forced, g)
    sync(device)
    return 1000 * (time.monotonic() - start) / repeats


class NumericalFailure(FloatingPointError):
    """The job cannot be scored. Leave the last good checkpoint alone."""


def run(a, key, spec, data, banks, deadline):
    task, seed, arm = spec
    device = a.device
    width, heads, steps, size, length, count = SIZES[a.profile][task]
    folder = a.out / key
    folder.mkdir(exist_ok=True)
    path = folder / "state.pt"

    def factory(name):
        return (
            lm.LM(width, heads, length, 4, name)
            if task == "lm"
            else policy.Policy(width, heads, name)
        )

    def sample(i):
        g = torch.Generator(device=device).manual_seed(4000000 + seed * 10000000 + i)
        return data.sample(g) if task == "lm" else policy.choose_batch(data, size, g)

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    lr = 0.0003 if task == "lm" and a.profile == "screen" else 0.001
    models, opts = train.build(factory, arm, device, seed, lr)
    last, elapsed, curve, peak = 0, 0.0, [], 0
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        for name, m in models.items():
            m.load_state_dict(state["models"][name])
            opts[name].load_state_dict(state["opts"][name])
        last, elapsed, curve, peak = (
            state["step"],
            state["elapsed"],
            state["curve"],
            state["peak"],
        )
        del state
    sync(device)
    start = time.monotonic()
    pending = []
    for i in range(last + 1, steps + 1):
        stats = train.step(
            models, opts, sample(i), device, 8000000 + seed * 10000000 + i, a.bf16
        )
        # Check every update without a host-device synchronization per step.
        pending.append(stats.detach())
        if i % a.every and i < steps and time.monotonic() < deadline:
            continue
        finite = torch.isfinite(torch.stack(pending))
        if not finite.all():
            offset, index, column = (~finite).nonzero()[0].tolist()
            step = i - len(pending) + 1 + offset
            metric = ("loss", "gradient norm")[column]
            name = list(models)[index]
            raise NumericalFailure(f"{name} had non-finite {metric} at step {step}")
        pending.clear()
        elapsed += time.monotonic() - start
        if device == "cuda":
            peak = max(peak, torch.cuda.max_memory_allocated())
        for name, (loss, grad) in zip(models, stats.tolist(), strict=True):
            curve.append(
                {
                    "task": task,
                    "seed": seed,
                    "arm": name,
                    "step": i,
                    "loss": loss,
                    "grad_norm": grad,
                }
            )
        print(
            f"{key} {i}/{steps} loss {[round(v[0], 4) for v in stats.tolist()]} {elapsed:.1f}s",
            flush=True,
        )
        state = {
            "step": i,
            "elapsed": elapsed,
            "curve": curve,
            "peak": peak,
            "models": {n: m.state_dict() for n, m in models.items()},
            "opts": {n: o.state_dict() for n, o in opts.items()},
        }
        io.atomic(path, lambda tmp, state=state: torch.save(state, tmp))
        if time.monotonic() >= deadline:
            return False
        start = time.monotonic()
    for model in models.values():
        model.eval()
    rows = []
    units = steps * size * (length if task == "lm" else 1)
    for name, m in models.items():
        donor = models["hybrid"] if name == "shuffle" else None
        meta = {
            "task": task,
            "seed": seed,
            "arm": name,
            "job": key,
            "job_models": len(models),
            "parameters": sum(p.numel() for p in m.parameters()),
            "lr": lr,
            "steps": steps,
            "job_train_seconds": elapsed,
            "job_peak_cuda_bytes": peak or None,
            "training_units_per_model": units,
            "job_model_units_per_second": len(models) * units / elapsed,
            "forward_batch_ms": latency(
                m, donor, sample(1), device, 2 if a.profile == "smoke" else 20
            ),
        }
        if task == "lm":
            rows.append(
                {**meta, "world": "validation", **lm.evaluate(m, data, count, donor)}
            )
        else:
            for world, bank in banks.items():
                rows.append({**meta, "world": world, **policy.evaluate(m, bank, donor)})
        print(
            name,
            rows[-1]["bpb"] if task == "lm" else rows[-len(banks)]["success"],
            flush=True,
        )
    for row in rows:
        for metric, value in row.items():
            if isinstance(value, float) and not math.isfinite(value):
                raise NumericalFailure(
                    f"{row['arm']} had non-finite {metric} on {row['world']} at evaluation"
                )
    io.save_json(folder / "done.json", {"scores": rows, "curve": curve})
    if not a.keep:
        path.unlink(missing_ok=True)
    return True


def main(argv=None):
    a = arguments(argv)
    deadline = time.monotonic() + 3600 * a.hours if a.hours else math.inf
    a.out.mkdir(parents=True, exist_ok=True)
    if a.device == "cpu":
        torch.set_num_threads(1)
    jobs = plan(a)
    print(a.out, a.profile, a.device, len(jobs), "jobs", flush=True)
    with io.lock(a.out), io.awake(a.awake):
        config, text, banks = prepare(a)
        done = report(a.out, jobs, config)
        teacher = None
        failed = sum((a.out / k / "failed.json").is_file() for k in jobs)
        for number, (key, spec) in enumerate(jobs.items(), 1):
            failure = a.out / key / "failed.json"
            if (a.out / key / "done.json").exists() or failure.exists():
                continue
            if time.monotonic() >= deadline:
                break
            print(f"[{number}/{len(jobs)}] {key}", flush=True)
            if spec[0] == "vm" and teacher is None:
                teacher = vm_data(a)
            try:
                if not run(
                    a, key, spec, text if spec[0] == "lm" else teacher, banks, deadline
                ):
                    break
            except NumericalFailure as exc:
                io.save_json(failure, {"job": key, "reason": str(exc)})
                failed += 1
                print(f"FAILED {key} - {exc}. Continuing.", flush=True)
            done = report(a.out, jobs, config)
        print(f"{done}/{len(jobs)} scored", a.out / "dispatch.zip")
        if failed:
            print(f"{failed} numerical failures recorded in failures.csv")
        if done + failed < len(jobs):
            print("Time budget reached. Repeat the command to resume.")


if __name__ == "__main__":
    main()
