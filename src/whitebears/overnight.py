"""One-command White Bears battery. See OVERNIGHT.md."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import platform
import statistics
import subprocess
import sys
import time
import traceback
import zipfile
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch

from . import switchboard as sw

SUITES = ("scale", "wiring", "routing", "access", "objective", "late", "stress")
DEFAULT_SEEDS = [0, 1, 2, 3, 4]


@dataclass(frozen=True)
class Job:
    suite: str
    seed: int
    policy: str
    device: str
    task: str = "rail"
    view: str = "sealed"
    loss: str = "random"
    width: int = 32
    nodes: int = 10
    terminals: int = 4
    train_hops: int = 3
    batch: int = 32
    eval_batch: int = 128
    loops: int = 4
    depth: int = 64
    steps: int = 1200
    lr: float = 0.001
    heads: int = 4
    delay: int = 3
    symbols: int = 8
    bound: int = 0

    @property
    def seal(self):
        return self.view == "sealed"

    @property
    def key(self):
        return f"{self.suite}-{self.view}-{self.loss}-r{self.bound}-{self.policy}"

    @property
    def tag(self):
        return f"{self.key}-s{self.seed}"


def design(seed, device):
    """A matched control in each block, including cells with the same parameters."""

    def jobs(suite, names, **kwargs):
        for name in names.split():
            yield Job(suite, seed, name, device, **kwargs)

    yield from jobs("scale", "sync unit strong overwrite leak")
    for r in (2, 4):
        yield from jobs("scale", "sync", bound=r)
    yield from jobs("wiring", "sync addresses tape slots4 slots12 stream", steps=1800)
    yield from jobs(
        "routing", "sync learned shuffle uniform heads lag jitter fixed_sample scramble marginal"
    )
    yield from jobs("wiring", "sync addresses tape slots4 slots12 stream", steps=1800, bound=1)
    yield from jobs("routing", "sync learned shuffle uniform", bound=1)
    for view in ("open", "sealed"):
        yield from jobs("access", "sync shuffle", view=view)
    yield from jobs("access", "placebo refresh")
    for loss in ("random", "variable", "final"):
        yield from jobs("objective", "sync unit shuffle", loss=loss)
    late = {
        "task": "late",
        "loops": 8,
        "depth": 64,
        "width": 128,
        "batch": 64,
        "eval_batch": 256,
        "steps": 3000,
        "lr": 0.0005,
    }
    yield from jobs(
        "late",
        "sync shuffle uniform learned scramble marginal matched_drop binary static heads jitter fixed_sample lag",
        loss="final",
        **late,
    )
    yield from jobs("late", "sync learned shuffle binary", loss="variable", **late)
    for size in (0, 1):
        yield from jobs(
            "stress",
            "sync shuffle learned uniform",
            bound=size,
            nodes=20,
            terminals=8,
            train_hops=5,
            width=64,
            loops=7,
            depth=160,
            steps=2400,
        )


def plan(args):
    groups = []
    seen = set()
    # Keep nearby seeds near the front, then alternate families before scaling up.
    for seed in args.seeds:
        count = {}
        for job in design(seed, args.device):
            if job.suite not in args.only:
                continue
            if args.smoke:
                job = replace(
                    job,
                    width=16,
                    batch=4,
                    eval_batch=8,
                    steps=1,
                    depth=20,
                    loops=4,
                    nodes=7,
                    train_hops=2,
                    terminals=4,
                    symbols=4,
                )
            elif args.steps:
                job = replace(job, steps=args.steps)
            # An identical cell can serve as the control for multiple suites.
            identity = replace(job, suite="")
            if identity in seen:
                continue
            seen.add(identity)
            ix = count.get(job.suite, 0)
            count[job.suite] = ix + 1
            groups.append((job, ix))

    def priority(item):
        j, k = item
        first = {
            "scale": 0,
            "wiring": 4,
            "routing": 2,
            "access": 5,
            "objective": 8,
            "late": 3,
            "stress": 16,
        }
        # Matched seed before extra seeds. Always start with sync and unit.
        return (
            first[j.suite] + k + args.seeds.index(j.seed) * 4,
            SUITES.index(j.suite),
            args.seeds.index(j.seed),
        )

    return [j for j, _ in sorted(groups, key=priority)]


def atomic(path, write):
    tmp = path.with_suffix(path.suffix + ".tmp")
    write(tmp)
    tmp.replace(path)


def save_json(path, obj):
    text = json.dumps(obj, indent=2, allow_nan=False)
    atomic(path, lambda tmp: tmp.write_text(text, encoding="utf-8"))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fingerprint():
    h = hashlib.sha256()
    for name in ("overnight.py", "switchboard.py", "railway.py", "loop_shift.py", "toy.py"):
        h.update(Path(__file__).with_name(name).read_bytes())
    return h.hexdigest()


def encode_table(rows):
    f = io.StringIO(newline="")
    writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
    writer.writeheader()
    writer.writerows(rows)
    return f.getvalue()


def grouped(rows, keys):
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in keys), []).append(row)
    return groups


def aggregate(rows):
    by_tag = grouped(rows, ["key"])
    summary = []
    paired = []
    # Same device, view, loss and dimensions except for the factor being compared.
    lookup = {replace(Job(**{k: r[k] for k in Job.__annotations__}), suite=""): r for r in rows}
    for (key,), items in by_tag.items():
        row = {"key": key, "n": len(items)}
        for k in items[0]:
            if k in Job.__annotations__ or k == "key":
                continue
            vals = [r[k] for r in items if isinstance(r.get(k), (int, float))]
            if vals:
                row[k] = statistics.mean(vals)
                row[k + "_n"] = len(vals)
                if len(vals) > 1:
                    row[k + "_sd"] = statistics.stdev(vals)
        summary.append(row)
        diffs = {}
        for r in items:
            job = Job(**{k: r[k] for k in Job.__annotations__})
            controls = [
                ("sync", replace(job, policy="sync")),
                ("learned", replace(job, policy="learned")),
                ("shuffle", replace(job, policy="shuffle")),
                ("sealed", replace(job, view="sealed")),
                ("r0", replace(job, bound=0)),
                ("fixed", replace(job, loss="final")),
                ("random", replace(job, loss="random")),
            ]
            for factor, base in controls:
                if job == base:
                    continue
                ref = lookup.get(replace(base, suite=""))
                if not ref or any(ref[k] != v for k, v in asdict(base).items() if k != "suite"):
                    continue
                for metric in (
                    "hold_train",
                    "hold_end",
                    "short_pair",
                    "wait_pair",
                    "wait_local",
                    "wait_4x",
                    "fresh_pair",
                    "rescale_pair",
                    "wild",
                    "id_agreement",
                    "active",
                    "long_train",
                    "long_end",
                    "late_train",
                    "late_end",
                    "late_tail",
                ):
                    if metric in r:
                        diffs.setdefault((factor, ref["key"], metric), []).append(r[metric] - ref[metric])
        for (factor, ref, metric), vs in diffs.items():
            paired.append(
                {
                    "key": key,
                    "baseline": ref,
                    "factor": factor,
                    "metric": metric,
                    "n": len(vs),
                    "mean_delta": statistics.mean(vs),
                    "wins": sum(v > 0 for v in vs),
                    "sd": statistics.stdev(vs) if len(vs) > 1 else None,
                }
            )
    return summary, paired


def report(root, jobs):
    rows, failures = [], []
    completed = []
    for j in jobs:
        path = root / j.tag
        if (path / "done.json").exists():
            r = read(path / "done.json")
            rows.append({**asdict(j), "key": j.key, **r})
            completed.append(path)
        elif (path / "error.txt").exists():
            failures.append(j.tag)
    summary, paired = aggregate(rows)
    lines = [
        "# White Bears overnight",
        "",
        f"{len(rows)} of {len(jobs)} jobs complete. {len(failures)} failed. Scores are seed means in percent.",
        "",
        "Compare matched seeds in paired.csv. Check training-depth accuracy before interpreting retention.",
        "",
    ]
    for title, columns in [
        (
            "Railway",
            [
                "hold_train",
                "hold_end",
                "long_end",
                "active",
                "short_pair",
                "wait_local",
                "wait_pair",
                "wait_4x",
            ],
        ),
        ("Late cue", ["late_train", "late_end", "late_tail", "late_survival", "freeze_end", "clean_end"]),
    ]:
        lines += [
            f"## {title}",
            "",
            "| Condition | Seeds | " + " | ".join(columns) + " |",
            "|---|---:|" + "---:|" * len(columns),
        ]
        for r in summary:
            if columns[0] in r:
                vals = ["—" if r.get(k) is None else f"{100 * r[k]:.1f}" for k in columns]
                lines.append(f"| {r['key']} | {r['n']} | " + " | ".join(vals) + " |")
        lines.append("")
    lines += [
        "## Paired checks",
        "",
        "Differences are in percentage points. Each comparison uses only completed seed pairs.",
        "",
        "| Condition | Reference | Score | Pairs | Wins | Mean gap | SD |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for d in paired:
        if d["metric"] not in {"wait_pair", "late_end"} or d["factor"] not in {"sync", "r0", "sealed"}:
            continue
        sd = "—" if d["sd"] is None else f"{100 * d['sd']:.1f}"
        lines.append(
            f"| {d['key']} | {d['baseline']} | {d['metric']} | {d['n']} | {d['wins']} | {100 * d['mean_delta']:+.1f} | {sd} |"
        )
    lines.append("")
    if failures:
        lines += ["## Failed jobs", "", *["* " + s for s in failures], ""]
    for name, data in {
        "scores.csv": encode_table(rows),
        "means.csv": encode_table(summary),
        "paired.csv": encode_table(paired),
        "REPORT.md": "\n".join(lines),
    }.items():
        atomic(root / name, lambda temp, data=data: temp.write_text(data, encoding="utf-8", newline=""))

    def pack(tmp):
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as z:
            for name in ("plan.json", "scores.csv", "means.csv", "paired.csv", "REPORT.md"):
                z.write(root / name, name)
            for p in completed:
                for name in ("curves.csv", "train.json"):
                    z.write(p / name, f"{p.name}/{name}")
            for tag in failures:
                z.write(root / tag / "error.txt", f"{tag}/error.txt")

    atomic(root / "share.zip", pack)
    return len(rows), failures


def train_one(j, path, deadline, keep=False):
    """One restartable job. Seeds index the input stream by optimizer step."""
    torch.set_num_threads(min(torch.get_num_threads(), 2))
    begin = time.monotonic()
    models = sw.build(j, j.policy)
    opts = {name: torch.optim.AdamW(m.parameters(), lr=j.lr) for name, m in models.items()}
    checkpoint = path / "progress.pt"
    history = []
    start = elapsed = 0
    if checkpoint.exists():
        state = torch.load(checkpoint, weights_only=True, map_location="cpu")
        if state["job"] != asdict(j):
            raise ValueError("wrong job in checkpoint")
        for name, m in models.items():
            m.load_state_dict(state["models"][name])
            opts[name].load_state_dict(state["optimizers"][name])
        start, elapsed, history = state["step"], state["elapsed"], state["history"]
        print(f"Resumed {j.tag} at step {start}", flush=True)

    def save(step):
        state = {
            "job": asdict(j),
            "step": step,
            "elapsed": elapsed + time.monotonic() - begin,
            "history": history,
            "models": {n: m.state_dict() for n, m in models.items()},
            "optimizers": {n: o.state_dict() for n, o in opts.items()},
        }
        atomic(checkpoint, lambda tmp: torch.save(state, tmp))

    for step in range(start + 1, j.steps + 1):
        values = sw.learning_step(j, models, opts, step)
        if step == 1 or step % 50 == 0 or step == j.steps:
            if not torch.isfinite(values).all():
                raise FloatingPointError(f"nonfinite loss or gradient at {step}")
            stats = values.tolist()
            history.append({"step": step, "stats": dict(zip(models, stats, strict=True))})
            used = elapsed + time.monotonic() - begin
            if step == 1 or step % 250 == 0 or step == j.steps:
                print(
                    f"{j.tag} {step}/{j.steps}  CE {stats[-1][0]:.4f}  acc {stats[-1][1]:.3f}"
                    f"  {used:.0f}s  training ETA {used * (j.steps - step) / step:.0f}s",
                    flush=True,
                )
                save_json(path / "train.json", history)
                save(step)
            if time.time() >= deadline:
                save(step)
                return False
    if time.time() >= deadline:
        return False
    scores, curves = sw.evaluate(j, models)
    if keep:
        atomic(
            path / "weights.pt", lambda tmp: torch.save({n: m.state_dict() for n, m in models.items()}, tmp)
        )
    atomic(path / "curves.csv", lambda tmp: tmp.write_text(encode_table(curves), newline=""))
    scores.update(
        seconds=elapsed + time.monotonic() - begin,
        parameters=sum(p.numel() for p in models[j.policy].parameters()),
    )
    if torch.device(j.device).type == "cuda":
        scores["gpu_peak_mib"] = torch.cuda.max_memory_allocated(j.device) / 2**20
    save_json(path / "done.json", scores)
    checkpoint.unlink(missing_ok=True)
    return True


@contextmanager
def lock(folder):
    # OS releases the advisory lock on exit, including a killed process.
    with (folder / ".lock").open("a+b") as stream:
        if os.name == "nt":
            import msvcrt

            if not stream.tell():
                stream.write(b"0")
                stream.flush()
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def arguments(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    p.add_argument("--hours", type=float, default=8, help="soft wall time per invocation, 0 for full queue")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--only", nargs="+", choices=SUITES, default=list(SUITES))
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--steps", type=int)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--plan", action="store_true")
    p.add_argument("--report-only", action="store_true")
    p.add_argument("--keep", action="store_true", help="save final weights for completed jobs")
    p.add_argument("--allow-sleep", action="store_true", help="Do not request Windows stay awake")
    p.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    p.add_argument("--deadline", type=float, help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    a.out = a.out or Path("runs") / ("night_smoke" if a.smoke else "night")
    if a.seeds is None:
        a.seeds = [0] if a.smoke else DEFAULT_SEEDS
    if len(set(a.seeds)) != len(a.seeds) or min(a.seeds) < 0 or max(a.seeds) > 1000000:
        p.error("specify unique seeds between 0 and 1000000")
    if a.steps is not None and (a.steps < 1 or a.smoke):
        p.error("use positive steps without --smoke")
    if not 0 <= a.hours < 1e5:
        p.error("--hours must be nonnegative and finite")
    return a


@contextmanager
def awake(enabled):
    if not enabled or os.name != "nt":
        yield
        return
    import ctypes

    set_state = ctypes.windll.kernel32.SetThreadExecutionState
    # ES_CONTINUOUS | ES_SYSTEM_REQUIRED. Do not keep the display on.
    old = set_state(0x80000001)
    if not old:
        print("Warning: Windows did not accept the keep-awake request.", flush=True)
    try:
        yield
    finally:
        if old:
            set_state(old)


def main(argv=None):
    a = arguments(argv)
    root = a.out.resolve()
    manifest = root / "plan.json"
    if a.worker is not None:
        meta = read(manifest)
        if meta["code"] != fingerprint():
            raise RuntimeError("source changed during the run")
        job = Job(**meta["jobs"][a.worker])
        return 0 if train_one(job, root / job.tag, a.deadline, meta["keep"]) else 75
    if a.report_only:
        jobs = [Job(**j) for j in read(manifest)["jobs"]]
        with lock(root):
            print(report(root, jobs))
        return 0
    jobs = plan(a)
    if a.plan:
        print(f"{len(jobs)} jobs, {sum(j.steps for j in jobs)} primary training steps plus donor updates")
        for i, j in enumerate(jobs, 1):
            print(i, j.tag, j.steps)
        return 0
    device = torch.device(a.device)
    hardware = torch.cuda.get_device_name(device) if device.type == "cuda" else device.type
    if device.type == "cpu" and not a.smoke:
        print("Running on CPU. Use --device cuda to require the GPU.", flush=True)
    meta = {
        "jobs": [asdict(j) for j in jobs],
        "code": fingerprint(),
        "hardware": hardware,
        "torch": str(torch.__version__),
        "python": platform.python_version(),
        "keep": a.keep,
    }
    root.mkdir(exist_ok=True, parents=True)
    deadline = time.time() + a.hours * 3600 if a.hours else float("inf")
    print(f"{hardware} | {len(jobs)} jobs | {root}", flush=True)
    with lock(root), awake(not a.allow_sleep):
        if manifest.exists():
            if read(manifest) != meta:
                raise ValueError("plan, hardware or source changed. Use --out for a new directory.")
        else:
            if any(x.name != ".lock" for x in root.iterdir()):
                raise ValueError("output directory contains unrelated files")
            save_json(manifest, meta)
            (root / ".gitignore").write_text("*.pt\n*.tmp\n.lock\n*/\n")
        streak = 0
        for i, j in enumerate(jobs):
            path = root / j.tag
            if (path / "done.json").exists():
                continue
            if time.time() >= deadline:
                break
            path.mkdir(exist_ok=True)
            error = path / "error.txt"
            error.unlink(missing_ok=True)
            print(f"[{i + 1}/{len(jobs)}] {j.tag}", flush=True)
            if a.smoke:
                try:
                    code = 0 if train_one(j, path, deadline, a.keep) else 75
                except (RuntimeError, ValueError, ArithmeticError, OSError):
                    error.write_text(traceback.format_exc(), encoding="utf-8")
                    code = 1
            else:
                with error.open("wb") as log:
                    code = subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            "whitebears.overnight",
                            "--out",
                            str(root),
                            "--worker",
                            str(i),
                            "--deadline",
                            str(deadline),
                        ],
                        stderr=log,
                        check=False,
                    ).returncode
            if code in (0, 75):
                error.unlink(missing_ok=True)
                streak = 0
                if code == 75:
                    break
            else:
                if not error.stat().st_size:
                    error.write_text(f"worker exited {code}")
                print(
                    f"Failed {j.tag}: {error.read_text(encoding='utf-8', errors='replace')[-600:]}",
                    flush=True,
                )
                streak += 1
                if streak >= 4:
                    print("Four consecutive failures. Check the error logs.", flush=True)
                    break
            try:
                report(root, jobs)
            except PermissionError as exc:
                print(f"Report file busy, will retry after next job: {exc}", flush=True)
        done, failed = report(root, jobs)
        print(f"{done}/{len(jobs)} complete, {len(failed)} failures | {root / 'share.zip'}", flush=True)
        if done < len(jobs):
            print("Run the same command again to resume.", flush=True)
        return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
