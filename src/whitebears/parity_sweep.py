"""Paired Stream parity runs. Repeat the command to skip completed jobs."""

import argparse
import json
from pathlib import Path

from . import stream_parity


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/parity"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--arms", nargs="+", default=["learned", "sync", "fixed"])
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--batches", type=int, default=32)
    a = p.parse_args()
    cases = [("fixed", 24, 4, 12), ("document", 6, 2, 7), ("rolling", 6, 2, 12)]
    for seed in a.seeds:
        for task, n, k, length in cases:
            for pause in [7, 0]:
                for arm in a.arms:
                    if arm not in ("learned", "sync", "lag", "fixed", "free"):
                        p.error("unknown arm")
                    path = a.out / f"{task}-{arm}-s{seed}-p{pause}.json"
                    params = {
                        "task": task,
                        "arm": arm,
                        "seed": seed,
                        "device": a.device,
                        "steps": a.steps,
                        "width": 32,
                        "batches": a.batches,
                        "batch": 128,
                        "n": n,
                        "k": k,
                        "length": length,
                        "pause": pause,
                        "out": path,
                    }
                    command = []
                    for key, value in params.items():
                        command.extend(["--" + key, str(value)])
                    stream_parity.main(command)
                    result = json.loads(path.read_text())
                    print(
                        path,
                        "final query bits at 0, 4, 16, 64 ticks",
                        *(
                            round(result["curve"][t]["bits"], 4)
                            for t in ["0", "4", "16", "64"]
                        ),
                        flush=True,
                    )


if __name__ == "__main__":
    main()
