"""Regenerate the small CPU training run in a fresh directory."""

import argparse
from dataclasses import asdict, replace
from pathlib import Path

import torch

from whitebears import overnight as night


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    root = p.parse_args().out
    root.mkdir(parents=True)
    (root / ".gitignore").write_text("*\n")
    torch.set_num_threads(1)
    jobs = [
        replace(j, width=64, batch=32, steps=2000, lr=0.001)
        for seed in range(3)
        for policy in ("shuffle", "sync", "learned")
        for j in night.design(seed, "cpu")
        if j.task == "late" and j.policy == policy
    ]
    night.save_json(
        root / "plan.json",
        {"code": night.fingerprint(), "keep": True, "jobs": [asdict(j) for j in jobs]},
    )
    for j in jobs:
        folder = root / j.tag
        folder.mkdir()
        if j.policy == "learned":
            # This is the actual trained scheduler that supplied shuffle's routes.
            source = root / replace(j, policy="shuffle").tag / "weights.pt"
            pair = torch.load(source, weights_only=True, map_location="cpu")
            torch.save({"learned": pair["learned"]}, folder / "weights.pt")
            night.save_json(folder / "done.json", {"extracted": True})
        else:
            night.train_one(j, folder, float("inf"), keep=True)


if __name__ == "__main__":
    main()
