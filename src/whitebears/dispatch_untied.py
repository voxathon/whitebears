"""Check the five-seed CPU pilot's shift effect without weight sharing.

Run from the repository root with python -m whitebears.dispatch_untied.
Writes CSV to stdout. Requires the same stdlib corpus as the original pilot.
"""

import csv
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from . import dispatch_lm as lm
from . import dispatch_train as train


def shift_input(module, args):
    # Same permutation as direct, on flattened heads before the bias-free W_O.
    (v,) = args
    return (F.pad(v[:, :-1], (0, 0, 1, 0)),)


def factory(arm):
    model = lm.LM(64, 4, 64, 4, "untied")
    if arm == "untied_direct":
        for layer in model.core.layers:
            layer.out.register_forward_pre_hook(shift_input)
    return model


def main():
    torch.set_num_threads(1)
    data = lm.Bytes(lm.docstrings(), "cpu", 64, 8)
    root = Path("runs/dispatch_cpu")
    manifest = json.loads((root / "direct_manifest.json").read_text())
    if data.hashes != manifest["sha256"]:
        raise ValueError(
            "Different stdlib corpus. Rerun the tied pilot on this corpus first."
        )
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["seed", "arm", "parameters", "bpb", "validation_bytes"])
    for seed in range(5):
        for arm in ("untied", "untied_direct"):
            models, opts = train.build(factory, arm, "cpu", seed, 0.001)
            for i in range(1, 301):
                offset = seed * 10_000_000 + i
                batch = data.sample(torch.Generator().manual_seed(4_000_000 + offset))
                train.step(models, opts, batch, "cpu", 8_000_000 + offset)
            model = models[arm].eval()
            row = lm.evaluate(model, data, 16)
            writer.writerow(
                [
                    seed,
                    arm,
                    sum(p.numel() for p in model.parameters()),
                    row["bpb"],
                    row["validation_bytes"],
                ]
            )
            sys.stdout.flush()


if __name__ == "__main__":
    main()
