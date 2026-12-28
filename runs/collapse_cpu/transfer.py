"""Follow-up on the fixed-deadline learned and shuffled CPU pairs."""

import argparse
from dataclasses import replace
from pathlib import Path

import torch

from whitebears import collapse as c
from whitebears import overnight as n
from whitebears import switchboard as sw


@torch.inference_mode()
def transfer(cfg, models):
    """New bank, including a probe with a fixed budget spread across depths."""
    model = models[cfg.policy]
    depths = (8, 16, 32, 64, 128, 256)

    def collect(seed, count):
        batch, stream = c.trajectory(cfg, models, count, 256, seed, False)
        return batch.target, {t: model.norm(h) for t, h, _, _ in stream if t in depths}

    labels, x = collect(5729100, 1024)
    y, test = collect(5729200, 1024)
    # Each training pair appears exactly once. Both twins get the same depth.
    choice = torch.arange(len(labels)) // 2 % 4
    mixed = torch.empty_like(x[8])
    for i, t in enumerate(depths[:4]):
        mixed[choice == i] = x[t][choice == i]
    x["mixed"] = mixed
    gen = sw.gen(5729300, "cpu")
    readers = {"native": model.read}
    for t, h in x.items():
        readers[t] = c.ridge([h], labels, cfg.symbols)
    for t, read in readers.items():
        row = {"policy": cfg.policy, "fit": t}
        for depth, features in test.items():
            logits = read(features if t == "native" else [features])
            row[f"loop_{depth}"] = sw.accuracy(logits, y)
        yield row

    # Negative controls retain the joint label counts of paired examples.
    for name in ("mixed", 256):
        scores = torch.empty(64, len(depths))
        for i in range(len(scores)):
            shuffled = labels.view(-1, 2)[
                torch.randperm(len(labels) // 2, generator=gen)
            ].flatten()
            control = c.ridge([x[name]], shuffled, cfg.symbols)
            for k, depth in enumerate(depths):
                scores[i, k] = sw.accuracy(control([test[depth]]), y)
        for stat, result in [("mean", scores.mean(0)), ("max", scores.amax(0))]:
            yield {
                "policy": cfg.policy,
                "fit": f"permuted_{name}_{stat}",
                **{
                    f"loop_{depth}": value
                    for depth, value in zip(depths, result.tolist(), strict=True)
                },
            }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    torch.set_num_threads(1)
    rows = []
    for j, folder, files in c.sources(args.run)[1]:
        if (
            j.seed == args.seed
            and j.loss == "final"
            and j.policy in ("shuffle", "learned")
        ):
            cfg = replace(j, device="cpu")
            models = c.load_models(
                cfg, {k: (folder / f).read_bytes() for k, f in files.items()}
            )
            rows.extend({"seed": j.seed, **r} for r in transfer(cfg, models))
    if not rows:
        p.error("no compatible pair found")
    print(n.encode_table(rows).replace("\r\n", "\n"), end="")


if __name__ == "__main__":
    main()
