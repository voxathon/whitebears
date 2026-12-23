"""Score saved trajectory blocks after exchanging whole latent groups across draws.

Run python -m whitebears.group_shuffle RUN. The strict control preserves even the
multiset of adjacent token pairs at every position for each prefix. Only prefixes
with a changed multiset of complete continuations enter the paired comparison.
"""
import argparse
import json
from pathlib import Path
import random

import torch

from .trajectory import group_repeats, judge, windows


def shuffle(blocks, seed, strict):
    rng = random.Random(seed)
    mixed = blocks.clone()
    n = blocks.size(-1) - 1
    starts = [i+1 for i in range(1, n) if i*8//n != (i-1)*8//n]
    changed = []
    for i, draws in enumerate(mixed):
        before = sorted(draws.tolist())
        for j in starts:
            if not strict:
                order = rng.sample(range(len(draws)), len(draws))
                draws[:, j:] = draws[order, j:]
                continue
            # Each exchange cuts two paths at the same edge. If either endpoint
            # matches, the unordered pair of edges survives the exchange.
            pairs = [(a, b) for a in range(len(draws)) for b in range(a)]
            rng.shuffle(pairs)
            used = set()
            for a, b in pairs:
                if a in used or b in used:
                    continue
                if not (draws[a, j-1] == draws[b, j-1] or draws[a, j] == draws[b, j]):
                    continue
                if (torch.equal(draws[a, :j], draws[b, :j]) or
                        torch.equal(draws[a, j:], draws[b, j:])):
                    continue
                draws[[a, b], j:] = draws[[b, a], j:]
                used.update((a, b))
        if before != sorted(draws.tolist()):
            changed.append(i)
    return mixed, changed


def compare(model, valid, batch, ids, seed, chunk):
    results = {}
    variants = {name: shuffle(ids, seed, strict)
                for name, strict in (("groups", False), ("bigrams", True))}
    active = sorted(set().union(*(indices for _, indices in variants.values())))
    if not active:
        return {name: dict(changed=0) for name in variants}
    selected = tuple(v[active] for v in batch)
    base = judge(model, valid, selected, ids[active], chunk)
    for name, (mixed, indices) in variants.items():
        if not indices:
            results[name] = dict(changed=0)
            continue
        selected = tuple(v[indices] for v in batch)
        altered = judge(model, valid, selected, mixed[indices], chunk)
        delta = altered - base[[active.index(i) for i in indices]]
        results[name] = dict(changed=len(indices), indices=indices, per_prefix=delta.tolist(),
                             mean=delta.mean().item(), median=delta.quantile(.5).item(),
                             wins=int((delta > 0).sum()),
                             before=group_repeats(ids[indices, :, 1:]),
                             after=group_repeats(mixed[indices, :, 1:]))
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument("--arms", nargs="+", default=["hierarchical_prior"])
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=1041)
    a = p.parse_args()
    meta = json.loads((a.run / "results.json").read_text())
    cfg = meta["args"]
    ids = torch.load(a.run / "blocks.pt", map_location="cpu", weights_only=True)
    data = torch.load(a.cache or cfg["cache"], map_location="cpu", weights_only=True)
    if data["model"] != meta["model"] or data.get("revision") != meta.get("revision"):
        p.error("Wrong cache for this model or revision")
    valid, weight = data["valid"], data["weight"]
    del data
    batch = windows(valid, cfg["examples"], cfg["horizon"], torch.Generator().manual_seed(42))
    for name in a.arms:
        if name not in ids or ids[name].shape != (cfg["examples"], cfg["draws"], cfg["horizon"]):
            p.error(f"Expected a saved stochastic arm, got {name}")
        first = torch.cat([(x.to(weight.dtype) @ weight.T).argmax(1) for x in batch[0].split(64)])
        if not torch.equal(ids[name][:, :, 0], first[:, None].expand(-1, cfg["draws"])):
            # CPU vs GPU matmul can flip near-ties. Cross-check against cached
            # hit counts, which also depend on the full reference continuation.
            hit = ids[name][:, :, 1:].eq(batch[2][:, None, 1:]).float().mean().item()
            if abs(hit - meta[name]["hit"]) > 1e-6:
                p.error("Validation sample differs from the saved run")
            print("Warning: first-token argmax differs on CPU, reference hit rate matches")
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        meta["model"], revision=meta.get("revision"), torch_dtype=weight.dtype
    ).eval().requires_grad_(False).to(a.device)
    report = dict(seed=a.seed, examples=cfg["examples"], arms={})
    for name in a.arms:
        print(f"Scoring {name}", flush=True)
        results = compare(model, valid, batch, ids[name], a.seed, cfg["chunk"])
        report["arms"][name] = results
        for key, r in results.items():
            print(f"{key}: changed {r['changed']}/{cfg['examples']}", end=" ")
            if r["changed"]:
                print(f"shuffled - intact {r['mean']:+.5f} median {r['median']:+.5f} "
                      f"intact wins {r['wins']}/{r['changed']}", flush=True)
            else:
                print("(no comparison)")
    (a.run / f"group_shuffle_{a.seed}.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
