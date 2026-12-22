"""Offline horizon controls. Run python -m whitebears.horizon runs/block_head_...
Uses the original validation sample and cache. No backbone or training required.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import torch

from .block_head import ARMS, Head, scores, windows


def prefixes(split, horizon, count, lag):
    states, ids = split
    # Reuse the training script's sampler on flat indices to recover exactly
    # which prefixes were sampled, even if two states happen to be identical.
    index = torch.arange(ids.numel()).view(*ids.shape, 1)
    flat, gold = windows((index, ids), horizon, count, torch.Generator().manual_seed(42))
    flat = flat.flatten().long()
    valid = flat % ids.size(1) >= lag
    h = states.flatten(0, 1)
    return h[flat].float(), gold[:, 1:], valid, h[flat[valid] - lag].float()


@torch.no_grad()
def collect(head, weight, x, y, chunk):
    """Return log p_i(y_j) and scores for a cyclic mismatch of prefixes."""
    n = y.size(1)
    matrices, mismatched = [], []
    # For output row b, evaluate labels b+1. Equivalent to rolling prefixes by 1.
    next_gold = y.roll(-1, 0)
    for start in range(0, len(x), 8):
        sl = slice(start, start + 8)
        z = head(x[sl].to(weight.device))[:, 1:].flatten(0, 1)
        labels = torch.cat((y[sl], next_gold[sl]), dim=1).repeat_interleave(n, 0)
        kept = []
        for part, ids in zip(z.split(chunk), labels.split(chunk)):
            logp = scores(part, weight).log_softmax(-1)
            kept.append(logp.gather(1, ids.to(weight.device)))
        normal, wrong = torch.cat(kept).view(-1, n, 2*n).split(n, dim=-1)
        matrices.append(normal.cpu())
        mismatched.append(wrong.diagonal(dim1=1, dim2=2).cpu())
    return torch.cat(matrices), torch.cat(mismatched).roll(1, 0)


def controls(logp, wrong, valid, earlier, lo, hi):
    s = slice(lo - 2, hi - 1)
    p = logp[:, s, s].double()
    diag = p.diagonal(dim1=1, dim2=2)
    base = -diag.mean().item()
    # Uniformly permuting rows gives each row probability 1/N at each column.
    out = dict(nll=base, permuted=-p.mean().item(),
               reversed=-p.flip(1).diagonal(dim1=1, dim2=2).mean().item(),
               mixture=(math.log(p.size(1)) - p.logsumexp(1)).mean().item(),
               shuffled=-wrong[:, s].double().mean().item())
    for key in ("permuted", "reversed", "mixture", "shuffled"):
        out[key + "_delta"] = out[key] - base
    if earlier is not None:
        out["paired_nll"] = -diag[valid].mean().item()
        out["earlier"] = -earlier[:, s].double().mean().item()
        out["earlier_delta"] = out["earlier"] - out["paired_nll"]
    return out


def heatmap(path, matrix):
    """Raw NLL and within-target differences. Positive advantage is blue."""
    n = len(matrix)
    gain = matrix.mean(0) - matrix
    low, high = matrix.min().item(), matrix.max().item()
    scale = max(gain.abs().max().item(), 1e-8)
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1150 630" '
           'font-family="sans-serif" fill="#182737"><rect width="100%" height="100%" fill="white"/>',
           '<text x="25" y="27" font-size="17">Rows = prediction offset · Columns = target offset · nats</text>']
    step = 480 / n
    for left, values, title in [(64, matrix, f"NLL · pale {low:.3f} to dark {high:.3f}"),
                                (636, gain, f"Column mean − NLL · red −{scale:.3f} to blue +{scale:.3f}")]:
        svg.append(f'<text x="{left}" y="64">{title}</text>')
        for i, row in enumerate(values.tolist()):
            pos = i * step
            if i % max(1, math.ceil(n / 9)) == 0 or i == n-1:
                svg.append(f'<text x="{left+pos+step/2}" y="96" text-anchor="middle">{i+2}</text>'
                           f'<text x="{left-12}" y="{111+pos+step/2}" text-anchor="end">{i+2}</text>')
            for j, v in enumerate(row):
                f = (v-low) / max(high-low, 1e-8) if left == 64 else v / scale
                rgb = (22, 82, 152) if f >= 0 else (191, 54, 38)
                color = "#"+ "".join(f"{round(249+(c-249)*abs(f)):02x}" for c in rgb)
                svg.append(f'<rect x="{left+j*step}" y="{106+pos}" width="{step+.05}" '
                           f'height="{step+.05}" fill="{color}"><title>+{i+2} vs +{j+2}: {v:.5f}</title></rect>')
    path.write_text("".join(svg) + "</svg>", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--lag", type=int, default=32)
    parser.add_argument("--chunk", type=int, default=64)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = parser.parse_args()
    if min(a.lag, a.chunk) < 1:
        parser.error("lag and chunk must be positive")
    meta = json.loads((a.run / "results.json").read_text())
    cfg = meta["args"]
    path = a.cache or cfg.get("cache")
    if not path or not Path(path).is_file():
        parser.error("Pass --cache PATH to the original block_head state cache")
    data = torch.load(path, map_location="cpu", weights_only=True)
    split = data["valid"]
    expected = meta["source"]["valid"]
    if (data["model"] != meta["model"] or list(split[1].shape) != expected["shape"]
            or hashlib.sha256(split[1].numpy().tobytes()).hexdigest() != expected["sha256"]):
        parser.error("Cache model or validation tokens differ from the original run")
    h = cfg["horizon"]
    x, y, mask, past = prefixes(split, h, cfg["examples"], a.lag)
    weight = data["weight"].to(a.device)
    dest = a.run / f"horizon_lag{a.lag}"
    dest.mkdir(exist_ok=True)
    result = dict(lag=a.lag, earlier_count=len(past), offsets=list(range(2, h+1)), arms={})
    print(f"Matched earlier prefixes: {len(past)}/{len(x)}. Positive delta favors correct order/context.")
    print("arm                   offsets     NLL    perm Δ    rev Δ    mix Δ   swap Δ    old Δ")
    for name in meta:
        arm, _, seed = name.rpartition("_")
        if arm not in ARMS or not seed.isdigit():
            continue
        head = Head(weight.size(1), h, cfg["width"], cfg["depth"], arm)
        head.load_state_dict(torch.load(a.run / (name + ".pt"), map_location="cpu", weights_only=True))
        head.eval().to(a.device)
        p, wrong = collect(head, weight, x, y, a.chunk)
        earlier = None
        if len(past):
            old, _ = collect(head, weight, past, y[mask], a.chunk)
            earlier = old.diagonal(dim1=1, dim2=2)
        matrix = -p.double().mean(0)
        heatmap(dest / (name + ".svg"), matrix)
        bands = {}
        for lo, hi in dict.fromkeys([(2, h), (2, min(h, 4)), (5, min(h, 16)), (17, h)]):
            if lo > hi:
                continue
            r = controls(p, wrong, mask, earlier, lo, hi)
            bands[f"{lo}-{hi}"] = r
            print(f"{name:21} {lo:2}-{hi:<3} {r['nll']:8.4f}" +
                  "".join(f" {r.get(k+'_delta', float('nan')):+8.5f}"
                          for k in ("permuted", "reversed", "mixture", "shuffled", "earlier")), flush=True)
        result["arms"][name] = dict(matrix=matrix.tolist(), bands=bands)
        if abs(matrix.diag().mean().item() - meta[name]["mean_nll"]) > 0.001:
            print("WARNING: original NLL differs by more than 0.001. Check cache and precision.")
    if not result["arms"]:
        parser.error("No trained heads found in results.json")
    (dest / "controls.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(dest)


if __name__ == "__main__":
    main()
