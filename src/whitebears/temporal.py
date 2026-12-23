"""Parallel block decoder with separate mean, motion and prior spread losses. See TEMPORAL.md."""
import argparse
import json
from pathlib import Path
import time

import torch
from torch import nn
import torch.nn.functional as F

from . import trajectory as tr
from .block_head import scores
from .group_shuffle import shuffle


ARMS = ("center", "velocity", "variation", "both", "anchored")
LAGS = (1, 2, 4, 8, 16)


def split_states(x):
    mean = x.mean(1, keepdim=True)
    return mean, x - mean


class Temporal(tr.Trajectory):
    def __init__(self, hidden, horizon, width, depth):
        super().__init__(hidden, horizon, width, depth, 16, "hierarchical")
        self.mean_head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, hidden))
        self.mean_keep = nn.Parameter(torch.tensor(.3))

    def forward(self, prefix, z):
        x = self.read(prefix)[:, None] + self.pos + z
        for block in self.blocks:
            x = block(x)
        scale = prefix.square().mean(-1, keepdim=True).sqrt()[:, None]
        base = self.mean_head(x.mean(1, keepdim=True)) * scale + self.mean_keep * prefix[:, None]
        raw = self.write(x) * scale + self.keep * prefix[:, None]
        _, residual = split_states(raw)
        return torch.cat((prefix[:, None], base + residual), 1)


def relative_mse(pred, target):
    return F.mse_loss(pred, target) / target.square().mean().clamp_min(1e-8)


def reconstruction(pred, target):
    pm, pr = split_states(pred)
    tm, target_residual = split_states(target)
    return (relative_mse(pm, tm), relative_mse(pr, target_residual),
            relative_mse(pred.diff(dim=1), target.diff(dim=1)))


def jump_sizes(x, lag):
    return ((x[:, lag:] - x[:, :-lag]).square().mean(-1) + 1e-8).sqrt()


def variation_loss(prior, target):
    """Compare empirical jump-length distributions. No per-token pairing across draws."""
    losses = []
    for lag in LAGS:
        if lag >= target.size(1):
            continue
        def ordered(x):
            return jump_sizes(x, lag).flatten().sort().values
        losses.append(relative_mse(ordered(prior), ordered(target)))
    return torch.stack(losses).mean()


def token_loss(chosen, gold, weight, chunk, coefficient=1.):
    total = chosen.new_zeros(())
    for part, labels in zip(chosen.split(chunk), gold.split(chunk)):
        term = F.cross_entropy(scores(part, weight), labels, reduction="sum") / len(gold)
        (term * coefficient).backward(retain_graph=True)
        total += term.detach()
    return total


def fit(a, split, weight, arm):
    torch.manual_seed(a.seed)
    device = weight.device
    rng = torch.Generator().manual_seed(a.seed)
    # Prior regularization must not change any other arm's random draws.
    prior_rng = torch.Generator(device=device).manual_seed(a.seed + 456)
    head = Temporal(weight.size(1), a.horizon, a.width, a.depth).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr)
    for step in range(1, a.steps + 1):
        x, target, ids, _, _ = tr.windows(split, a.batch, a.horizon, rng)
        x, target = x.to(device), target.to(device)
        opt.zero_grad(set_to_none=True)
        z, kl = head.draw(x, target)
        pred = head(x, z)[:, 1:]
        mean, residual, velocity = reconstruction(pred, target)
        beta = a.beta * min(1., step / max(1, a.steps//4))
        loss = .5 * (mean + residual) + beta * kl
        if arm in ("velocity", "both", "anchored"):
            loss = loss + a.velocity * velocity
        variation = x.new_zeros(())
        if arm in ("variation", "both", "anchored"):
            noise, _ = head.draw(x, generator=prior_rng)
            prior = head(x, noise)[:, 1:]
            variation = variation_loss(prior, target)
            loss = loss + a.variation * variation

        # Match trajectory.fit's choice of supervised positions and limit live logits.
        j = torch.rand(a.batch, head.n, generator=rng).topk(a.sample, dim=1).indices
        rows = torch.arange(a.batch)[:, None]
        chosen = pred[rows, j].flatten(0, 1)
        gold = ids[rows, j+1].flatten().to(device)
        ce = token_loss(chosen, gold, weight, a.chunk)
        prior_ce = x.new_zeros(())
        if arm == "anchored":
            prior_ce = token_loss(prior[rows, j].flatten(0, 1), gold, weight, a.chunk, a.anchor)
        loss.backward()
        nn.utils.clip_grad_norm_(head.parameters(), 1.)
        opt.step()
        if step % max(1, a.steps//4) == 0 or step == a.steps:
            print(f"{step:5} CE {ce.item():.3f} priorCE {prior_ce.item():.3f} mean {mean.item():.3f} residual {residual.item():.3f} "
                  f"velocity {velocity.item():.3f} variation {variation.item():.3f} KL {kl.item():.3f}",
                  flush=True)
    return head.eval()


@torch.no_grad()
def jump_ratios(a, head, batch):
    """Replay the same prior draws as trajectory.evaluate without the vocab projection."""
    device = next(head.parameters()).device
    gen = torch.Generator(device=device).manual_seed(a.seed+123)
    jumps = {lag: [] for lag in LAGS if lag < head.n}
    for prefix in batch[0].split(a.batch):
        x = prefix.to(device).repeat_interleave(a.draws, 0)
        z, _ = head.draw(x, generator=gen)
        pred = head(x, z)[:, 1:]
        for lag in jumps:
            jumps[lag].append(jump_sizes(pred, lag).flatten())
    return {lag: torch.cat(values).mean().item()/jump_sizes(batch[1], lag).mean().item()
            for lag, values in jumps.items()}


def repeats(ids):
    learned = ids[:, :, 1:]
    return learned[:, :, 1:].eq(learned[:, :, :-1]).float().mean().item()


@torch.inference_mode()
def verify(model, valid, batch, ids, chunk):
    """Offline greedy verification. Check +1 too, but exclude it from trajectory NLL."""
    losses, lengths = [], []
    for row, end, draws in zip(batch[3], batch[4], ids):
        prefix = valid[1][row, :int(end)+1].expand(len(draws), -1)
        inputs = torch.cat((prefix, draws[:, :-1]), 1).to(model.device)
        hidden = model.base_model(input_ids=inputs, use_cache=False).last_hidden_state
        states = hidden[:, -draws.size(1):].flatten(0, 1)
        values, matches = [], []
        for part, target in zip(states.split(chunk), draws.to(model.device).flatten().split(chunk)):
            logits = model.get_output_embeddings()(part).float()
            values.append(F.cross_entropy(logits, target, reduction="none"))
            matches.append(logits.argmax(-1).eq(target))
        losses.append(torch.cat(values).view_as(draws)[:, 1:].mean())
        lengths.append(torch.cat(matches).view_as(draws).cumprod(1).sum(1))
    return torch.stack(losses).cpu(), torch.stack(lengths).cpu()


def controls(model, valid, batch, ids, seed, chunk):
    intact, lengths = verify(model, valid, batch, ids, chunk)
    result = dict(nll=intact.mean().item(), per_prefix=intact.tolist(),
                  greedy_lengths=lengths.tolist(), greedy_mean=lengths.float().mean().item(),
                  greedy_full=int((lengths == ids.size(-1)).sum()))
    print(f"  greedy prefix {result['greedy_mean']:.4f}/{ids.size(-1)} "
          f"including +1, full {result['greedy_full']}/{lengths.numel()}", flush=True)
    mixed = tr.permute_draws(ids, seed)
    changed = [i for i, (x, y) in enumerate(zip(ids, mixed))
               if sorted(x.tolist()) != sorted(y.tolist())]
    variants = dict(tokens=(mixed, changed), groups=shuffle(ids, seed, False),
                    bigrams=shuffle(ids, seed, True))
    print(f"  intact NLL {result['nll']:.4f}", flush=True)
    for key, (other, idx) in variants.items():
        row = result[key] = dict(changed=len(idx), indices=idx)
        if not idx:
            print(f"  {key} no changed prefixes", flush=True)
            continue
        subset = tuple(v[idx] for v in batch)
        delta = tr.judge(model, valid, subset, other[idx], chunk) - intact[idx]
        row.update(mean=delta.mean().item(), median=delta.quantile(.5).item(),
                   per_prefix=delta.tolist(), wins=int((delta > 0).sum()),
                   before=repeats(ids[idx]), after=repeats(other[idx]))
        print(f"  {key} shuffled - intact {row['mean']:+.5f}, wins {row['wins']}/{len(idx)} "
              f"({len(ids)} total), adjacent {row['before']:.2%} -> {row['after']:.2%}", flush=True)
    return result


def judge_all(a, data, batch, blocks, report, save):
    from transformers import AutoModelForCausalLM, __version__
    dtype_arg = "torch_dtype" if __version__.startswith("4.") else "dtype"
    if a.device.startswith("cuda"):
        torch.cuda.empty_cache()
    model = AutoModelForCausalLM.from_pretrained(
        data["model"], revision=data.get("revision"), **{dtype_arg: data["weight"].dtype}
    ).eval().requires_grad_(False).to(a.device)
    ref = tr.judge(model, data["valid"], batch, batch[2][:, None], a.chunk)
    report["judge"] = dict(reference=dict(nll=ref.mean().item(), per_prefix=ref.tolist()))
    print(f"Reference NLL {ref.mean().item():.4f}", flush=True)
    save()
    for name, ids in blocks.items():
        print("Scoring", name, flush=True)
        report["judge"][name] = controls(model, data["valid"], batch, ids, a.seed+999, a.chunk)
        save()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("runs/qwen_states.pt"))
    p.add_argument("--out", type=Path)
    p.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    p.add_argument("--horizon", type=int, default=64)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--lr", type=float, default=.003)
    p.add_argument("--beta", type=float, default=.05)
    p.add_argument("--velocity", type=float, default=1.)
    p.add_argument("--variation", type=float, default=1.)
    p.add_argument("--anchor", type=float, default=.25, help="Prior CE weight for anchored")
    p.add_argument("--sample", type=int, default=4)
    p.add_argument("--examples", type=int, default=64)
    p.add_argument("--draws", type=int, default=4)
    p.add_argument("--chunk", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--decode", action="store_true", help="Decode samples with the cached model's tokenizer")
    p.add_argument("--judge", action="store_true", help="Run frozen LM and three shuffle controls")
    a = p.parse_args()
    if (min(a.steps, a.batch, a.width, a.depth, a.examples, a.chunk, a.sample) < 1
            or a.width % 4 or a.draws < 2 or a.horizon < 3 or a.sample >= a.horizon
            or min(a.beta, a.velocity, a.variation, a.anchor) < 0 or a.lr <= 0):
        p.error("Check positive sizes and lr, nonnegative losses, width divisible by 4, "
                "draws >=2, horizon >=3, sample < horizon")
    data = torch.load(a.cache, map_location="cpu", weights_only=True)
    if min(data[k][1].size(1) for k in ("train", "valid")) <= a.horizon:
        p.error("Horizon must be shorter than cached segments")
    root = a.out or Path("runs") / f"temporal_{time.time_ns()}"
    root.mkdir(parents=True, exist_ok=False)
    (root / ".gitignore").write_text("*.pt\nsamples.json\n")
    print(f"{data['model']} | {root} | offsets 2..{a.horizon}", flush=True)
    w = data["weight"].detach().to(a.device)
    batch = tr.windows(data["valid"], a.examples, a.horizon, torch.Generator().manual_seed(42))
    report = dict(model=data["model"], revision=data.get("revision"), args=vars(a),
                  reference_repeat=repeats(batch[2][:, None]))
    print(f"Reference adjacent {report['reference_repeat']:.2%}")
    blocks = {}

    def save():
        (root / "results.json").write_text(json.dumps(report, indent=2, default=str, allow_nan=False))

    for arm in a.arms:
        print("Training", arm, flush=True)
        head = fit(a, data["train"], w, arm)
        torch.save(head.state_dict(), root / (arm + ".pt"))
        for mode in ("prior", "posterior"):
            name = f"{arm}_{mode}"
            stats, ids = tr.evaluate(a, head, batch, w, mode)
            report[name] = stats
            print(f"{name:22} NLL {stats['nll']:.4f}  top1 {stats['hit']:.2%}  "
                  f"adjacent {stats['adjacent_repeat']:.2%}  mode {stats['dominant_share']:.2%}",
                  flush=True)
            if mode == "prior":
                blocks[name] = ids
                torch.save(blocks, root / "blocks.pt")
                ratios = stats["jump_ratios"] = jump_ratios(a, head, batch)
                print("  jump / teacher " + " ".join(f"lag{k}={v:.3f}" for k, v in ratios.items()))
                rates = stats["group_repeat"]
                if rates:
                    print(f"  adjacent inside {rates['within']:.2%}, across {rates['across']:.2%}")
            save()
        del head
    del w
    if a.decode:
        tr.examples(root, data, batch, blocks)
    if a.judge:
        judge_all(a, data, batch, blocks, report, save)


if __name__ == "__main__":
    main()
