"""One-pass stochastic future-state generator. See TRAJECTORY.md."""
import argparse
import json
import math
from pathlib import Path
import time

import torch
from torch import nn
import torch.nn.functional as F

from .block_head import scores


def windows(split, count, horizon, rng):
    states, ids = split
    n, length = ids.shape
    row = torch.randint(n, (count,), generator=rng)
    t = torch.randint(length - horizon, (count,), generator=rng)
    pos = t[:, None] + torch.arange(1, horizon+1)
    # h[t] predicts token t+1. Reconstruct h[t+1:t+H] for tokens t+2...t+H.
    return (states[row, t].float(), states[row[:, None], pos[:, :-1]].float(),
            ids[row[:, None], pos], row, t)


class Trajectory(nn.Module):
    def __init__(self, hidden, horizon, width, depth, latent):
        super().__init__()
        self.n = horizon-1
        self.latent = latent
        self.read = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, width))
        self.pos = nn.Parameter(.3 * torch.randn(self.n, width))
        self.noise = nn.Linear(latent, width, bias=False)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(width, 4, 4*width, batch_first=True,
                                       dropout=0., activation="gelu", norm_first=True)
            for _ in range(depth)])
        self.write = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, hidden))
        self.keep = nn.Parameter(torch.full((self.n, 1), .3))
        # Only used while fitting and for an explicitly labeled reconstruction diagnostic.
        self.encoder = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, width),
                                     nn.GELU(), nn.Linear(width, 2*latent))

    def posterior(self, future, eps):
        mu, logvar = self.encoder(future).chunk(2, -1)
        logvar = logvar.clamp(-10, 6)
        kl = .5 * (mu.square() + logvar.exp() - 1 - logvar).sum(-1).mean()
        return mu + (.5*logvar).exp()*eps, kl

    def forward(self, prefix, z):
        x = self.read(prefix)[:, None] + self.pos + self.noise(z)
        for block in self.blocks:
            x = block(x)
        scale = prefix.square().mean(-1, keepdim=True).sqrt()[:, None]
        pred = self.write(x) * scale + self.keep * prefix[:, None]
        return torch.cat((prefix[:, None], pred), 1)


def fit(a, split, weight, stochastic):
    torch.manual_seed(a.seed)
    device = weight.device
    rng = torch.Generator().manual_seed(a.seed)
    head = Trajectory(weight.size(1), a.horizon, a.width, a.depth, a.latent).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr)
    for step in range(a.steps):
        x, future, y, _, _ = windows(split, a.batch, a.horizon, rng)
        x, future = x.to(device), future.to(device)
        eps = torch.randn(a.batch, head.n, a.latent, device=device)
        if stochastic:
            z, kl = head.posterior(future, eps)
        else:
            z, kl = torch.zeros_like(eps), x.new_zeros(())
        states = head(x, z)[:, 1:]
        mse = F.mse_loss(states, future) / future.square().mean().clamp_min(1e-8)
        # Subsample the expensive vocabulary projection, not the trajectory.
        j = torch.rand(a.batch, head.n, generator=rng).topk(a.sample, dim=1).indices
        rows = torch.arange(a.batch)[:, None]
        chosen = states[rows, j].flatten(0, 1)
        gold = y[rows, j+1].flatten().to(device)
        opt.zero_grad(set_to_none=True)
        ce = x.new_zeros(())
        for part, ids in zip(chosen.split(a.chunk), gold.split(a.chunk)):
            loss = F.cross_entropy(scores(part, weight), ids, reduction="sum") / len(gold)
            loss.backward(retain_graph=True)
            ce += loss.detach()
        beta = a.beta * min(1., (step+1) / max(1, a.steps//4))
        (a.mse * mse + beta * kl).backward()
        nn.utils.clip_grad_norm_(head.parameters(), 1.)
        opt.step()
        if (step+1) % max(1, a.steps//4) == 0 or step+1 == a.steps:
            print(f"{step+1:5} CE {ce.item():.3f} MSE {mse.item():.3f} KL {kl.item():.3f}", flush=True)
    return head.eval()


def summarize(logp, pred, gold):
    # [examples, draws, learned positions]. No best-of-N selection.
    marginal = logp.logsumexp(1) - math.log(logp.size(1))
    top = pred.flatten().mode().values
    return dict(nll=-marginal.mean().item(), mean_draw_nll=-logp.mean().item(),
                hit=pred.eq(gold[:, None]).float().mean().item(),
                near_nll=-marginal[:, :3].mean().item(),
                far_nll=-marginal[:, 15:].mean().item() if pred.size(2) >= 16 else None,
                disagreement=pred.ne(pred.roll(1, 1)).float().mean().item(),
                adjacent_repeat=pred[:, :, 1:].eq(pred[:, :, :-1]).float().mean().item(),
                dominant_id=int(top), dominant_share=pred.eq(top).float().mean().item())


@torch.no_grad()
def evaluate(a, head, batch, weight, mode):
    x, future, labels, _, _ = batch
    device = weight.device
    gen = torch.Generator(device=device).manual_seed(a.seed+123)
    draws = 1 if mode == "deterministic" else a.draws
    probs, tokens, kls = [], [], []
    for i in range(0, len(x), a.batch):
        sl = slice(i, i+a.batch)
        prefix = x[sl].to(device).repeat_interleave(draws, 0)
        eps = torch.randn(len(prefix), head.n, head.latent, device=device, generator=gen)
        if mode == "posterior":
            eps, kl = head.posterior(future[sl].to(device).repeat_interleave(draws, 0), eps)
            kls.append(float(kl) * len(prefix))
        elif mode == "deterministic":
            eps.zero_()
        elif mode != "prior":
            raise ValueError(mode)
        states = head(prefix, eps)[:, 1:].flatten(0, 1)
        gold = labels[sl, 1:].repeat_interleave(draws, 0).flatten().to(device)
        for part, ids in zip(states.split(a.chunk), gold.split(a.chunk)):
            logits = scores(part, weight)
            probs.append(-F.cross_entropy(logits, ids, reduction="none"))
            tokens.append(logits.argmax(-1))
    shape = (len(x), draws, head.n)
    pred = torch.cat(tokens).view(shape).cpu()
    logp = torch.cat(probs).view(shape).cpu()
    stats = summarize(logp, pred, labels[:, 1:])
    if kls:
        stats["kl_per_position"] = sum(kls)/(len(x)*draws)
    first = torch.cat([scores(z.to(device), weight).argmax(-1) for z in x.split(a.chunk)]).cpu()
    return stats, torch.cat((first[:, None, None].expand(-1, draws, 1), pred), -1)


def permute_draws(ids, seed):
    """Destroy within-draw dependence, keeping exactly the same tokens per offset."""
    rng = torch.Generator().manual_seed(seed)
    order = torch.rand(ids.shape, generator=rng).argsort(1)
    return ids.gather(1, order)


@torch.inference_mode()
def judge(model, split, batch, ids, chunk):
    """Score all generated tokens after the common first one under the original LM."""
    _, _, _, rows, ends = batch
    losses = []
    for row, end, draws in zip(rows, ends, ids):
        prefix = split[1][row, :int(end)+1].expand(len(draws), -1)
        inputs = torch.cat((prefix, draws[:, :-1]), dim=1).to(model.device)
        hidden = model.base_model(input_ids=inputs, use_cache=False).last_hidden_state
        z = hidden[:, -(draws.size(1)-1):].flatten(0, 1)
        y = draws[:, 1:].flatten().to(model.device)
        values = []
        for part, targets in zip(z.split(chunk), y.split(chunk)):
            logits = model.get_output_embeddings()(part).float()
            values.append(F.cross_entropy(logits, targets, reduction="none"))
        losses.append(torch.cat(values).mean())
    return torch.stack(losses).cpu()


def examples(root, data, batch, generations):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(data["model"], revision=data.get("revision"))
    _, _, gold, rows, ends = batch
    samples = []
    for i in range(min(8, len(rows))):
        prefix = data["valid"][1][rows[i], :int(ends[i])+1]
        sample = dict(prompt=tok.decode(prefix[-80:].tolist()), reference=tok.decode(gold[i].tolist()))
        for key, ids in generations.items():
            sample[key] = tok.batch_decode(ids[i].tolist())
        samples.append(sample)
    (root / "samples.json").write_text(json.dumps(samples, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("runs/qwen_states.pt"))
    p.add_argument("--out", type=Path)
    p.add_argument("--horizon", type=int, default=64)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--latent", type=int, default=16)
    p.add_argument("--lr", type=float, default=.003)
    p.add_argument("--mse", type=float, default=1.)
    p.add_argument("--beta", type=float, default=.05)
    p.add_argument("--sample", type=int, default=4)
    p.add_argument("--examples", type=int, default=64)
    p.add_argument("--draws", type=int, default=4)
    p.add_argument("--chunk", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--decode", action="store_true", help="Load tokenizer and write private sample text")
    p.add_argument("--judge", action="store_true", help="Load frozen LM after training for sequence scoring")
    a = p.parse_args()
    if (min(a.steps, a.batch, a.width, a.depth, a.latent, a.examples, a.chunk, a.sample) < 1
            or a.width % 4 or a.draws < 2 or a.horizon < 3 or a.sample >= a.horizon
            or min(a.beta, a.mse) < 0):
        p.error("Use width divisible by 4, draws >=2, horizon >=3, 0 < sample < horizon")
    data = torch.load(a.cache, map_location="cpu", weights_only=True)
    if min(data[k][1].size(1) for k in ("train", "valid")) <= a.horizon:
        p.error("Horizon must be shorter than cached segments")
    root = a.out or Path("runs") / f"trajectory_{time.time_ns()}"
    root.mkdir(parents=True, exist_ok=False)
    (root / ".gitignore").write_text("*.pt\nsamples.json\n")
    print(f"{data['model']} | {root} | offsets 2..{a.horizon}", flush=True)
    w = data["weight"].to(a.device)
    batch = windows(data["valid"], a.examples, a.horizon, torch.Generator().manual_seed(42))
    report = dict(model=data["model"], revision=data.get("revision"), args=vars(a))
    generations = {}

    def save():
        (root / "results.json").write_text(json.dumps(report, indent=2, default=str, allow_nan=False))

    for mode in ("deterministic", "cvae"):
        print("Training", mode, flush=True)
        head = fit(a, data["train"], w, mode == "cvae")
        torch.save(head.state_dict(), root / (mode + ".pt"))
        for tag in (["prior", "posterior"] if mode == "cvae" else [mode]):
            stats, generated = evaluate(a, head, batch, w, tag)
            report[tag] = stats
            if tag != "posterior":
                generations[tag] = generated
            print(f"{tag:15} NLL {stats['nll']:.4f}   top1 {stats['hit']:.2%}   "
                  f"disagreement {stats['disagreement']:.2%}   adjacent {stats['adjacent_repeat']:.2%}   "
                  f"mode {stats['dominant_share']:.2%}", flush=True)
            save()
        del head
    del w
    torch.save(generations, root / "blocks.pt")
    if a.decode:
        examples(root, data, batch, generations)
    if a.judge:
        from transformers import AutoModelForCausalLM
        if a.device.startswith("cuda"):
            torch.cuda.empty_cache()
        model = AutoModelForCausalLM.from_pretrained(
            data["model"], revision=data.get("revision"), torch_dtype=data["weight"].dtype
        ).eval().requires_grad_(False).to(a.device)
        prior = generations["prior"]
        cases = dict(**generations, shuffled=permute_draws(prior, a.seed+999),
                     reference=batch[2][:, None])
        report["judge"] = {}
        for name, blocks in cases.items():
            losses = judge(model, data["valid"], batch, blocks, a.chunk)
            report["judge"][name] = dict(mean=losses.mean().item(), per_prefix=losses.tolist())
            print(f"Frozen LM NLL {name:15} {losses.mean().item():.4f}", flush=True)
            save()


if __name__ == "__main__":
    main()
