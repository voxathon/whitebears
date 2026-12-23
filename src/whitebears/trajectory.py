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


def gaussian(prior, eps, posterior=None):
    """Reparameterized draw and per-example analytic KL(q || p)."""
    p, lp = prior.chunk(2, dim=-1)
    lp = lp.clamp(-8, 5)
    if posterior is None:
        return p + (.5 * lp).exp() * eps, None
    q, lq = posterior.chunk(2, dim=-1)
    lq = lq.clamp(-8, 5)
    kl = .5 * ((lq-lp).expm1() - (lq-lp) + (q-p).square() * (-lp).exp())
    return q + (.5 * lq).exp() * eps, kl.sum(-1)


class SharedLatent(nn.Module):
    """Single block code, optionally with parallel sub-block codes conditional on it."""
    def __init__(self, hidden, width, n, hierarchical):
        super().__init__()
        self.n = n
        self.global_dim = 64 if hierarchical else 128
        self.groups = min(n, 8) if hierarchical else 0
        self.dim = self.global_dim + self.groups * 8
        self.context = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, width), nn.GELU())
        self.prior = nn.Linear(width, 2*self.global_dim)
        self.future = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, width))
        self.pos = nn.Parameter(.3 * torch.randn(n, width))
        self.pool = nn.TransformerEncoderLayer(width, 4, 2*width, batch_first=True,
                                                norm_first=True, dropout=0., activation="gelu")
        self.posterior = nn.Linear(2*width, 2*self.global_dim)
        # Use both shift and position-specific modulation to expose the common draw.
        self.project = nn.Linear(self.global_dim, 2*width)
        if self.groups:
            idx = torch.arange(n) * self.groups // n
            self.register_buffer("idx", idx)
            pool = F.one_hot(idx, self.groups).float().T
            self.register_buffer("pooling", pool / pool.sum(1, keepdim=True))
            self.local_pos = nn.Parameter(.3 * torch.randn(self.groups, width))
            self.local_context = nn.Linear(width + self.global_dim, width)
            self.local_prior = nn.Linear(width, 16)
            self.local_post = nn.Linear(2*width, 16)
            self.local_project = nn.Linear(8, width, bias=False)

    def forward(self, prefix, eps, future=None):
        c = self.context(prefix)
        q = None
        if future is not None:
            features = self.pool(self.future(future) + self.pos + c[:, None])
            q = self.posterior(torch.cat((c, features.mean(1)), -1))
        global_z, kl = gaussian(self.prior(c), eps[:, :self.global_dim], q)
        shift, scale = self.project(global_z).chunk(2, dim=-1)
        code = shift[:, None] + scale[:, None] * self.pos
        if self.groups:
            local_c = self.local_context(torch.cat((c, global_z), -1))
            local_c = F.gelu(local_c[:, None] + self.local_pos)
            q_local = None
            if future is not None:
                pooled = self.pooling @ features
                q_local = self.local_post(torch.cat((local_c, pooled), -1))
            noise = eps[:, self.global_dim:].reshape(len(prefix), self.groups, 8)
            local_z, local_kl = gaussian(self.local_prior(local_c), noise, q_local)
            code = code + self.local_project(local_z)[:, self.idx]
            if kl is not None:
                kl = kl + local_kl.sum(-1)
        # Charge shared codes once per block, with loss units matching token-mean CE.
        return code, None if kl is None else kl.mean() / self.n


class Trajectory(nn.Module):
    def __init__(self, hidden, horizon, width, depth, latent, layout="cvae"):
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

        self.layout = layout
        if layout in ("global", "hierarchical"):
            self.encoder = SharedLatent(hidden, width, self.n, layout == "hierarchical")
            self.noise = nn.Identity()
        elif layout not in ("cvae", "deterministic"):
            raise ValueError(layout)

    def draw(self, prefix, future=None, generator=None):
        if isinstance(self.encoder, SharedLatent):
            eps = torch.randn(len(prefix), self.encoder.dim, device=prefix.device, generator=generator)
            return self.encoder(prefix, eps, future)
        eps = torch.randn(len(prefix), self.n, self.latent, device=prefix.device, generator=generator)
        if self.layout == "deterministic":
            return eps.zero_(), prefix.new_zeros(())
        if future is None:
            return eps, None
        return self.posterior(future, eps)

    @torch.no_grad()
    def generate(self, prefix, weight, generator=None):
        """One head call, one frozen projection, all H token IDs. No reference needed."""
        prefix = prefix.float()
        z, _ = self.draw(prefix, generator=generator)
        return scores(self(prefix, z), weight).argmax(-1)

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
    # Preserve the original boolean interface for callers and old checkpoints.
    layout = ("cvae" if stochastic else "deterministic") if isinstance(stochastic, bool) else stochastic
    head = Trajectory(weight.size(1), a.horizon, a.width, a.depth, a.latent, layout).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr)
    for step in range(a.steps):
        x, future, y, _, _ = windows(split, a.batch, a.horizon, rng)
        x, future = x.to(device), future.to(device)
        z, kl = head.draw(x, future)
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


def group_repeats(pred):
    """Compare the same eight groups for every arm, excluding the fixed +1."""
    n = pred.size(-1)
    if n <= 8:
        return {}
    idx = torch.arange(n, device=pred.device) * 8 // n
    inside = idx[1:] == idx[:-1]
    equal = pred[:, :, 1:].eq(pred[:, :, :-1]).float()
    return dict(within=equal[:, :, inside].mean().item(),
                across=equal[:, :, ~inside].mean().item())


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
        if mode == "posterior":
            z, kl = head.draw(prefix, future[sl].to(device).repeat_interleave(draws, 0), gen)
            kls.append(float(kl) * len(prefix))
        elif mode in ("prior", "deterministic"):
            z, _ = head.draw(prefix, generator=gen)
        else:
            raise ValueError(mode)
        states = head(prefix, z)[:, 1:].flatten(0, 1)
        gold = labels[sl, 1:].repeat_interleave(draws, 0).flatten().to(device)
        for part, ids in zip(states.split(a.chunk), gold.split(a.chunk)):
            logits = scores(part, weight)
            probs.append(-F.cross_entropy(logits, ids, reduction="none"))
            tokens.append(logits.argmax(-1))
    shape = (len(x), draws, head.n)
    pred = torch.cat(tokens).view(shape).cpu()
    logp = torch.cat(probs).view(shape).cpu()
    stats = summarize(logp, pred, labels[:, 1:])
    stats["group_repeat"] = group_repeats(pred)
    if kls:
        stats["kl_per_position"] = sum(kls)/(len(x)*draws)
        stats["kl_per_block"] = stats["kl_per_position"] * head.n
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
    p.add_argument("--arms", nargs="+", choices=["deterministic", "cvae", "global", "hierarchical"],
                   default=["deterministic", "cvae"], help="cvae is the original local-noise baseline")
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

    for mode in a.arms:
        print("Training", mode, flush=True)
        head = fit(a, data["train"], w, mode)
        torch.save(head.state_dict(), root / (mode + ".pt"))
        for tag in (["prior", "posterior"] if mode != "deterministic" else [mode]):
            stats, generated = evaluate(a, head, batch, w, tag)
            label = f"{mode}_{tag}" if mode in ("global", "hierarchical") else tag
            report[label] = stats
            if tag != "posterior":
                generations[label] = generated
            print(f"{label:24} NLL {stats['nll']:.4f}   top1 {stats['hit']:.2%}   "
                  f"disagreement {stats['disagreement']:.2%}   adjacent {stats['adjacent_repeat']:.2%}   "
                  f"mode {stats['dominant_share']:.2%}", flush=True)
            rates = stats["group_repeat"]
            if tag != "posterior" and rates:
                print(f"  repeats inside groups {rates['within']:.2%}, "
                      f"at boundaries {rates['across']:.2%}", flush=True)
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
        cases = dict(generations)
        pairs = {}
        for name, blocks in generations.items():
            if name != "deterministic":
                shuffled = name.removesuffix("prior") + "shuffled"
                cases[shuffled] = permute_draws(blocks, a.seed+999)
                pairs[name] = shuffled
        cases["reference"] = batch[2][:, None]
        report["judge"] = {}
        for name, blocks in cases.items():
            losses = judge(model, data["valid"], batch, blocks, a.chunk)
            report["judge"][name] = dict(mean=losses.mean().item(), per_prefix=losses.tolist())
            print(f"Frozen LM NLL {name:15} {losses.mean().item():.4f}", flush=True)
            save()

        report["coordination"] = {}
        for name, shuffled in pairs.items():
            intact = torch.tensor(report["judge"][name]["per_prefix"])
            delta = torch.tensor(report["judge"][shuffled]["per_prefix"]) - intact
            mixed = cases[shuffled][:, :, 1:]
            repeat = mixed[:, :, 1:].eq(mixed[:, :, :-1]).float().mean().item()
            report["coordination"][name] = dict(delta=delta.mean().item(), wins=int((delta > 0).sum()),
                                                shuffled_adjacent_repeat=repeat)
            print(f"{name}: shuffled - intact {delta.mean():+.5f} nats, "
                  f"intact wins {int((delta > 0).sum())}/{len(delta)}, "
                  f"adjacent {report[name]['adjacent_repeat']:.2%} -> {repeat:.2%} shuffled", flush=True)
        save()


if __name__ == "__main__":
    main()
