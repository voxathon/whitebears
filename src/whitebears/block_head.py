"""One-pass future-token heads on a frozen causal LM. See BLOCK_HEAD.md."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import torch
from torch import nn
import torch.nn.functional as F


@torch.no_grad()
def extract(model, ids, block):
    """Independent segments. Keep final normalized states, never future features."""
    full = ids[:len(ids) // block * block].view(-1, block)
    if not len(full):
        raise ValueError("Need at least one complete segment per split")
    features = []
    for batch in full.split(4):
        out = model.base_model(input_ids=batch.to(model.device), use_cache=False)
        features.append(out.last_hidden_state.cpu())
    return torch.cat(features), full


def cache(args, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if args.text:
        train = args.text.read_text(encoding="utf-8")
        if args.valid:
            valid = args.valid.read_text(encoding="utf-8")
        else:
            cut = len(train) * 9 // 10
            train, valid = train[:cut], train[cut:]
    else:
        from datasets import load_dataset
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
        train, valid = ("\n".join(ds[k]["text"]) for k in ("train", "validation"))

    tok = AutoTokenizer.from_pretrained(args.model)
    dtype = torch.float32
    if device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype)
    model.eval().requires_grad_(False).to(device)
    lm = model.get_output_embeddings()
    if not isinstance(lm, nn.Linear) or lm.bias is not None:
        raise ValueError("Expected a bias-free linear LM head (Qwen2.5 or SmolLM2)")
    data = {"weight": lm.weight.detach().cpu(), "model": args.model,
            "revision": getattr(model.config, "_commit_hash", None)}
    for name, text, limit in (("train", train, args.tokens), ("valid", valid, args.eval_tokens)):
        ids = tok(text, add_special_tokens=False, truncation=True, max_length=limit)["input_ids"]
        print(f"Caching {name}: {len(ids)} tokens", flush=True)
        data[name] = extract(model, torch.tensor(ids), args.segment)
    return data


ARMS = ("independent", "diagonal", "causal", "full")


class Separate(nn.Module):
    """A separate residual MLP per offset, sharing only input/output projections."""
    def __init__(self, n, width, depth):
        super().__init__()
        rank = max(1, round(6 * depth * width / n))
        self.down = nn.Parameter(torch.randn(n, width, rank) / math.sqrt(width))
        self.up = nn.Parameter(torch.randn(n, rank, width) / math.sqrt(rank))

    def forward(self, x):
        y = torch.bmm(x.transpose(0, 1), self.down)
        return x + torch.bmm(F.gelu(y), self.up).transpose(0, 1)


class Head(nn.Module):
    """Read one prefix state. Row 0 always uses the original next-token readout."""
    def __init__(self, hidden, horizon, width, depth, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        n = horizon - 1
        self.read = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, width))
        self.pos = nn.Parameter(torch.randn(n, width) * .3)
        self.write = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, hidden))
        self.keep = nn.Parameter(torch.full((n, 1), .3))
        self.arm = arm
        if arm == "independent":
            self.core = Separate(n, width, depth)
        else:
            self.core = nn.ModuleList([
                nn.TransformerEncoderLayer(width, 4, 4 * width, dropout=0.,
                                           activation="gelu", batch_first=True, norm_first=True)
                for _ in range(depth)
            ])
            masks = {"full": torch.zeros(n, n, dtype=torch.bool),
                     "causal": torch.ones(n, n, dtype=torch.bool).triu(1),
                     "diagonal": ~torch.eye(n, dtype=torch.bool)}
            self.register_buffer("mask", masks[arm], persistent=False)

    def forward(self, prefix):
        x = self.read(prefix)[:, None] + self.pos
        if self.arm == "independent":
            x = self.core(x)
        else:
            for layer in self.core:
                x = layer(x, src_mask=self.mask)
        scale = prefix.square().mean(-1, keepdim=True).sqrt()[:, None]
        other = self.write(x) * scale + self.keep * prefix[:, None]
        return torch.cat((prefix[:, None], other), dim=1)


def windows(split, horizon, count, rng):
    states, tokens = split
    n, length = tokens.shape
    row = torch.randint(n, (count,), generator=rng)
    t = torch.randint(length - horizon, (count,), generator=rng)
    future = t[:, None] + torch.arange(1, horizon + 1)
    return states[row, t].float(), tokens[row[:, None], future]


def scores(states, weight):
    return F.linear(states.to(weight.dtype), weight).float()


@torch.no_grad()
def evaluate(head, batch, weight):
    x, y = batch
    losses, correct, guesses_all = [], [], []
    if head is not None:
        head.eval()
    for h, targets in zip(x.split(8), y.split(8)):
        h = h.to(weight.device)
        # Repeating the current LM prediction costs one projection per example.
        if head is None:
            logits = scores(h, weight)[:, None].expand(-1, y.size(1), -1)
            lp = F.log_softmax(logits[:, 0], -1)
            loss = -lp.gather(1, targets.to(weight.device))
            pred = logits[:, 0].argmax(-1)[:, None].expand_as(targets)
        else:
            z = head(h).flatten(0, 1)
            chunks, guesses = [], []
            for part, gold in zip(z.split(64), targets.flatten().split(64)):
                logits = scores(part, weight)
                chunks.append(F.cross_entropy(logits, gold.to(weight.device), reduction="none"))
                guesses.append(logits.argmax(-1))
            loss = torch.cat(chunks).view_as(targets)
            pred = torch.cat(guesses).view_as(targets)
        losses.append(loss.cpu())
        correct.append(pred.cpu().eq(targets))
        guesses_all.append(pred.cpu()[:, 1:])
    nll = torch.cat(losses)
    hit = torch.cat(correct).float()
    guesses = torch.cat(guesses_all)
    mode = guesses.flatten().mode().values.item()
    return dict(mode_id=mode, mode_share=guesses.eq(mode).float().mean().item(),
                constant_blocks=guesses.eq(guesses[:, :1]).all(1).sum().item(),
                mean_nll=nll[:, 1:].mean().item(), mean_hit=hit[:, 1:].mean().item(),
                nll=nll.mean(0).tolist(), hit=hit.mean(0).tolist(),
                exact_prefix=hit.cumprod(1).sum(1).mean().item())


def fit(args, arm, data, weight, seed):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    model = Head(weight.size(1), args.horizon, args.width, args.depth, arm).to(weight.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    for step in range(args.steps):
        x, y = windows(data["train"], args.horizon, args.batch, rng)
        # Select after attention so unsupervised rows can still communicate.
        offsets = torch.rand(args.batch, args.horizon - 1, generator=rng)
        j = offsets.topk(args.sample, dim=1).indices + 1
        rows = torch.arange(args.batch)[:, None]
        z = model(x.to(weight.device))[rows, j].flatten(0, 1)
        gold = y[rows, j].flatten().to(weight.device)
        opt.zero_grad(set_to_none=True)
        for start in range(0, gold.numel(), 64):
            part, target = z[start:start + 64], gold[start:start + 64]
            loss = F.cross_entropy(scores(part, weight), target, reduction="sum")
            (loss / gold.numel()).backward(retain_graph=start + 64 < gold.numel())
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
    return model


def unigram(train_ids, targets, vocab):
    counts = torch.bincount(train_ids.flatten(), minlength=vocab).float() + 0.05
    loss = -(counts / counts.sum()).log()
    return dict(mean_nll=loss[targets[:, 1:]].mean().item(),
                mean_hit=(targets[:, 1:] == counts.argmax()).float().mean().item())


def prefix_gains(result):
    """NLL penalty for replacing the true prefix with a mismatched one."""
    n = len(result["nll"])
    gains = {}
    for lo, hi in ((2, 4), (5, 16), (17, n)):
        hi = min(hi, n)
        if lo <= hi:
            delta = [result["shuffled"][i] - result["nll"][i] for i in range(lo - 1, hi)]
            gains[f"{lo}-{hi}"] = sum(delta) / len(delta)
    return gains


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--text", type=Path)
    p.add_argument("--valid", type=Path)
    p.add_argument("--cache", type=Path, help="Reuse an existing state cache or create one")
    p.add_argument("--out", type=Path)
    p.add_argument("--tokens", type=int, default=32768)
    p.add_argument("--eval-tokens", type=int, default=8192)
    p.add_argument("--segment", type=int, default=512)
    p.add_argument("--horizon", type=int, default=64)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--sample", type=int, default=4, help="Supervised offsets per prefix per step")
    p.add_argument("--lr", type=float, default=.003)
    p.add_argument("--examples", type=int, default=256)
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    p.add_argument("--device", choices=["cpu", "cuda"],
                   default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    if not (1 <= a.sample < a.horizon and a.width % 4 == 0 and
            min(a.width, a.depth, a.batch, a.steps, a.examples - 1) > 0):
        p.error("Require 1 <= sample < horizon, width divisible by 4 and >=2 examples")
    if a.valid and not a.text:
        p.error("--valid requires --text")
    if a.cache and a.cache.exists():
        if a.text:
            p.error("Existing --cache supplies both datasets. Omit --text or choose a new cache.")
        data = torch.load(a.cache, map_location="cpu", weights_only=True)
    else:
        data = cache(a, a.device)
        if a.cache:
            a.cache.parent.mkdir(parents=True, exist_ok=True)
            with a.cache.open("xb") as file:
                torch.save(data, file)
    if min(data[key][1].size(1) for key in ("train", "valid")) <= a.horizon:
        p.error("Segment length must exceed horizon")
    if data["model"] != a.model:
        print(f"Using cached model {data['model']} (ignoring --model {a.model})")
    root = a.out or Path("runs") / f"block_head_{time.time_ns()}"
    root.mkdir(parents=True, exist_ok=False)
    (root / ".gitignore").write_text("*.pt\n")
    weight = data["weight"].to(a.device)
    test = windows(data["valid"], a.horizon, a.examples, torch.Generator().manual_seed(42))
    train_ids = data["train"][1]
    summary = dict(args={**vars(a), "model": data["model"]}, model=data["model"], revision=data["revision"],
                   dtype=str(weight.dtype), torch_version=torch.__version__,
                   source={k: dict(shape=list(data[k][1].shape),
                                   sha256=hashlib.sha256(data[k][1].numpy().tobytes()).hexdigest())
                           for k in ("train", "valid")})
    print(f"Model {data['model']} | {root} | offsets 2..{a.horizon}", flush=True)
    print("arm/seed              NLL       hit    shuffled NLL    prefix gain (nats) by offset", flush=True)

    def report(label, result):
        summary[label] = result
        line = f"{label:18} {result['mean_nll']:8.4f} {result['mean_hit']:8.2%}"
        if "shuffled" in result:
            gains = prefix_gains(result)
            result["prefix_gain"] = gains
            line += f" {result['shuffled_nll']:12.4f}    "
            line += " ".join(f"{k}={v:+.4f}" for k, v in gains.items())
        print(line, flush=True)
        (root / "results.json").write_text(json.dumps(summary, default=str, indent=2))

    report("unigram", unigram(train_ids, test[1], weight.size(0)))
    report("repeat", evaluate(None, test, weight))
    for seed in a.seeds:
        for arm in a.arms:
            label = f"{arm}_{seed}"
            head = fit(a, arm, data, weight, seed)
            result = evaluate(head, test, weight)
            wrong = evaluate(head, (test[0].roll(1, 0), test[1]), weight)
            result.update(shuffled_nll=wrong["mean_nll"], shuffled=wrong["nll"],
                          parameters=sum(v.numel() for v in head.parameters()))
            torch.save(head.state_dict(), root / f"{label}.pt")
            report(label, result)


if __name__ == "__main__":
    main()
