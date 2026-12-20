"""Bidirectional attention edits from held-out nouns and sentences. See DOSE.md."""
import argparse
import hashlib
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from .audit import REP_DEFAULT, check_cache, write_json
from .intervene import dot, trace
from .replication import MODEL, REP_SENTENCES, REP_TEMPLATES, check_replication_cache
from .wrong_bear import batches, prompts

RECIPIENTS = ("dont_think", "think")
DOSES = (-1., -.5, .5, 1.)
FAMILIES = ("same", "pooled", "cross", "fold", "stripped")


def groups(n, seed):
    if n < 6 or n % 2:
        raise ValueError("Need two equal groups of at least three nouns")
    return np.random.default_rng(seed).permutation(n) % 2


def matched(direction, reference):
    size = reference.norm(dim=-1, keepdim=True)
    if ((direction.norm(dim=-1, keepdim=True) < 1e-12) & (size > 0)).any():
        raise ValueError("Degenerate control direction. Try another seed.")
    return F.normalize(direction, dim=-1) * size


def directions(bank, si, fold, axis, seed, controls):
    """bank[s] has shape [noun, copy position, hidden]. Exclude before reducing."""
    current = bank[si]
    n, p, d = current.shape
    if len(bank) < 2:
        raise ValueError("Cross-sentence estimation requires two or more sentences")
    # First average each donor sentence independently to avoid length weighting.
    other = torch.stack([v.mean(1) for i, v in enumerate(bank) if i != si]).mean(0)
    result = {}
    rng = torch.Generator().manual_seed(seed)
    indices = torch.arange(n)
    for name, mask in (("cross", indices[:, None] != indices),
                       ("fold", fold[:, None] != fold)):
        ids = torch.stack([indices[row] for row in mask])
        if name == "cross":
            result["same"] = torch.stack([current[row].mean(0) for row in ids])
            result["pooled"] = result["same"].mean(1, keepdim=True)
        # All members of a fold get identical edit and control vectors.
        group = indices if name == "cross" else fold
        unique_ids = ids if name == "cross" else torch.stack(
            [ids[torch.where(fold == i)[0][0]] for i in (0, 1)])
        donors = other[unique_ids]
        g = donors.mean(1, keepdim=True)
        result[name] = g[group]
        if name == "cross":
            result["stripped"] = g - dot(g, axis[:, None]) * axis[:, None]
        for k in range(controls):
            # Pair sign reversals within each donor set. Odd sets differ by one.
            signs = torch.arange(donors.size(1)) % 2 * 2 - 1
            order = torch.rand(donors.shape[:2], generator=rng).argsort(1)
            polarity = torch.randint(2, (len(g), 1), generator=rng)*2-1
            signed = (donors * (signs[order]*polarity)[..., None]).mean(1, keepdim=True)
            noise = torch.randn(g.shape, generator=rng)
            result[f"{name}_sign{k}"] = matched(signed, g)[group]
            result[f"{name}_random{k}"] = matched(noise, g)[group]
    return {key: v.expand(n, p, d) for key, v in result.items()}


def collect_bank(model, tok, names, sentences, layer, batch):
    bank = []
    for i, sentence in enumerate(sentences):
        _, rows = prompts(tok, names, sentence)
        def attention(key):
            return torch.cat([trace(model, rows[key][s], layer)["attention"].cpu()
                              for s in batches(len(names), batch)])
        bank.append(attention("think") - attention("dont_think"))
        print(f"Donors {i+1}/{len(sentences)}", flush=True)
    return bank


def outputs(model, run, clean, neutral, axes, vocab, ids, fold, chunk):
    b, p, d = run["final"].shape
    parts = []
    for start in range(0, b*p, chunk):
        sl = slice(start, start+chunk)
        def lp(r):
            return model.lm_head(r["final"].reshape(-1, d)[sl]).float().log_softmax(-1)
        z = lp(run)
        a = z if run is clean else lp(clean)
        ans = clean["answer"].reshape(-1, 1)[sl]
        parts.append(torch.cat((z[:, vocab], -z.gather(1, ans),
                                (z.argmax(-1, keepdim=True) == ans).float(),
                                (a.exp()*(a-z)).sum(-1, keepdim=True)), 1))
    nouns, nll, accuracy, kl = torch.cat(parts).view(b, p, -1).split((len(vocab), 1, 1, 1), -1)
    target = nouns[torch.arange(b, device=ids.device), :, ids]
    peers = (fold[ids, None] == fold[None, :]) & (ids[:, None] != torch.arange(len(fold), device=ids.device))
    heldout = (nouns*peers[:, None]).sum(-1) / peers.sum(-1, keepdim=True)
    edit = run["attention"] - clean["attention"]
    values = dict(logp=target, margin=target-(nouns.sum(-1)-target)/(len(vocab)-1),
                  peer_margin=target-heldout, nll=nll[..., 0], accuracy=accuracy[..., 0],
                  kl=kl[..., 0], norm=edit.norm(dim=-1), projection=dot(edit, axes[0]).squeeze(-1))
    for i, site in enumerate(("next", "later")):
        rel = F.normalize(run[site]-neutral[site], dim=-1)
        values[f"cos{i+1}"] = dot(rel, axes[i]).squeeze(-1)
    return values


def sentence_run(model, tok, meta, bank, si, j, vocab, fold):
    layer = meta["layer"]
    base, rows = prompts(tok, meta["concepts"], meta["sentences"][si])
    neutral = trace(model, [base], layer)
    vectors = directions(bank, si, fold, j[layer].cpu(), meta["seed"]+101, meta["controls"])
    data = {}
    gpu_fold = fold.to(model.device)
    for condition in RECIPIENTS:
        for s in batches(len(vocab), meta["batch"]):
            group = rows[condition][s]
            clean = trace(model, group, layer)
            ids = torch.arange(s.start, s.stop, device=model.device)
            axes = j[layer:layer+2, s, None, :]
            def save(tag, run):
                scores = outputs(model, run, clean, neutral, axes, vocab, ids, gpu_fold, meta["chunk"])
                for metric, x in scores.items():
                    data.setdefault(f"{condition}/{tag}/{metric}", []).append(x)
            save("clean", clean)
            for name, vector in vectors.items():
                delta = vector[s].to(model.device)
                for alpha in DOSES if name in FAMILIES else (-1., 1.):
                    save(f"{name}/{alpha:+g}", trace(model, group, layer, "attention", alpha*delta))
    out = {key: torch.cat(v).cpu().numpy() for key, v in data.items()}
    if not all(np.isfinite(v).all() for v in out.values()):
        raise ValueError(f"Nonfinite result for sentence {si}")
    return out


def summarize(tables, seed, controls):
    data = {key: np.stack([t[key] for t in tables]) for key in tables[0]}
    n = next(iter(data.values())).shape[1]
    idx = np.random.default_rng(seed).integers(n, size=(5000, n))
    def stats(x):
        v = x.mean(0)
        return dict(mean=float(v.mean()), ci=np.quantile(v[idx].mean(1), [.025, .975]).tolist(),
                    by_noun=v.tolist(), by_sentence=x.mean(1).tolist())
    result = {}
    for condition in RECIPIENTS:
        prefix = condition+"/clean/"
        clean = {k[len(prefix):]: v for k, v in data.items() if k.startswith(prefix)}
        def change(name, a, m):
            return data[f"{condition}/{name}/{a:+g}/{m}"] - clean[m]
        def control(name, kind, a, m):
            return np.mean([change(f"{name}_{kind}{k}", a, m) for k in range(controls)], 0)
        summary = dict(clean={m: float(x.mean()) for m, x in clean.items()}, curves={}, contrasts={})
        for name in FAMILIES:
            curve = {f"{a:+g}": {m: stats(change(name, a, m)) for m in clean} for a in DOSES}
            summary["curves"][name] = curve
            if name in ("cross", "fold"):
                for kind in ("sign", "random"):
                    for a in (-1., 1.):
                        summary["contrasts"][f"{name}_minus_{kind}/{a:+g}"] = {
                            m: stats(change(name, a, m)-control(name, kind, a, m)) for m in clean}
        for a in (-1., 1.):
            summary["contrasts"][f"cross_minus_stripped/{a:+g}"] = {
                m: stats(change("cross", a, m)-change("stripped", a, m)) for m in clean}
        result[condition] = summary
    return result


def show(result):
    for condition, row in result.items():
        print(f"\n{condition} | noun margin change vs clean (nats)")
        print("vector          -1      -0.5         0      +0.5        +1")
        for name, curve in row["curves"].items():
            vals = [curve[f"{a:+g}"]["margin"]["mean"] if a else 0 for a in (-1, -.5, 0, .5, 1)]
            print(f"{name:10}" + "".join(f"{x:+10.4f}" for x in vals))
        endpoint = "+1" if condition == "dont_think" else "-1"
        for name in ("cross", "stripped"):
            v = row["curves"][name][endpoint]
            print(f"{name} {endpoint} J-axis edit {v['projection']['mean']:+.5f}, "
                  f"cosine change {v['cos1']['mean']:+.5f}, {v['cos2']['mean']:+.5f}, "
                  f"logp change {v['logp']['mean']:+.5f}")
        for name, metric in (("cross", "margin"), ("fold", "peer_margin")):
            v = row["curves"][name][endpoint]
            effect = v[metric]
            lo, hi = effect["ci"]
            comparisons = [row["contrasts"][f"{name}_minus_{k}/{endpoint}"][metric]["mean"]
                           for k in ("sign", "random")]
            print(f"{name} {endpoint} {metric} {effect['mean']:+.4f} [{lo:+.4f}, {hi:+.4f}] "
                  f"vs sign {comparisons[0]:+.4f}, vs random {comparisons[1]:+.4f}, "
                  f"copy NLL change {v['nll']['mean']:+.5f}, KL {v['kl']['mean']:.5f}")


@torch.inference_mode()
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--layer", type=int, default=20, help="Patch the next block's attention output")
    ap.add_argument("--controls", type=int, default=2, help="Draws per control type")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--sentences", type=int, default=len(REP_SENTENCES))
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--cache", type=Path, default=REP_DEFAULT)
    ap.add_argument("--out", type=Path, default=Path("runs"))
    args = ap.parse_args(argv)
    if min(args.batch, args.chunk, args.controls) < 1 or args.seed < 0:
        ap.error("Use positive sizes and a nonnegative seed")
    if not 2 <= args.sentences <= len(REP_SENTENCES):
        ap.error("Use 2 to 8 sentences for cross-sentence estimation")
    if not args.cache.is_file():
        ap.error("Missing replication cache. Run uv run python -m whitebears.jlens --set replication")
    if not args.cpu and not torch.cuda.is_available():
        ap.error("CUDA unavailable. Use --cpu only if intentional")
    import transformers
    device = "cpu" if args.cpu else "cuda"
    cache = torch.load(args.cache, map_location="cpu", weights_only=True)
    check_replication_cache(cache)
    if not 1 <= args.layer <= len(cache["vectors"])-2:
        ap.error("Need two downstream blocks")
    options = dict(revision=cache["revision"]) if cache.get("revision") else {}
    tok = transformers.AutoTokenizer.from_pretrained(MODEL, **options)
    dtype = torch.float32 if args.cpu else torch.bfloat16
    options["dtype" if int(transformers.__version__.split(".")[0]) >= 5
            else "torch_dtype"] = dtype
    model = transformers.AutoModelForCausalLM.from_pretrained(MODEL, **options).eval().to(device)
    _, j, _, agreement = check_cache(cache, tok, model)
    folder = args.out / f"dose_{time.time_ns()}"
    folder.mkdir(parents=True)
    (folder / ".gitignore").write_text("*.npz\n", encoding="utf-8")
    fold = torch.tensor(groups(len(cache["concepts"]), args.seed))
    vocab = torch.tensor(cache["token_ids"], device=device)
    meta = dict(model=MODEL, revision=getattr(model.config, "_commit_hash", None),
                cache_sha256=hashlib.sha256(args.cache.read_bytes()).hexdigest(),
                code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                concepts=cache["concepts"], sentences=REP_SENTENCES[:args.sentences],
                templates={k: REP_TEMPLATES[k] for k in (*RECIPIENTS, "baseline")},
                layer=args.layer, batch=args.batch, chunk=args.chunk, seed=args.seed,
                controls=args.controls, folds=fold.tolist(), doses=[-1., -.5, 0., .5, 1.],
                dtype=str(model.dtype), device=device, torch=str(torch.__version__),
                gpu=None if args.cpu else torch.cuda.get_device_name(), transformers=transformers.__version__,
                cache_final_cos_min=agreement)
    write_json(folder / "manifest.json", meta)
    print(f"Writing {folder} | {model.dtype} | {meta['gpu'] or device}", flush=True)
    bank = collect_bank(model, tok, meta["concepts"], meta["sentences"], args.layer, args.batch)
    tables = []
    for i in range(args.sentences):
        arrays = sentence_run(model, tok, meta, bank, i, j, vocab, fold)
        np.savez_compressed(folder / f"s{i:02}.npz", **arrays)
        tables.append({k: v.mean(1, dtype=float) for k, v in arrays.items()})
        print(f"Recipients {i+1}/{args.sentences} saved", flush=True)
    results = summarize(tables, args.seed, args.controls)
    write_json(folder / "dose.json", dict(metadata=meta, results=results))
    show(results)
    print("Share", folder / "dose.json")


if __name__ == "__main__":
    main()
