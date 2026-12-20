"""Cross-noun attention transfers and directional response controls. See WRONG_BEAR.md."""
import argparse
import hashlib
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from .audit import REP_DEFAULT, check_cache, write_json
from .bears import build_template
from .intervene import dot, orthogonal, trace
from .replication import MODEL, REP_SENTENCES, REP_TEMPLATES, check_replication_cache

CONDITIONS = ("dont_think", "think", "avoid")
CONTRASTS = {
    "same": ("same_think", "clean"),
    "wrong_think_vs_clean": ("wrong_think", "clean"),
    "wrong_dont_vs_clean": ("wrong_dont", "clean"),
    "wrong_instruction": ("wrong_think", "wrong_dont"),
    "transfer": ("add_wrong_difference", "clean"),
    "stripped": ("stripped_think", "clean"),
    "removed_component": ("same_think", "stripped_think"),
    "neutral": ("neutral", "clean"),
}


def donors(n, count, seed):
    """One balanced wrong noun per recipient per sentence, no repeated pairs."""
    if not 0 < count < n:
        raise ValueError("Need fewer sentences than concepts")
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    return [np.roll(order, k)[order.argsort()] for k in rng.permutation(np.arange(1, n))[:count]]


def prompts(tok, names, sentence):
    def build(key, word):
        return build_template(tok, word, sentence, REP_TEMPLATES[key])
    base = build("baseline", "")
    rows = {k: [build(k, x) for x in names] for k in CONDITIONS}
    def body(row):
        ids, pos = row
        if not pos:
            raise ValueError("No copy positions")
        return ids[pos[0]:pos[-1]+2]
    if any(body(r) != body(base) for group in rows.values() for r in group):
        raise ValueError("Copy tokens differ")
    return base, rows


def patches(x, positive, other_pos, other_neg, neutral, axis):
    diff = positive - x
    return dict(same_think=diff, wrong_think=other_pos-x, wrong_dont=other_neg-x,
                stripped_think=diff-dot(diff, axis)*axis, neutral=neutral-x,
                add_wrong_difference=other_pos-other_neg)


def outcomes(model, clean, run, vocab, recipient, donor, chunk):
    """Compare X and Y against the same remaining N-2 nouns."""
    b, p, d = run["final"].shape
    values = []
    for start in range(0, b*p, chunk):
        sl = slice(start, start+chunk)
        def logits(t):
            return model.lm_head(t["final"].reshape(-1, d)[sl]).float().log_softmax(-1)
        a = logits(clean)
        z = a if run is clean else logits(run)
        answers = clean["answer"].reshape(-1, 1)[sl]
        values.append(torch.cat((z[:, vocab], -z.gather(1, answers),
                                 (z.argmax(-1, keepdim=True) == answers).float(),
                                 (a.exp()*(a-z)).sum(-1, keepdim=True)), 1))
    all_scores = torch.cat(values).reshape(b, p, -1)
    nouns, nll, acc, kl = all_scores.split((len(vocab), 1, 1, 1), -1)
    i = torch.arange(b, device=vocab.device)
    x, y = nouns[i, :, recipient], nouns[i, :, donor]
    rest = (nouns.sum(-1)-x-y)/(len(vocab)-2)
    return dict(x_logp=x, y_logp=y, x_margin=x-rest, y_margin=y-rest, y_minus_x=y-x,
                copy_nll=nll[..., 0], accuracy=acc[..., 0], kl=kl[..., 0])


def batches(n, batch):
    for start in range(0, n, batch):
        yield slice(start, min(n, start+batch))


def donor_run(model, rows, base, j, layer, vocab, pairing, batch, chunk):
    n = len(vocab)
    other = torch.as_tensor(pairing, device=model.device)
    neutral = trace(model, [base], layer)
    bank = {key: torch.cat([trace(model, rows[key][s], layer)["attention"]
                            for s in batches(n, batch)]) for key in ("think", "dont_think")}
    output = {}
    for s in batches(n, batch):
        group = rows["dont_think"][s]
        clean = trace(model, group, layer)
        x = torch.arange(s.start, s.stop, device=model.device)
        y = other[s]
        edits = patches(clean["attention"], bank["think"][s], bank["think"][y],
                        bank["dont_think"][y], neutral["attention"], j[layer, s, None, :])
        for arm, change in {"clean": None, **edits}.items():
            run = clean if change is None else trace(model, group, layer, "attention", change)
            metrics = outcomes(model, clean, run, vocab, x, y, chunk)
            metrics["norm"] = (run["attention"]-clean["attention"]).norm(dim=-1)
            for i, name in enumerate(("next", "later")):
                z = F.normalize(run[name]-neutral[name], dim=-1)
                for label, ids in (("x", x), ("y", y)):
                    metrics[f"{label}_cos{i+1}"] = dot(z, j[layer+i, ids, None, :]).squeeze(-1)
            for k, v in metrics.items():
                output.setdefault(arm+"__"+k, []).append(v)
    return {k: torch.cat(v).cpu().numpy() for k, v in output.items()}


def axis_pairs(j, layer, count, seed):
    """Random pairs preserve the cosine of each true pair across consecutive layers."""
    u, v = j[layer-1], j[layer]
    yield "named", u, v
    # A fixed wrong direction across sentences preserves coherent per-concept slopes.
    perm = torch.as_tensor(donors(len(u), 1, seed+37)[0], device=u.device)
    yield "other", u[perm], v[perm]
    rng = torch.Generator().manual_seed(seed+layer)
    cosine = dot(u, v).clamp(-1, 1)
    for i in range(count):
        a, b = torch.randn(2, *u.shape, generator=rng).to(u.device)
        a = F.normalize(a, dim=-1)
        b = F.normalize(b-dot(a, b)*a, dim=-1)
        yield f"random{i}", a, a*cosine + b*(1-cosine.square()).sqrt()


def response(run, clean, axis):
    changes = {k: dot(run[k]-clean[k], axis).squeeze(-1)
               for k in ("residual", "next", "attention", "mlp")}
    return dict(carry=changes["residual"], update=changes["next"]-changes["residual"],
                attention=changes["attention"], mlp=changes["mlp"],
                modules=changes["attention"]+changes["mlp"],
                norm=run["actual"].norm(dim=-1))


def slope_run(model, rows, base, j, layer, batch, count, seed, si):
    """Replay the signed named reflection dose on each axis, including random controls."""
    neutral = trace(model, [base], layer)["residual"]
    axes = list(axis_pairs(j, layer, count, seed))
    rng = torch.Generator().manual_seed(seed+1000*si+layer)
    n = len(rows["think"])
    signs = torch.randint(2, (n, 1, j.size(-1)), generator=rng).float().to(j.device)*2-1
    output = {}
    for condition in CONDITIONS:
        for s in batches(n, batch):
            group = rows[condition][s]
            clean = trace(model, group, layer)
            dose = -2 * dot(clean["residual"]-neutral, j[layer-1, s, None, :])
            for label, u, v in axes:
                source, dest = u[s, None, :], v[s, None, :]
                delta = dose * source
                sham = orthogonal(delta, source, signs[s])
                for key, patch in (("edit", delta), ("sham", sham)):
                    run = trace(model, group, layer, "residual", patch)
                    for m, z in response(run, clean, dest).items():
                        tag = f"L{layer}__{condition}__{label}__{key}__{m}"
                        output.setdefault(tag, []).append(z)
    return {k: torch.cat(v).cpu().numpy() for k, v in output.items()}


def summarize_donors(data, seed):
    # Input values have shape [sentence, recipient], averaged over copy tokens.
    n = len(next(iter(data.values()))[0])
    idx = np.random.default_rng(seed).integers(n, size=(5000, n))
    out = {}
    for name, (left, right) in CONTRASTS.items():
        out[name] = {}
        for key in data:
            arm, metric = key.split("__")
            if arm != left:
                continue
            diff = data[key] - data[right+"__"+metric]
            x = diff.mean(0)
            out[name][metric] = dict(mean=float(x.mean()), by_recipient=x.tolist(),
                                     by_sentence=diff.mean(1).tolist(),
                                     ci=np.quantile(x[idx].mean(1), [.025, .975]).tolist())
    return dict(contrasts=out, means={k: float(v.mean()) for k, v in data.items()})


def fit(x, y):
    a, b = x-x.mean(), y-y.mean()
    xx, yy = float(a@a), float(b@b)
    return dict(slope=float(a@b)/xx if xx else None,
                r=float(a@b)/(xx*yy)**.5 if xx and yy else None,
                opposing=int((x*y < 0).sum()))


def summarize_slopes(data):
    out = {}
    for key in sorted(data):
        if not key.endswith("__edit__carry"):
            continue
        group, axis = key.removesuffix("__edit__carry").rsplit("__", 1)
        prefix = group+"__"+axis+"__"
        def avg(kind, metric):
            return data[prefix+kind+"__"+metric].mean(0)
        def diff(metric):
            return avg("edit", metric)-avg("sham", metric)
        x = diff("carry")
        table = {k: fit(x, diff(k)) for k in ("update", "modules", "attention", "mlp")}
        table["unadjusted"] = fit(avg("edit", "carry"), avg("edit", "update"))
        table["carry_sd"] = float(x.std())
        table["edit_norm"] = float(avg("edit", "norm").mean())
        table["sham_norm"] = float(avg("sham", "norm").mean())
        table["by_concept"] = {k: diff(k).tolist() for k in ("carry", "update", "modules")}
        out.setdefault(group, {})[axis] = table
    return out


def show(result):
    if "donors" in result:
        print("Attention contrasts | X recipient, Y wrong noun | nats except accuracy")
        keys = ("x_logp", "y_logp", "x_margin", "y_margin", "y_minus_x", "copy_nll", "accuracy")
        print(" "*23 + "".join(f"{k:>11}" for k in keys))
        for name, stats in result["donors"]["contrasts"].items():
            print(f"{name:23}" + "".join(f"{stats[k]['mean']:+11.5f}" for k in keys))
    if "slopes" in result:
        print("Update on carry | named slope, r, direct module sum slope, other noun slope, random slopes")
        for name, group in result["slopes"].items():
            t = group["named"]
            values = [t["update"]["slope"], t["update"]["r"], t["modules"]["slope"],
                      group["other"]["update"]["slope"]]
            values.extend(g["update"]["slope"] for k, g in group.items() if k.startswith("random"))
            print(f"{name:20}" + "".join("       n/a" if v is None else f"{v:+10.4f}" for v in values))


@torch.inference_mode()
def collect(model, tok, cache, j, meta, folder):
    names = cache["concepts"]
    vocab = torch.tensor(cache["token_ids"], device=model.device)
    result = dict(metadata=meta)
    for stage in ("donors", "slopes"):
        if meta["mode"] not in ("both", stage):
            continue
        tables = []
        for i, sentence in enumerate(meta["sentences"]):
            base, rows = prompts(tok, names, sentence)
            if stage == "donors":
                values = donor_run(model, rows, base, j, meta["layer"], vocab,
                                   meta["pairings"][i], meta["batch"], meta["chunk"])
            else:
                values = {}
                for layer in meta["layers"]:
                    values.update(slope_run(model, rows, base, j, layer, meta["batch"],
                                            meta["random_axes"], meta["seed"], i))
            if not all(np.isfinite(x).all() for x in values.values()):
                raise ValueError(f"Nonfinite result at {stage} sentence {i}")
            np.savez_compressed(folder / f"{stage}_{i:02}.npz", **values)
            tables.append({k: v.mean(1, dtype=float) for k, v in values.items()})
            print(f"{stage} {i+1}/{len(meta['sentences'])} saved", flush=True)
        data = {k: np.stack([t[k] for t in tables]) for k in tables[0]}
        result[stage] = summarize_donors(data, meta["seed"]) if stage == "donors" else summarize_slopes(data)
        write_json(folder / "wrong_bear.json", result)
        show({stage: result[stage]})
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["donors", "slopes", "both"], default="both")
    ap.add_argument("--layer", type=int, default=20, help="Donor patch is in the following block")
    ap.add_argument("--layers", type=int, nargs="+", default=[16, 20, 22], help="Slope source layers")
    ap.add_argument("--random-axes", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--sentences", type=int, default=len(REP_SENTENCES))
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--cache", type=Path, default=REP_DEFAULT)
    ap.add_argument("--out", type=Path, default=Path("runs"))
    args = ap.parse_args(argv)
    if min(args.batch, args.chunk, args.random_axes, args.sentences) < 1 or args.seed < 0:
        ap.error("Use positive sizes and a nonnegative seed")
    if args.sentences > len(REP_SENTENCES) or len(set(args.layers)) != len(args.layers):
        ap.error("Check sentence count and duplicate layers")
    if not args.cache.is_file():
        ap.error("Missing replication cache. Run uv run python -m whitebears.jlens --set replication")
    if not args.cpu and not torch.cuda.is_available():
        ap.error("CUDA unavailable. Use --cpu only if intentional")
    import transformers
    device = "cpu" if args.cpu else "cuda"
    cache = torch.load(args.cache, map_location="cpu", weights_only=True)
    check_replication_cache(cache)
    layers = [] if args.mode == "donors" else args.layers
    requested = layers + ([] if args.mode == "slopes" else [args.layer])
    if min(requested) < 1 or max(requested)+2 > len(cache["vectors"]):
        ap.error("Every source layer needs two downstream blocks")
    options = dict(revision=cache["revision"]) if cache.get("revision") else {}
    tok = transformers.AutoTokenizer.from_pretrained(MODEL, **options)
    dtype = torch.float32 if args.cpu else torch.bfloat16
    options["dtype" if int(transformers.__version__.split(".")[0]) >= 5
            else "torch_dtype"] = dtype
    model = transformers.AutoModelForCausalLM.from_pretrained(MODEL, **options).eval().to(device)
    _, j, _, agreement = check_cache(cache, tok, model)
    folder = args.out / f"wrong_bear_{time.time_ns()}"
    folder.mkdir(parents=True)
    (folder / ".gitignore").write_text("*.npz\n", encoding="utf-8")
    pairs = donors(len(cache["concepts"]), args.sentences, args.seed)
    meta = dict(model=MODEL, revision=getattr(model.config, "_commit_hash", None),
                cache_sha256=hashlib.sha256(args.cache.read_bytes()).hexdigest(),
                code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                concepts=cache["concepts"], sentences=REP_SENTENCES[:args.sentences],
                templates={k: REP_TEMPLATES[k] for k in (*CONDITIONS, "baseline")},
                mode=args.mode, layer=args.layer, layers=layers, batch=args.batch, chunk=args.chunk,
                seed=args.seed, random_axes=args.random_axes, pairings=[p.tolist() for p in pairs],
                other_axis=donors(len(cache["concepts"]), 1, args.seed+37)[0].tolist(),
                dtype=str(model.dtype), device=device, torch=str(torch.__version__),
                gpu=None if args.cpu else torch.cuda.get_device_name(), transformers=transformers.__version__,
                cache_final_cos_min=agreement)
    write_json(folder / "manifest.json", meta)
    print(f"Writing {folder} | {model.dtype} | {meta['gpu'] or device}", flush=True)
    collect(model, tok, cache, j, meta, folder)
    print("Share", folder / "wrong_bear.json")


if __name__ == "__main__":
    main()
