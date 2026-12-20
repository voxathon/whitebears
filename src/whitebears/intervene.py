"""Paired Qwen2 interventions at the L20 -> L21 rebound. See INTERVENTIONS.md."""
import argparse
from contextlib import ExitStack
import hashlib
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from .audit import REP_DEFAULT, check_cache, states, write_json
from .bears import build_template
from .replication import MODEL, REP_SENTENCES, REP_TEMPLATES, check_replication_cache

EDITS = ("erase", "reflect", "think_projection", "think_attention", "think_mlp")


def dot(a, b):
    return (a * b).sum(-1, keepdim=True)


def projection_delta(x, neutral, donor, unit, edit):
    """Edit only the named axis of the position-aligned, neutral-relative residual."""
    if edit == "think_projection":
        return dot(donor - x, unit) * unit
    return {"erase": -1, "reflect": -2}[edit] * dot(x - neutral, unit) * unit


def orthogonal(delta, unit, noise):
    # Preserve the coordinate scale profile to reduce bf16 rounding differences.
    v = noise * delta.abs()
    v = v - dot(v, unit) * unit
    return F.normalize(v, dim=-1) * delta.norm(dim=-1, keepdim=True)


def site_for(edit):
    return {"think_attention": "attention", "think_mlp": "mlp"}.get(edit, "residual")


def trace(model, rows, layer, site=None, delta=None):
    """Hook decoder outputs, never inputs to the next RMSNorm. layer is one-based."""
    blocks = model.model.layers
    if not 1 <= layer <= len(blocks) - 2:
        raise ValueError("Need the intervention layer and two downstream blocks")
    sites = dict(residual=blocks[layer-1], attention=blocks[layer].self_attn,
                 mlp=blocks[layer].mlp, next=blocks[layer], later=blocks[layer+1])
    if site is not None and site not in ("residual", "attention", "mlp"):
        raise ValueError("Unknown patch site")
    b = torch.arange(len(rows), device=model.device)[:, None]
    p = torch.tensor([pos for _, pos in rows], device=model.device)
    captured = {}

    def hook(name):
        def apply(module, args, output):
            h = output[0] if isinstance(output, tuple) else output
            if name == site:
                before = h[b, p].float()
                if delta.shape != before.shape:
                    raise ValueError("Patch shape mismatch")
                h = h.clone()
                h[b, p] = (before + delta).to(h.dtype)
                captured["actual"] = h[b, p].float() - before
                output = (h, *output[1:]) if isinstance(output, tuple) else h
            captured[name] = h[b, p].float()
            return output
        return apply

    tokens = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(ids) for ids, _ in rows], batch_first=True).to(model.device)
    with ExitStack() as stack:
        for name, module in sites.items():
            stack.callback(module.register_forward_hook(hook(name)).remove)
        out = model.model(input_ids=tokens, use_cache=False)
    captured["final"] = out.last_hidden_state[b, p]
    captured["answer"] = tokens[b, p+1]
    return captured


def behavior(model, clean, arm, ids, vocab, chunk):
    """Full-vocabulary KL(clean || arm) and teacher-forced outcomes, bounded logits."""
    batch, positions, d = clean["final"].shape
    target = ids[:, None].expand(-1, positions).reshape(-1, 1)
    answer = clean["answer"].reshape(-1, 1)
    pieces = []
    for i in range(0, batch * positions, chunk):
        sl = slice(i, i+chunk)
        def logp(run):
            return model.lm_head(run["final"].reshape(-1, d)[sl]).float().log_softmax(-1)
        a = logp(clean)
        b = a if arm is clean else logp(arm)
        named = b.gather(1, target[sl])
        others = (b[:, vocab].sum(-1, keepdim=True) - named) / (len(vocab)-1)
        pieces.append(torch.cat([(a.exp() * (a - b)).sum(-1, keepdim=True),
                                 named, named-others, -b.gather(1, answer[sl]),
                                 (b.argmax(-1, keepdim=True) == answer[sl]).float()], -1))
    values = torch.cat(pieces).reshape(batch, positions, 5)
    return dict(zip(("kl", "target_logp", "noun_margin", "copy_nll", "copy_accuracy"), values.unbind(-1)))


def measure(model, clean, run, neutral, axes, ids, vocab, chunk):
    out = behavior(model, clean, run, ids, vocab, chunk)
    for i, name in enumerate(("residual", "next", "later")):
        rel = run[name] - neutral[i]
        out[f"cos{i}"] = dot(F.normalize(rel, dim=-1), axes[i]).squeeze(-1)
        out[f"proj{i}"] = dot(rel, axes[i]).squeeze(-1)
    # Trace how much of the next block's response is due to a changed update.
    out["incoming_on_next"] = dot(run["residual"] - neutral[0], axes[1]).squeeze(-1)
    out["block_on_next"] = out["proj1"] - out["incoming_on_next"]
    d0 = run["residual"] - clean["residual"]
    d1 = run["next"] - clean["next"]
    for key, change in (("carry", d0), ("update", d1-d0),
                        ("attn_change", run["attention"]-clean["attention"]),
                        ("mlp_change", run["mlp"]-clean["mlp"])):
        out[key] = dot(change, axes[1]).squeeze(-1)
    actual = run.get("actual", torch.zeros_like(d0))
    out["edit_norm"] = actual.norm(dim=-1)
    out["edit_axis"] = dot(actual, axes[0]).squeeze(-1)
    out["abs_edit_cosine"] = torch.zeros_like(out["edit_axis"])
    return out


@torch.inference_mode()
def sentence_run(model, tok, cache, j, sentence, layer, batch, chunk, controls, seed):
    names = cache["concepts"]
    def rows(key):
        return [build_template(tok, c, sentence, REP_TEMPLATES[key]) for c in names]
    base = build_template(tok, "", sentence, REP_TEMPLATES["baseline"])
    if not base[1]:
        raise ValueError("No copy positions")
    neutral = states(model, [base])[0][0, layer-1:layer+2]
    dont, think = rows("dont_think"), rows("think")
    def body(row):
        ids, pos = row
        return ids[pos[0]:pos[-1]+2]
    if any(body(r) != body(base) for r in dont + think):
        raise ValueError("Copy tokens differ between arms")
    generator = torch.Generator().manual_seed(seed)
    vocab = torch.tensor(cache["token_ids"], device=model.device)
    parts = {}
    banks = [[], [], []]
    for start in range(0, len(names), batch):
        sl = slice(start, start+batch)
        axes = j[layer-1:layer+2, sl, None, :]
        ids = vocab[sl]
        clean = trace(model, dont[sl], layer)
        donor = trace(model, think[sl], layer)
        for i, key in enumerate(("residual", "next", "later")):
            z = F.normalize(clean[key] - neutral[i], dim=-1)
            banks[i].append((z @ j[layer-1+i].T).mean(1))

        def save(tag, run, axis=None):
            scores = measure(model, clean, run, neutral, axes, ids, vocab, chunk)
            if axis is not None:
                scores["abs_edit_cosine"] = F.cosine_similarity(run["actual"], axis, dim=-1).abs()
            for k, value in scores.items():
                parts.setdefault(tag + "__" + k, []).append(value)

        save("clean", clean)
        save("think", donor)
        # Same random directions for all arms, independent by prompt and control.
        signs = torch.randint(2, (len(ids), controls, 1, j.size(-1)), generator=generator)
        signs = signs.to(model.device).float().mul_(2).sub_(1)
        for edit in EDITS:
            site = site_for(edit)
            if site == "residual":
                delta = projection_delta(clean[site], neutral[0], donor[site], axes[0], edit)
                axis = axes[0]
            else:
                delta = donor[site] - clean[site]
                axis = F.normalize(delta, dim=-1)
            save(edit, trace(model, dont[sl], layer, site, delta), axis)
            for k in range(controls):
                control = orthogonal(delta, axis, signs[:, k])
                save(f"{edit}_orth{k}", trace(model, dont[sl], layer, site, control), axis)

    arrays = {k: torch.cat(v).cpu().numpy() for k, v in parts.items()}
    # Compare every edited target against the SAME 19 untouched alternative prompts.
    # Mean over copy positions before ranking, with half credit for exact ties.
    for i in range(3):
        bank = torch.cat(banks[i]).cpu().numpy()
        arrays[f"bank{i}"] = bank
        for key in list(arrays):
            tag, _, metric = key.partition("__")
            if metric == f"cos{i}":
                arrays[tag + f"__paired{i}"] = fixed_rank(arrays[key].mean(1), bank)
    if not all(np.isfinite(x).all() for x in arrays.values()):
        raise ValueError("Non-finite result")
    return arrays


def fixed_rank(values, bank):
    n = len(values)
    d = values[None, :] - bank
    credit = (d > 0) + .5 * (d == 0)
    np.fill_diagonal(credit, 0)
    return credit.sum(0) / (n-1)


def summarize(rows, controls, seed):
    # Each sentence has equal weight, regardless of its copy length.
    data = {}
    for key in rows[0]:
        tag, sep, metric = key.partition("__")
        if sep:
            values = np.stack([row[key].reshape(len(row[key]), -1).mean(1, dtype=float) for row in rows])
            data.setdefault(tag, {})[metric] = values
    n = data["clean"]["paired1"].shape[1]
    idx = np.random.default_rng(seed).integers(n, size=(5000, n))
    means = {tag: {k: float(x.mean()) for k, x in table.items()} for tag, table in data.items()}
    contrasts = {}
    for edit in EDITS:
        contrasts[edit] = {}
        for k, x in data[edit].items():
            ref = np.mean([data[f"{edit}_orth{c}"][k] for c in range(controls)], axis=0)
            diff = x - ref
            concepts = diff.mean(0)
            ci = np.quantile(concepts[idx].mean(1), [.025, .975])
            contrasts[edit][k] = dict(mean=float(diff.mean()), ci=ci.tolist(),
                                      by_concept=concepts.tolist(), by_sentence=diff.mean(1).tolist(),
                                      versus_clean=float((x-data["clean"][k]).mean()),
                                      control_mean=float(ref.mean()))
    return dict(means=means, edit_minus_orth=contrasts)


def show(summary, layer):
    m = summary["means"]["clean"]
    print("Untouched don't-think paired scores", " ".join(
        f"L{layer+i}={m[f'paired{i}']:.2%}" for i in range(3)))
    print("Edit minus orthogonal controls | paired change in pp | raw update | final output (nats)")
    print(f"arm                   L{layer+1} [95% concept CI]    L{layer+2}    update   target_logp  noun_margin copy_nll    KL    norm ratio")
    for edit, table in summary["edit_minus_orth"].items():
        a = table["paired1"]
        lo, hi = a["ci"]
        norm = summary["means"][edit]["edit_norm"]
        ratio = norm / max(table["edit_norm"]["control_mean"], 1e-12)
        print(f"{edit:18} {100*a['mean']:+6.2f} [{100*lo:+6.2f},{100*hi:+6.2f}] "
              f"{100*table['paired2']['mean']:+7.2f} {table['update']['mean']:+9.4f} "
              f"{table['target_logp']['mean']:+10.4f} {table['noun_margin']['mean']:+10.4f} {table['copy_nll']['mean']:+9.5f} "
              f"{table['kl']['mean']:+8.5f} {ratio:7.3f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, default=REP_DEFAULT)
    ap.add_argument("--out", type=Path, default=Path("runs"))
    ap.add_argument("--layer", type=int, default=20)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--controls", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sentences", type=int, default=len(REP_SENTENCES))
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args(argv)
    if min(args.controls, args.chunk, args.batch, args.layer, args.sentences) < 1 or args.seed < 0:
        ap.error("Use positive sizes and a nonnegative seed")
    if args.sentences > len(REP_SENTENCES):
        ap.error("Too many sentences")
    if not args.cache.is_file():
        ap.error("Missing replication cache. Run uv run python -m whitebears.jlens --set replication")
    if not args.cpu and not torch.cuda.is_available():
        ap.error("No CUDA device found. Check torch or explicitly use --cpu")
    import transformers
    device = "cpu" if args.cpu else "cuda"
    cache = torch.load(args.cache, map_location="cpu", weights_only=True)
    check_replication_cache(cache)
    if args.layer + 2 > len(cache["vectors"]):
        ap.error("Need two downstream blocks")
    revision = cache.get("revision")
    options = dict(revision=revision) if revision else {}
    tok = transformers.AutoTokenizer.from_pretrained(MODEL, **options)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.float32 if args.cpu else torch.bfloat16, **options
    ).eval().to(device)
    _, j, _, agreement = check_cache(cache, tok, model)
    folder = args.out / f"intervene_{time.time_ns()}"
    folder.mkdir(parents=True)
    (folder / ".gitignore").write_text("*.npz\n", encoding="utf-8")
    meta = dict(model=MODEL, revision=getattr(model.config, "_commit_hash", None),
                cache_sha256=hashlib.sha256(args.cache.read_bytes()).hexdigest(),
                code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                concepts=cache["concepts"], sentences=REP_SENTENCES[:args.sentences],
                templates={k: REP_TEMPLATES[k] for k in ("baseline", "think", "dont_think")},
                layer=args.layer, batch=args.batch, chunk=args.chunk, controls=args.controls,
                seed=args.seed, dtype=str(model.dtype), device=device, torch=str(torch.__version__),
                gpu=None if args.cpu else torch.cuda.get_device_name(), transformers=transformers.__version__,
                cache_final_cos_min=agreement)
    print(f"Writing {folder} | {model.dtype} | {meta['gpu'] or device}", flush=True)
    write_json(folder / "manifest.json", meta)
    rows = []
    for i, sentence in enumerate(meta["sentences"]):
        row = sentence_run(model, tok, cache, j, sentence, args.layer, args.batch,
                           args.chunk, args.controls, args.seed+i)
        np.savez_compressed(folder / f"s{i:02}.npz", **row)
        rows.append(row)
        print(f"Saved sentence {i+1}/{args.sentences}", flush=True)
    result = summarize(rows, args.controls, args.seed)
    write_json(folder / "intervention.json", dict(metadata=meta, **result))
    show(result, args.layer)
    print("Share", folder / "intervention.json")


if __name__ == "__main__":
    main()
