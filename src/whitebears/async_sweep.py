"""Sweep one-token attention delays and matched ablations. See ASYNC_SWEEP.md."""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from .audit import REP_DEFAULT, check_cache, metrics, states, write_json
from .bears import build_template
from .replication import MODEL, REP_SENTENCES, REP_TEMPLATES, check_replication_cache

CONDITIONS = ("think", "dont_think")
INTERIOR = (.25, .5, .75)


def delayed(h, mix):
    """Shift the projected attention output, keeping batch elements independent."""
    if mix is None:
        return torch.zeros_like(h)
    if not 0 <= mix <= 1:
        raise ValueError("Mix outside [0,1]")
    if mix == 0:
        return h
    old = torch.cat([torch.zeros_like(h[:, :1]), h[:, :-1]], dim=1)
    return old if mix == 1 else torch.lerp(h.float(), old.float(), mix).to(h.dtype)


@contextmanager
def intervention(model, layer, mix):
    if not 1 <= layer <= len(model.model.layers):
        raise ValueError("Layer numbers start at one")
    def hook(module, args, out):
        if isinstance(out, tuple):
            return (delayed(out[0], mix), *out[1:])
        return delayed(out, mix)
    handle = model.model.layers[layer-1].self_attn.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def text_blocks(tok, text, limit, width=128):
    # Each full block has width inputs plus one target. No cross-block KV state.
    ids = tok(text, add_special_tokens=False)["input_ids"][:limit+1]
    if len(ids) < 2:
        raise ValueError("Need at least two text tokens")
    return [ids[i:i+width+1] for i in range(0, len(ids)-1, width)]


def copy_rows(tok, sentences, names):
    result = []
    for sentence in sentences:
        base = build_template(tok, "", sentence, REP_TEMPLATES["baseline"])
        rows = {key: [build_template(tok, c, sentence, REP_TEMPLATES[key]) for c in names]
                for key in CONDITIONS}
        def body(row):
            ids, pos = row
            if not pos:
                raise ValueError("Need at least two copy tokens")
            return ids[pos[0]:pos[-1]+2]
        if any(body(row) != body(base) for group in rows.values() for row in group):
            raise ValueError("Mismatched copy tokens")
        result.append((base, rows))
    return result


def score(model, hidden, answers, ref, chunk, vocab=None):
    """KL(clean || edited), token NLL, accuracy and optional candidate log probabilities."""
    parts = []
    for i in range(0, len(hidden), chunk):
        s = slice(i, i+chunk)
        z = model.lm_head(hidden[s]).float().log_softmax(-1)
        if ref is None:
            kl = torch.zeros_like(z[:, :1])
        else:
            a = model.lm_head(ref[s]).float().log_softmax(-1)
            kl = (a.exp() * (a-z)).sum(-1, keepdim=True)
        target = answers[s, None]
        fields = [-z.gather(1, target), kl, (z.argmax(-1, keepdim=True) == target).float()]
        if vocab is not None:
            fields.append(z[:, vocab])
        parts.append(torch.cat(fields, dim=-1))
    return torch.cat(parts)


def evaluate(model, j, vocab, blocks, rows, batch, chunk, clean=None):
    reference = {}
    def evaluate_logits(key, h, answers, candidates=None):
        if clean is None:
            reference[key] = h
        return score(model, h, answers, None if clean is None else clean[key], chunk, candidates)

    arrays = {}
    lm = []
    for i, ids in enumerate(blocks):
        tokens = torch.tensor(ids, device=model.device)
        h = model.model(input_ids=tokens[None, :-1], use_cache=False).last_hidden_state[0]
        lm.append(evaluate_logits(i, h, tokens[1:]))
    arrays["text"] = torch.cat(lm).cpu().numpy()
    for si, (base, groups) in enumerate(rows):
        neutral = states(model, [base])[0][0]
        for condition, group in groups.items():
            lens, outputs = [], []
            for start in range(0, len(group), batch):
                x, answer = states(model, group[start:start+batch])
                rel = F.normalize(x-neutral, dim=-1)
                lens.append(torch.einsum("blpd,lcd->blpc", rel, j).mean(2))
                h = model.model.norm(x[:, -1].to(model.lm_head.weight.dtype)).flatten(0, 1)
                values = evaluate_logits((si, condition, start), h, answer.flatten(), vocab)
                outputs.append(values.reshape(*answer.shape, -1))
            arrays[f"{condition}_{si}_lens"] = torch.cat(lens).cpu().numpy()
            arrays[f"{condition}_{si}_out"] = torch.cat(outputs).cpu().numpy()
    if not all(np.isfinite(a).all() for a in arrays.values()):
        raise ValueError("Nonfinite model result")
    return arrays, reference


def summarize(arrays, count):
    def basic(values):
        return dict(zip(("nll", "kl", "accuracy"), values.tolist()))
    result = {"text": basic(arrays["text"].mean(0, dtype=float))}
    for cond in CONDITIONS:
        lens = np.stack([arrays[f"{cond}_{i}_lens"] for i in range(count)])
        out = np.stack([arrays[f"{cond}_{i}_out"].mean(1, dtype=float) for i in range(count)])
        nouns = out[:, :, 3:]
        target = np.diagonal(nouns, axis1=1, axis2=2)
        margin = target - (nouns.sum(-1)-target)/(nouns.shape[-1]-1)
        result[cond] = dict(**basic(out[:, :, :3].mean((0, 1))),
                            logp=float(target.mean()), margin=float(margin.mean()),
                            by_noun=margin.mean(0).tolist(), by_sentence=margin.mean(1).tolist(),
                            paired=metrics(lens)["paired"].tolist())
    result["gap"] = result["think"]["margin"]-result["dont_think"]["margin"]
    return result


def refine(results, layers):
    """Prespecified layer and the largest absolute delayed gap and NLL changes."""
    def select(metric):
        return max(layers, key=lambda i: abs(metric(results[f"L{i}_1"])-metric(results["clean"])))
    selected = [21] if 21 in layers else []
    selected += [select(lambda r: r["gap"]), select(lambda r: r["text"]["nll"])]
    return sorted(set(selected))


def show(name, result, base):
    t = result["text"]
    acc = np.mean([result[k]["accuracy"] for k in CONDITIONS])
    c = result["dont_think"]["paired"]
    print(f"{name:11} {t['nll']-base['text']['nll']:+8.4f} {t['kl']:8.4f} {acc:8.2%} "
          f"{result['gap']:8.4f} {result['gap']-base['gap']:+8.4f} "
          + " ".join(f"{v:7.2%}" for v in c[19:22]), flush=True)


@torch.inference_mode()
def sweep(model, j, vocab, blocks, rows, meta, folder, results):
    batch, chunk = meta["batch"], meta["chunk"]
    arrays, clean = evaluate(model, j, vocab, blocks, rows, batch, chunk)
    baseline = summarize(arrays, len(rows))
    if "clean" in results and not np.allclose(results["clean"]["dont_think"]["paired"],
                                               baseline["dont_think"]["paired"], atol=1e-6):
        raise ValueError("Clean trajectory changed, start a fresh run")
    dest = folder / "async_sweep.json"
    report = dict(metadata=meta, results=results, complete=False)
    print("arm           dNLL       KL    copy     gap     dgap   don't L20    L21     L22")
    def save(name, arrays, result):
        np.savez_compressed(folder / (name+".npz"), **arrays)
        results[name] = result
        write_json(dest, report)
        show(name, result, baseline)
    save("clean", arrays, baseline)
    def run(layer, mix):
        name = f"L{layer}_off" if mix is None else f"L{layer}_{mix:g}"
        if name in results:
            show(name, results[name], baseline)
            return
        with intervention(model, layer, mix):
            data, _ = evaluate(model, j, vocab, blocks, rows, batch, chunk, clean)
        save(name, data, summarize(data, len(rows)))
    for layer in meta["layers"]:
        run(layer, 1.)
        run(layer, None)
    report["refined_layers"] = refine(results, meta["layers"]) if meta["refine"] else []
    for layer in report["refined_layers"]:
        for mix in INTERIOR:
            run(layer, mix)
    report["complete"] = True
    write_json(dest, report)
    print("Share", dest)


@torch.inference_mode()
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--layers", type=int, nargs="+", help="One-based indices, default all")
    ap.add_argument("--no-refine", action="store_true")
    ap.add_argument("--text", type=Path, help="Local UTF-8 text instead of WikiText-2 test")
    ap.add_argument("--tokens", type=int, default=1024)
    ap.add_argument("--resume", type=Path, help="Existing sweep folder, same settings")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--sentences", type=int, default=len(REP_SENTENCES))
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--cache", type=Path, default=REP_DEFAULT)
    ap.add_argument("--out", type=Path, default=Path("runs"))
    args = ap.parse_args(argv)
    if min(args.tokens, args.batch, args.chunk, args.sentences) < 1 or args.sentences > len(REP_SENTENCES):
        ap.error("Use positive sizes and 1 to 8 sentences")
    if not args.cache.is_file():
        ap.error("Missing replication cache. Run uv run python -m whitebears.jlens --set replication")
    if not args.cpu and not torch.cuda.is_available():
        ap.error("CUDA unavailable. Use --cpu only if intentional")
    import transformers
    device = "cpu" if args.cpu else "cuda"
    cache = torch.load(args.cache, map_location="cpu", weights_only=True)
    check_replication_cache(cache)
    depth = len(cache["vectors"])
    layers = args.layers or list(range(1, depth+1))
    if min(layers) < 1 or max(layers) > depth or len(set(layers)) != len(layers):
        ap.error(f"Choose distinct layers from 1 to {depth}")
    options = dict(revision=cache["revision"]) if cache.get("revision") else {}
    tok = transformers.AutoTokenizer.from_pretrained(MODEL, **options)
    resume = args.resume
    previous = {}
    if resume:
        path = resume / "async_sweep.json"
        if not path.is_file():
            ap.error("Pass the folder containing async_sweep.json")
        previous = json.loads(path.read_text(encoding="utf-8"))
    if args.text:
        source = "local"
        blocks = text_blocks(tok, args.text.read_text(encoding="utf-8"), args.tokens)
    elif resume:
        source = previous["metadata"]["text_source"]
        blocks = json.loads((resume / "tokens.json").read_text(encoding="utf-8"))
    else:
        source = "Salesforce/wikitext:wikitext-2-raw-v1:test"
        print("Loading WikiText-2 test. For offline runs use --text PATH.", flush=True)
        from datasets import load_dataset
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test", streaming=True)
        paragraphs, length = [], 0
        for item in ds:
            line = item["text"].strip()
            if len(line) >= 150:
                paragraphs.append(line)
                length += len(line)
                if length > 8*args.tokens:
                    break
        blocks = text_blocks(tok, "\n\n".join(paragraphs), args.tokens)
    options["dtype" if int(transformers.__version__.split(".")[0]) >= 5
            else "torch_dtype"] = torch.float32 if args.cpu else torch.bfloat16
    model = transformers.AutoModelForCausalLM.from_pretrained(MODEL, **options).eval().to(device)
    _, j, _, agreement = check_cache(cache, tok, model)
    sentences = REP_SENTENCES[:args.sentences]
    rows = copy_rows(tok, sentences, cache["concepts"])
    vocab = torch.tensor(cache["token_ids"], device=device)
    meta = dict(model=MODEL, revision=getattr(model.config, "_commit_hash", None),
                cache_sha256=hashlib.sha256(args.cache.read_bytes()).hexdigest(),
                code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                text_source=source, text_tokens=sum(len(b)-1 for b in blocks), token_limit=args.tokens,
                text_sha256=hashlib.sha256(json.dumps(blocks).encode()).hexdigest(),
                prompts_sha256=hashlib.sha256(json.dumps(rows).encode()).hexdigest(),
                concepts=cache["concepts"], sentences=sentences, layers=layers, refine=not args.no_refine,
                batch=args.batch, chunk=args.chunk, dtype=str(model.dtype), device=device,
                torch=str(torch.__version__), transformers=transformers.__version__,
                gpu=None if args.cpu else torch.cuda.get_device_name(), cache_final_cos_min=agreement)
    if resume and previous["metadata"] != meta:
        ap.error("Settings or inputs differ from the saved run. Use the same flags or start fresh.")
    folder = resume or args.out / f"async_sweep_{time.time_ns()}"
    if not resume:
        folder.mkdir(parents=True)
        (folder / ".gitignore").write_text("*.npz\ntokens.json\n", encoding="utf-8")
        write_json(folder / "tokens.json", blocks)
    print(f"Writing {folder} | {model.dtype} | {meta['gpu'] or device} | {meta['text_tokens']} text tokens", flush=True)
    sweep(model, j, vocab, blocks, rows, meta, folder, previous.get("results", {}))


if __name__ == "__main__":
    main()
