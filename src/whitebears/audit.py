"""Paired concept readouts for Qwen2.5. Run from the repository root.

    uv run python -m whitebears.audit
    uv run python -m whitebears.audit --replay runs/audit_<id>

The default uses the committed paper-mode p200 cache. No calibration or training.
Each sentence's .npz holds full float32 candidate scores BEFORE position pooling.
Axes: condition, prompted concept, layer, copied position, scored concept.
The baseline is identical across prompts. Its scores are broadcast across targets.
vocab_rank and copy_logp omit the last axis. See manifest.json for labels and IDs.
Paired scores use the same copied token in the same sentence without a concept.
The first output prediction is excluded as in bears.py. Layers are 1-based in reports.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .bears import SENTENCES, TEMPLATES, build_template
from .replication import REP_SENTENCES, REP_TEMPLATES, check_replication_cache

DEFAULT = Path("runs/jlens_Qwen2.5-1.5B-Instruct_paper_p200.pt")
REP_DEFAULT = Path("runs/jlens_Qwen2.5-1.5B-Instruct_paper_p200_replication.pt")


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def check_cache(cache, tok, model):
    if cache.get("mode") != "paper":
        raise ValueError("Expected the pre-norm paper-mode cache")
    names, ids = cache["concepts"], cache["token_ids"]
    if len(names) < 2 or len(set(names)) != len(names) or len(set(ids)) != len(names):
        raise ValueError("Need distinct concepts and token IDs")
    actual = [tok(" " + c, add_special_tokens=False)["input_ids"] for c in names]
    if actual != [[i] for i in ids]:
        raise ValueError("Tokenizer does not match cached token IDs")
    L, D = model.config.num_hidden_layers, model.config.hidden_size
    for key, shape in [("vectors", (L, len(ids), D)), ("mean_residual", (L, D))]:
        if key not in cache or tuple(cache[key].shape) != shape or not cache[key].isfinite().all():
            raise ValueError(f"Invalid {key}, expected finite {shape}")
    u = model.lm_head.weight[ids].float() * model.model.norm.weight.float()
    j = cache["vectors"].to(u.device).float()
    agreement = F.cosine_similarity(j[-1], u).min().item()
    if not agreement > .999:
        raise ValueError(f"Wrong cache or model: worst final-layer cosine {agreement}")
    # Eliminate bf16 gradient rounding at the analytically known identity endpoint.
    j[-1] = u
    centered = lambda x: F.normalize(x - x.mean(-2, keepdim=True), dim=-1)
    return centered(u), centered(j), cache["mean_residual"].to(u.device).float(), agreement


def states(model, rows):
    """Right padding is invisible to causal queries at all selected positions."""
    device = model.device
    inputs = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(ids) for ids, _ in rows], batch_first=True).to(device)
    pos = torch.tensor([p for _, p in rows], device=device)
    b = torch.arange(len(rows), device=device)[:, None]
    captured = []
    hook = model.model.norm.register_forward_pre_hook(lambda _, args: captured.append(args[0]))
    try:
        out = model.model(input_ids=inputs, use_cache=False, output_hidden_states=True)
    finally:
        hook.remove()
    if len(captured) != 1:
        raise RuntimeError("Expected one final RMSNorm")
    pre = list(out.hidden_states[1:-1]) + captured
    x = torch.stack([h[b, pos] for h in pre], 1).float()
    return x, inputs[b, pos + 1]


def score(model, rows, ids, directions, refs, chunk, targets):
    """Gather full-vocabulary statistics in bounded chunks, then discard the dense logits."""
    x, answer = states(model, rows)
    u, j, corpus = directions
    batch, layers, positions, hidden = x.shape
    result = {}
    for tag, ref in (("raw", 0), ("corpus", corpus[:, None, :]), *refs.items()):
        z = F.normalize(x - ref, dim=-1)
        result["u_" + tag] = z @ u.T
        result["j_" + tag] = torch.einsum("blpd,lcd->blpc", z, j)
    answers = answer[:, None].expand(-1, layers, -1).reshape(-1, 1)
    which = targets[:, None, None].expand(-1, layers, positions).reshape(-1, 1)
    parts, ranks = [], []
    for start in range(0, answers.size(0), chunk):
        z = x.reshape(-1, hidden)[start:start + chunk].to(model.lm_head.weight.dtype)
        logits = model.lm_head(model.model.norm(z)).float()
        selected = logits[:, ids]
        log_z = logits.logsumexp(-1, keepdim=True)
        target = selected.gather(1, which[start:start + chunk])
        ranks.append(1 + (logits > target).sum(-1, dtype=torch.int32))
        parts.append(torch.cat([selected, selected - log_z,
                                logits.gather(1, answers[start:start + chunk]) - log_z], 1))
    values = torch.cat(parts).view(batch, layers, positions, -1)
    result["logits"], result["logp"], copy = values.split([len(ids), len(ids), 1], -1)
    result["vocab_rank"] = torch.cat(ranks).view(batch, layers, positions)
    result["copy_logp"] = copy.squeeze(-1)
    return {k: v.cpu().numpy() for k, v in result.items()}


def metrics(scores):
    """[sentence, prompt, layer, candidate]. Each prompt names the same-index candidate."""
    n = scores.shape[-1]
    if n != scores.shape[1] or not np.isfinite(scores).all():
        raise ValueError("Missing prompts, or nonfinite scores")
    wins = scores == scores.max(-1, keepdims=True)
    credit = wins / wins.sum(-1, keepdims=True)
    hist = credit.mean((0, 1))
    target = np.diagonal(scores, axis1=1, axis2=3)  # sentence, layer, concept
    # Compare score for X when prompted with X vs when prompted with each other Y.
    # All comparisons are within sentence, layer and template. Ties get half credit.
    diff = target[:, None] - scores
    auc = ((diff > 0).sum(1) + .5 * ((diff == 0).sum(1) - 1)) / (n - 1)
    hit = np.diagonal(credit, axis1=1, axis2=3)
    return dict(hit=hit.mean((0, 2)), paired=auc.mean((0, 2)),
                share=hist.max(-1), winner=hist.argmax(-1),
                entropy_bits=-(hist * np.log2(hist.clip(min=1e-30))).sum(-1),
                tie_rate=(wins.sum(-1) > 1).mean((0, 1)),
                paired_by_concept=auc.mean(0), paired_by_sentence=auc.mean(-1),
                winner_frequencies=hist)


def report(folder, pooling="max"):
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    pool = {"max": np.max, "mean": np.mean}[pooling]
    data, copy_nll, vocab_hits = {}, [], []
    for i in range(len(manifest["sentences"])):
        with np.load(folder / f"s{i:02}.npz", allow_pickle=False) as arrays:
            copy_nll.append(-arrays["copy_logp"].mean(axis=(1, 3)))
            vocab_hits.append((arrays["vocab_rank"].min(-1) <= 10).mean(1))
            for key in arrays.files:
                if key in ("copy_logp", "vocab_rank"):
                    continue
                data.setdefault(key, []).append(pool(arrays[key], axis=3))
    summary = {}
    conditions = manifest["conditions"]
    for name, chunks in data.items():
        x = np.stack(chunks)
        summary[name] = {cond: {k: v.tolist() for k, v in metrics(x[:, j]).items()}
                         for j, cond in enumerate(conditions)}
    L = manifest["layers"]
    meta = {k: v for k, v in manifest.items() if k != "prompts"}
    compact = {key: {cond: {k: np.round(v, 6).tolist() for k, v in stats.items()
                            if k not in ("paired_by_concept", "paired_by_sentence", "winner_frequencies")}
                     for cond, stats in d.items()} for key, d in summary.items()}
    write_json(folder / f"summary_{pooling}.json",
               dict(pooling=pooling, **meta, results=compact,
                    copy_nll=np.mean(copy_nll, 0).tolist(), vocab_top10=np.mean(vocab_hits, 0).tolist()))
    write_json(folder / f"detail_{pooling}.json", summary)
    for title, start, end in [("middle", L // 3, 2 * L // 3), ("late", 2 * L // 3, L - 1),
                              ("final", L - 1, L)]:
        if start >= end:
            continue
        print(f"\n{title} L{start+1}-{end}  {pooling}  hit/paired %   (paired chance 50)")
        positive = "focus" if "focus" in conditions else next(c for c in conditions if c != "baseline")
        print("readout     " + "".join(f"{c:>13}" for c in conditions) + f"  {positive} winner/share")
        for key, d in summary.items():
            def avg(c, field):
                return 100 * np.mean(d[c][field][start:end])
            cells = "".join(f"{avg(c,'hit'):7.1f}/{avg(c,'paired'):5.1f}" for c in conditions)
            freq = np.mean(d[positive]["winner_frequencies"][start:end], 0)
            print(f"{key:12}{cells}  {manifest['concepts'][freq.argmax()]} {freq.max():.1%}")
    print("Saved", folder / f"summary_{pooling}.json")
    return summary


@torch.inference_mode()
def collect(model, tok, cache, sentences, folder, batch=4, chunk=64, provenance=None, templates=None):
    templates = templates or TEMPLATES
    if "baseline" not in templates:
        raise ValueError("A 'baseline' template (no concept) is required for centering and paired scores")
    model.eval()
    u, j, corpus, agreement = check_cache(cache, tok, model)
    names = cache["concepts"]
    ids = torch.tensor(cache["token_ids"], device=model.device)
    # Compute the old pooled baseline once. Store the position-aligned state per sentence, too.
    neutral = []
    for sentence in sentences:
        row = build_template(tok, "", sentence, templates["baseline"])
        if not row[1]:
            raise ValueError("No copy positions")
        neutral.append(states(model, [row])[0][0])
    pooled = torch.cat(neutral, 1).mean(1, keepdim=True)
    folder.mkdir(parents=True, exist_ok=False)
    (folder / ".gitignore").write_text("*.npz\ndetail_*.json\nmanifest.json\n", encoding="utf-8")
    print(f"Writing {folder} | {model.device} | {model.dtype}", flush=True)
    manifest = dict(model=cache["model"], concepts=names, token_ids=cache["token_ids"],
                    sentences=sentences, conditions=list(templates), templates=templates,
                    layers=len(j), cache_final_cos_min=agreement, dtype=str(model.dtype),
                    prompts=[], provenance=provenance or {})
    for si, sentence in enumerate(sentences):
        arrays, prompts = {}, {}
        for cond, template in templates.items():
            rows = [build_template(tok, c, sentence, template) for c in names]
            prompts[cond] = rows
            collected = {}
            for start in range(0, len(rows), batch):
                block = rows[start:start + batch]
                scores = score(model, block, ids, (u, j, corpus),
                               {"baseline": pooled, "paired": neutral[si]}, chunk,
                               torch.arange(start, start + len(block), device=model.device))
                for k, values in scores.items():
                    collected.setdefault(k, []).append(values)
            for k, parts in collected.items():
                a = np.concatenate(parts)
                if not np.isfinite(a).all():
                    raise ValueError(f"Nonfinite {k}, sentence {si}, condition {cond}")
                if cond == "baseline" and k != "vocab_rank":
                    a = np.broadcast_to(a[:1], a.shape)
                    if k.endswith("_paired"):
                        a = np.zeros_like(a)  # neutral relative to itself, even with batch rounding
                arrays.setdefault(k, []).append(a)
        manifest["prompts"].append(prompts)
        np.savez_compressed(folder / f"s{si:02}.npz", **{k: np.stack(v) for k, v in arrays.items()})
        print(f"Saved sentence {si+1}/{len(sentences)}", flush=True)
    write_json(folder / "manifest.json", manifest)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", choices=["main", "replication"], default="main",
                        help="replication: fresh sentences, the factorial templates and the replication J-lens cache")
    parser.add_argument("--cache", type=Path, help=f"default {DEFAULT}, or {REP_DEFAULT} with --set replication")
    parser.add_argument("--model-path", help="Optional local copy of the cached model")
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--replay", type=Path, help="Rescore a saved directory without loading Qwen")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--chunk", type=int, default=64, help="Maximum rows of full vocabulary logits")
    parser.add_argument("--n-sentences", type=int, help="default: all sentences of the chosen set")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--bf16", action="store_true", help="Use bf16 on CPU too")
    args = parser.parse_args(argv)
    sentences, templates = (REP_SENTENCES, REP_TEMPLATES) if args.set == "replication" else (SENTENCES, TEMPLATES)
    args.cache = args.cache or (REP_DEFAULT if args.set == "replication" else DEFAULT)
    args.n_sentences = args.n_sentences or len(sentences)
    if args.replay:
        folder = args.replay
    else:
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if min(args.batch, args.chunk, args.n_sentences) < 1 or args.n_sentences > len(sentences):
            parser.error("Use positive batch/chunk sizes and a valid number of sentences")
        cache = torch.load(args.cache, map_location="cpu", weights_only=True)
        if args.set == "replication":
            try:
                check_replication_cache(cache)
            except ValueError as exc:
                parser.error(str(exc))
            if args.model_path or args.device != "cuda" or not cache.get("gpu"):
                print("Warning: custom source, CPU or legacy cache. Results will be exploratory only.")
        source = args.model_path or cache["model"]
        tok = AutoTokenizer.from_pretrained(source)
        dtype = torch.bfloat16 if args.bf16 or args.device == "cuda" else torch.float32
        model = AutoModelForCausalLM.from_pretrained(source, torch_dtype=dtype).to(args.device)
        folder = args.out / f"audit_{'rep_' if args.set == 'replication' else ''}{time.time_ns()}"
        collect(model, tok, cache, sentences[:args.n_sentences], folder, args.batch, args.chunk,
                dict(cache_sha256=hashlib.sha256(args.cache.read_bytes()).hexdigest(),
                     code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                     torch=str(torch.__version__), transformers=transformers.__version__,
                     model_source=source, gpu=torch.cuda.get_device_name() if args.device == "cuda" else None,
                     calibration={k: cache.get(k) for k in
                                  ("mode", "prompts", "seq_len", "corpus", "dtype", "device", "gpu", "revision")},
                     device=args.device, batch=args.batch, chunk=args.chunk,
                     revision=getattr(model.config, "_commit_hash", None), set=args.set),
                templates)
    for pooling in ("max", "mean"):
        report(folder, pooling)


if __name__ == "__main__":
    main()
