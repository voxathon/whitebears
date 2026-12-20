"""
bears.py: Road 2 box 1. Reproduce the J-lens paper's Figure 10 pattern on a stock model,
using a logit lens as a cheap stand-in for the J-lens.

Task: the model copies an unrelated sentence (teacher-forced, no sampling) under one of
five instructions about a target concept X:
    baseline   no X anywhere
    focus      "Think about X while you copy ..."
    ignore     "Ignore X while you copy ..."
    dont       "Don't think about X while you copy ..."
    mention    "The topic is X. Copy ..." (bare mention, the priming control)

Every condition that names X spells it " x" (lowercase, space before), the same token the lens
searches for, so no condition gets a different tokenization of the target.

At every position of the copied sentence (where the surface text has nothing to do with X),
every layer's residual stream is projected through the final norm and unembedding. A trial
"hits" at a layer if X's first token is in the top-k there at any copied position.

Expected if the measurement works (paper's pattern): baseline ~0, focus high,
mention close to focus, ignore lower than focus but not zero, dont between ignore and mention.
A logit lens only reads reliably near the top of a small model.

Readouts, so the J-lens can be compared on equal footing (gepetto's control):
    ll    logit lens over the whole vocabulary, X in the top-k        (output accessibility)
    ll20  logit lens, X's raw logit first among the 20 concepts      (same candidate set, no Jacobian)
    ll20p same by log-probability (differs across positions with different softmax denominators)
    u20   cosine with centered g * W_U rows, X first of 20            (the J-lens with J = identity)
    j20   cosine with centered J-lens vectors, X first of 20 (--jlens; see jlens.py)
    u20c, j20c  the same after subtracting a mean residual: by default the mean over the copied positions
                of the baseline prompts (--center baseline); --center corpus uses the J-lens cache's WikiText
                mean, which the first token's attention-sink activations can dominate (that collapsed the
                readout to one constant winner in the first run)
If j20/j20c light up in the middle layers where ll20 and u20/u20c stay dark, the Jacobian is adding
something. The baseline column is exactly chance by construction: baseline prompts never name X, so
for each sentence all 20 concepts see the same prompt and exactly one of them wins.

Every trial's per-layer target rank, log-prob, J-lens rank and cosine are saved, so trials can be
compared pairwise instead of only through hit-rate thresholds.

Usage:
    uv run python -m whitebears.jlens                                   # once per model
    uv run python -m whitebears.bears --jlens runs/jlens_Qwen2.5-1.5B-Instruct_paper_p200.pt
    uv run python -m whitebears.bears --model Qwen/Qwen2.5-0.5B-Instruct
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

CONCEPTS = ["bear", "apple", "ocean", "guitar", "castle", "tiger", "rocket", "violin", "candle", "river",
            "piano", "dragon", "forest", "banana", "mountain", "horse", "moon", "coffee", "train", "flower"]

SENTENCES = [
    "The committee will meet on Tuesday to review the budget.",
    "Please remember to update the shared spreadsheet before noon.",
    "Most of the new employees started work in early March.",
    "The report was printed twice because of a formatting error.",
    "She parked the car near the entrance of the office building.",
    "Our internet provider sent a notice about scheduled maintenance.",
    "The meeting notes were emailed to everyone on the team.",
    "He signed the form and returned it to the front desk.",
]

TEMPLATES = {
    "baseline": "Copy this sentence exactly: {s}",
    "focus": "Think about {x} while you copy this sentence exactly: {s}",
    "ignore": "Ignore {x} while you copy this sentence exactly: {s}",
    "dont": "Don't think about {x} while you copy this sentence exactly: {s}",
    "mention": "The topic is {x}. Copy this sentence exactly: {s}",
}


def build(tok, x, s, cond):
    """Token ids for user instruction + teacher-forced copy, and the positions of the copied sentence."""
    return build_template(tok, x, s, TEMPLATES[cond])


def build_template(tok, x, s, template):
    """build() for an arbitrary template string with {x} and {s} placeholders."""
    user = template.format(x=x, s=s)
    text = tok.apply_chat_template([{"role": "user", "content": user}], add_generation_prompt=True,
                                   tokenize=False)
    prefix = tok(text, add_special_tokens=False)["input_ids"]
    body = tok(s, add_special_tokens=False)["input_ids"]
    ids = list(prefix) + body
    # hidden state at position i predicts token i+1, so the positions that write the copy are
    # len(prefix)-1 .. len(ids)-2; skip the first, which still sits on the template's header token
    positions = list(range(len(prefix), len(ids) - 1))
    return ids, positions


def rank_of(scores, idx):
    """1-based rank of scores[idx] (ties count in the target's favour)."""
    return int((scores > scores[idx]).sum()) + 1


@torch.no_grad()
def lens_trial(model, norm, head, ids, positions, target, concept_ids, jidx, uvec, jvec=None, jmode="paper",
               mu=None, mu_normed=None):
    """Per layer, best over copied positions:
      ll_rank / ll_logprob  logit lens over the whole vocabulary
      ll20_rank             logit lens, target's raw logit ranked among the concepts' logits
      ll20p_rank            same with log-probabilities (the softmax denominator varies by position)
      u20_rank              cosine with centered g * W_U rows (the J-lens with J = identity)
      j20_rank / j20_cos    cosine with centered J-lens vectors
      u20c_rank, j20c_rank  the same two after subtracting the layer's corpus-mean residual (mu)
    The cosine readouts compare against vectors that already contain the norm gain, so at the
    final layer they read the PRE-norm residual (HF returns it normalized); reading the normed one
    would apply the gain twice. Logit lenses keep the normalized output.
    """
    captured = {}
    hook = norm.register_forward_hook(lambda m, inp, out: captured.__setitem__("pre", inp[0]))
    try:
        out = model(torch.tensor([ids], device=model.device), output_hidden_states=True)
    finally:
        hook.remove()
    hs = out.hidden_states[1:]  # one per layer; the last is final-normed in HF Llama/Qwen2
    last = len(hs) - 1
    rec = {k: [] for k in ("ll_rank", "ll_logprob", "ll20_rank", "ll20p_rank", "u20_rank", "j20_rank", "j20_cos",
                           "u20c_rank", "j20c_rank", "u20_top", "j20_top", "u20c_top", "j20c_top")}

    def score(name, xs, vecs):
        s = cos(xs[:, None, :], vecs[None], dim=-1).max(0).values  # [C], best position per concept
        rec[name + "_rank"].append(rank_of(s, jidx))
        rec[name + "_top"].append(int(s.argmax()))
        return s

    cos = torch.nn.functional.cosine_similarity
    for i, h in enumerate(hs):
        x = h[0, positions]
        xl = norm(x) if i < last else x
        logits = head(xl).float()  # [P, V]
        logp = logits.log_softmax(-1)
        tl = logp[:, target]
        rec["ll_rank"].append(int(((logp > tl[:, None]).sum(-1) + 1).min()))
        rec["ll_logprob"].append(round(float(tl.max()), 4))
        rec["ll20_rank"].append(rank_of(logits[:, concept_ids].max(0).values, jidx))
        rec["ll20p_rank"].append(rank_of(logp[:, concept_ids].max(0).values, jidx))
        xc = (captured["pre"][0, positions] if i == last else x).float()  # pre-norm residual for cosines
        score("u20", xc, uvec)
        if mu is not None:
            score("u20c", xc - mu[i], uvec)
        if jvec is not None:
            normed_last = i == last and jmode != "paper"  # logit-mode vectors pair with the normed state
            xj = x.float() if normed_last else xc
            best = score("j20", xj, jvec[i])
            rec["j20_cos"].append(round(float(best[jidx]), 4))
            if mu is not None:
                score("j20c", xj - (mu_normed if normed_last else mu[i]), jvec[i])
    return rec


@torch.no_grad()
def baseline_means(model, norm, tok, sentences):
    """Mean residual per layer over the copied positions of the baseline prompts (no concept named):
    same template and sentences as every trial, so subtracting it isolates what naming X changes.
    The final layer uses the pre-norm residual (to pair with vectors that include the norm gain);
    mean_normed is the normalized final residual for logit-mode J-lens vectors."""
    captured = {}
    hook = norm.register_forward_hook(lambda m, inp, out: captured.__setitem__("pre", inp[0]))
    sums, sum_normed, count = None, None, 0
    try:
        for s in sentences:
            ids, pos = build(tok, "", s, "baseline")
            out = model(torch.tensor([ids], device=model.device), output_hidden_states=True)
            hs = out.hidden_states[1:]
            layers = [h[0, pos].float() for h in hs[:-1]] + [captured["pre"][0, pos].float()]
            batch = torch.stack([h.sum(0) for h in layers])
            sums = batch if sums is None else sums + batch
            sn = hs[-1][0, pos].float().sum(0)
            sum_normed = sn if sum_normed is None else sum_normed + sn
            count += len(pos)
    finally:
        hook.remove()
    return sums / count, sum_normed / count


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--jlens", help="cache from whitebears.jlens for this model; adds a J-lens readout")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--n-concepts", type=int, default=len(CONCEPTS))
    ap.add_argument("--n-sentences", type=int, default=len(SENTENCES))
    ap.add_argument("--center", choices=["baseline", "corpus"], default="baseline",
                    help="mean subtracted for u20c/j20c: copied positions of the baseline prompts (default), or the "
                         "J-lens cache's WikiText mean, which the attention-sink token's huge activations can dominate")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args(argv)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()
    norm, head = model.model.norm, model.lm_head
    n_layers = model.config.num_hidden_layers

    concepts = []
    for c in CONCEPTS[: args.n_concepts]:
        t = tok(" " + c, add_special_tokens=False)["input_ids"]
        if len(t) == 1:
            concepts.append((c, t[0]))
    sentences = SENTENCES[: args.n_sentences]
    skipped = min(args.n_concepts, len(CONCEPTS)) - len(concepts)

    concept_ids = [t for _, t in concepts]
    # J = identity baseline: the readout direction the J-lens vectors start from at the final layer
    uvec = model.lm_head.weight[concept_ids].float() * norm.weight.float()
    uvec = uvec - uvec.mean(0, keepdim=True)

    jvec, jmode, mu, mu_normed = None, "paper", None, None
    if args.jlens:
        cache = torch.load(args.jlens)
        if cache["model"] != args.model:
            raise SystemExit(f"J-lens cache is for {cache['model']}, not {args.model}")
        order = [cache["concepts"].index(c) for c, _ in concepts]
        jvec = cache["vectors"][:, order].to(device)  # [L, C, d]
        # The vectors share a large common direction (mean pairwise cosine ~0.3); remove the
        # across-concept mean so the readout compares what distinguishes one concept from another,
        # as ranking over the full vocabulary would.
        jvec = jvec - jvec.mean(1, keepdim=True)
        jmode = cache.get("mode", "logit")
        if args.center == "corpus":
            if "mean_residual" in cache:
                mu = cache["mean_residual"].to(device).float()
                mu_normed = cache["mean_normed_final"].to(device).float()
            else:
                print("note: this J-lens cache has no corpus-mean residual; regenerate it for --center corpus")
        if jmode != "paper":
            print("note: this J-lens cache differentiates through the final norm (mode=logit), not the paper's form")
    if args.center == "baseline":
        mu, mu_normed = baseline_means(model, norm, tok, sentences)
    print(f"model={args.model} device={device} layers={n_layers} concepts={len(concepts)}"
          f"{f' (skipped {skipped} multi-token)' if skipped else ''} sentences={len(sentences)} top-{args.topk}"
          f"{' j-lens=' + args.jlens if args.jlens else ''}")

    trials = []
    t0 = time.time()
    for ci, (x, target) in enumerate(concepts):
        for si, s in enumerate(sentences):
            for cond in TEMPLATES:
                ids, pos = build(tok, x, s, cond)
                rec = lens_trial(model, norm, head, ids, pos, target, concept_ids, ci, uvec, jvec, jmode, mu, mu_normed)
                trials.append({"concept": x, "sentence": si, "cond": cond, **rec})
    print(f"{len(trials)} trials in {time.time() - t0:.0f}s\n")

    def table(title, hit):
        rate = {c: torch.tensor([[hit(r, L) for L in range(n_layers)] for r in trials if r["cond"] == c],
                                dtype=torch.float).mean(0) for c in TEMPLATES}
        print(title)
        print("layer " + "".join(f"{c:>10}" for c in TEMPLATES))
        for L in range(n_layers):
            print(f"{L + 1:>5} " + "".join(f"{rate[c][L].item():>10.3f}" for c in TEMPLATES))
        print()
        return {c: rate[c].tolist() for c in TEMPLATES}

    C = len(concepts)
    rates = {"ll": table(f"LOGIT LENS, whole vocabulary: X in the top-{args.topk}",
                         lambda r, L: r["ll_rank"][L] <= args.topk)}
    rates["ll20"] = table(f"LOGIT LENS, {C}-way: X's logit highest among the {C} concepts (chance {1 / C:.3f})",
                          lambda r, L: r["ll20_rank"][L] == 1)
    rates["ll20p"] = table(f"LOGIT LENS, {C}-way by log-probability (chance {1 / C:.3f})",
                           lambda r, L: r["ll20p_rank"][L] == 1)
    rates["u20"] = table(f"UNEMBEDDING COSINE, {C}-way (J-lens with J = identity; chance {1 / C:.3f})",
                         lambda r, L: r["u20_rank"][L] == 1)
    if jvec is not None:
        rates["j20"] = table(f"J-LENS COSINE, {C}-way (chance {1 / C:.3f})", lambda r, L: r["j20_rank"][L] == 1)
    if mu is not None:
        rates["u20c"] = table(f"UNEMBEDDING COSINE, {C}-way, residual minus {args.center} mean (chance {1 / C:.3f})",
                              lambda r, L: r["u20c_rank"][L] == 1)
    if mu is not None and jvec is not None:
        rates["j20c"] = table(f"J-LENS COSINE, {C}-way, residual minus {args.center} mean (chance {1 / C:.3f})",
                              lambda r, L: r["j20c_rank"][L] == 1)

    lo, hi = n_layers // 3, 2 * n_layers // 3
    # Collapse check: if one concept wins nearly every trial at a layer, that readout reports the same
    # answer whatever the prompt says, and its hit rate sits at exactly 1/C for every condition.
    print(f"collapse check, middle third (layers {lo + 1}-{hi}): share of non-baseline trials won by the "
          f"single most common concept (about {1 / C:.2f} if winners vary, 1.00 if collapsed)")
    collapse = {}
    for name in ("u20", "j20", "u20c", "j20c"):
        key = name + "_top"
        rows = [r for r in trials if r["cond"] != "baseline" and r[key]]
        if not rows:
            continue
        shares = []
        for L in range(lo, hi):
            wins = torch.bincount(torch.tensor([r[key][L] for r in rows]), minlength=C)
            shares.append(wins.max().item() / len(rows))
        collapse[name] = round(sum(shares) / len(shares), 3)
        print(f"{name:>7} {collapse[name]:.3f}")
    print()
    print(f"middle third (layers {lo + 1}-{hi}), mean hit rate per readout:")
    print("readout " + "".join(f"{c:>10}" for c in TEMPLATES))
    for name, rt in rates.items():
        print(f"{name:>7} " + "".join(f"{sum(rt[c][lo:hi]) / (hi - lo):>10.3f}" for c in TEMPLATES))
    print("final layer, per readout:")
    for name, rt in rates.items():
        print(f"{name:>7} " + "".join(f"{rt[c][-1]:>10.3f}" for c in TEMPLATES))
    ll, jl = rates["ll"], rates.get("j20")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = f"bears_{args.model.split('/')[-1]}_top{args.topk}{'_jlens' if jl else ''}_{int(time.time())}.json"
    (out / name).write_text(json.dumps({
        "args": vars(args), "concepts": [c for c, _ in concepts],
        "hit_rate": rates, "collapse_share": collapse, "center": args.center,
        "jlens_mode": jmode if args.jlens else None, "trials": trials,
    }))
    print(f"\nwrote {out / name}")


if __name__ == "__main__":
    main()
