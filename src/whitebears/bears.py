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

With --jlens, a second readout uses J-lens vectors (see jlens.py): at each layer, the cosine between
the residual and every concept's J-lens vector, best over copied positions. A J-lens hit means the
instructed concept ranks first among all concepts (chance 1/20).

Every trial's per-layer target rank, log-prob, J-lens rank and cosine are saved, so trials can be
compared pairwise instead of only through hit-rate thresholds.

Usage:
    uv run python -m whitebears.jlens                                   # once per model
    uv run python -m whitebears.bears --jlens runs/jlens_Qwen2.5-1.5B-Instruct_p200.pt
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
    user = TEMPLATES[cond].format(x=x, s=s)
    text = tok.apply_chat_template([{"role": "user", "content": user}], add_generation_prompt=True,
                                   tokenize=False)
    prefix = tok(text, add_special_tokens=False)["input_ids"]
    body = tok(s, add_special_tokens=False)["input_ids"]
    ids = list(prefix) + body
    # hidden state at position i predicts token i+1, so the positions that write the copy are
    # len(prefix)-1 .. len(ids)-2; skip the first, which still sits on the template's header token
    positions = list(range(len(prefix), len(ids) - 1))
    return ids, positions


@torch.no_grad()
def lens_trial(model, norm, head, ids, positions, target, concept_ids, jvec=None, jidx=None):
    """Per layer: logit-lens rank (1 = top) and log-prob of the target, best over copied positions;
    with J-lens vectors, the target's rank among all concepts by cosine and its cosine."""
    out = model(torch.tensor([ids], device=model.device), output_hidden_states=True)
    hs = out.hidden_states[1:]  # one per layer; the last is already final-normed in HF Llama/Qwen2
    rec = {"ll_rank": [], "ll_logprob": [], "j_rank": [], "j_cos": []}
    for i, h in enumerate(hs):
        x = h[0, positions]
        xl = norm(x) if i < len(hs) - 1 else x
        logp = head(xl).float().log_softmax(-1)  # [P, V]
        tl = logp[:, target]
        rank = (logp > tl[:, None]).sum(-1) + 1  # rank of the target at each position
        rec["ll_rank"].append(int(rank.min()))
        rec["ll_logprob"].append(round(float(tl.max()), 4))
        if jvec is not None:
            v = jvec[i]  # [C, d]
            cos = torch.nn.functional.cosine_similarity(x.float()[:, None, :], v[None, :, :], dim=-1)  # [P, C]
            best = cos.max(0).values  # [C], best position per concept
            rec["j_rank"].append(int((best > best[jidx]).sum()) + 1)
            rec["j_cos"].append(round(float(best[jidx]), 4))
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--jlens", help="cache from whitebears.jlens for this model; adds a J-lens readout")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--n-concepts", type=int, default=len(CONCEPTS))
    ap.add_argument("--n-sentences", type=int, default=len(SENTENCES))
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

    jvec = None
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
    print(f"model={args.model} device={device} layers={n_layers} concepts={len(concepts)}"
          f"{f' (skipped {skipped} multi-token)' if skipped else ''} sentences={len(sentences)} top-{args.topk}"
          f"{' j-lens=' + args.jlens if args.jlens else ''}")

    trials = []
    t0 = time.time()
    for ci, (x, target) in enumerate(concepts):
        for si, s in enumerate(sentences):
            for cond in TEMPLATES:
                ids, pos = build(tok, x, s, cond)
                rec = lens_trial(model, norm, head, ids, pos, target, [t for _, t in concepts], jvec, ci)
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

    ll = table(f"LOGIT LENS: fraction of trials with X in the top-{args.topk} at some copied position",
               lambda r, L: r["ll_rank"][L] <= args.topk)
    jl = None
    if jvec is not None:
        jl = table(f"J-LENS: fraction of trials where X has the highest cosine of all {len(concepts)} concepts "
                   f"(chance {1 / len(concepts):.3f})", lambda r, L: r["j_rank"][L] == 1)

    print("final layer, logit lens: " + "  ".join(f"{c} {ll[c][-1]:.3f}" for c in TEMPLATES))
    if jl is not None:
        best = max(range(n_layers), key=lambda L: jl["focus"][L] - jl["baseline"][L])
        print(f"J-lens layer with the largest focus-minus-baseline gap ({best + 1}): "
              + "  ".join(f"{c} {jl[c][best]:.3f}" for c in TEMPLATES))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = f"bears_{args.model.split('/')[-1]}_top{args.topk}{'_jlens' if jl else ''}_{int(time.time())}.json"
    (out / name).write_text(json.dumps({
        "args": vars(args), "concepts": [c for c, _ in concepts],
        "logit_lens_hit_rate": ll, "jlens_hit_rate": jl, "trials": trials,
    }))
    print(f"\nwrote {out / name}")


if __name__ == "__main__":
    main()
