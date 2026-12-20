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
A logit lens only reads reliably near the top of a small model, so the summary uses the last third.

Usage:
    uv run python -m whitebears.bears
    uv run python -m whitebears.bears --model Qwen/Qwen2.5-0.5B-Instruct --topk 20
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
def lens_trial(model, norm, head, ids, positions, target, topk):
    out = model(torch.tensor([ids], device=model.device), output_hidden_states=True)
    hs = out.hidden_states[1:]  # one per layer; the last is already final-normed in HF Llama/Qwen2
    hits, probs = [], []
    for i, h in enumerate(hs):
        x = h[0, positions]
        if i < len(hs) - 1:
            x = norm(x)
        logits = head(x).float()
        top = logits.topk(topk, dim=-1).indices
        hits.append(bool((top == target).any()))
        probs.append(logits.softmax(-1)[:, target].max().item())
    return hits, probs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--topk", type=int, default=10)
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
    print(f"model={args.model} device={device} layers={n_layers} concepts={len(concepts)}"
          f"{f' (skipped {skipped} multi-token)' if skipped else ''} sentences={len(sentences)} top-{args.topk}")

    results = {c: {"hits": [], "probs": []} for c in TEMPLATES}
    t0 = time.time()
    for x, target in concepts:
        for s in sentences:
            for cond in TEMPLATES:
                ids, pos = build(tok, x, s, cond)
                h, p = lens_trial(model, norm, head, ids, pos, target, args.topk)
                results[cond]["hits"].append(h)
                results[cond]["probs"].append(p)
    print(f"{len(concepts) * len(sentences) * len(TEMPLATES)} trials in {time.time() - t0:.0f}s\n")

    rate = {c: torch.tensor(results[c]["hits"], dtype=torch.float).mean(0) for c in TEMPLATES}  # [layers]
    print("hit rate by layer (fraction of trials with X in the lens's top-k at some copied position)")
    print("layer " + "".join(f"{c:>10}" for c in TEMPLATES))
    for L in range(n_layers):
        print(f"{L + 1:>5} " + "".join(f"{rate[c][L].item():>10.3f}" for c in TEMPLATES))

    # A logit lens reads mostly noise in a small model's middle layers (the vocabulary basis only
    # settles near the top), so summarize over the last third. A tuned lens or the J-lens would be
    # needed to see the paper's middle-layer workspace band.
    lo, hi = 2 * n_layers // 3, n_layers
    print(f"\nlast third (layers {lo + 1}-{hi}), mean hit rate:")
    summary = {c: round(rate[c][lo:hi].mean().item(), 4) for c in TEMPLATES}
    for c, v in summary.items():
        print(f"  {c:>9} {v:.3f}")
    s = summary
    print("\nchecks against the paper's pattern:")
    print(f"  baseline near zero:        {s['baseline']:.3f}")
    print(f"  mention close to focus:    {s['mention']:.3f} vs {s['focus']:.3f}")
    print(f"  ignore below focus, above baseline: {s['baseline']:.3f} < {s['ignore']:.3f} < {s['focus']:.3f}")
    print(f"  dont suppresses less than ignore:   {s['dont']:.3f} vs {s['ignore']:.3f}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = f"bears_{args.model.split('/')[-1]}_top{args.topk}_{int(time.time())}.json"
    (out / name).write_text(json.dumps({
        "args": vars(args), "concepts": [c for c, _ in concepts],
        "rate_by_layer": {c: rate[c].tolist() for c in TEMPLATES}, "last_third": summary,
    }, indent=1))
    print(f"\nwrote {out / name}")


if __name__ == "__main__":
    main()
