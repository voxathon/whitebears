"""
jlens.py: J-lens vectors in probe form, following "Verbalizable Representations Form a Global
Workspace in Language Models" (Gurnee et al., 2026).

The paper's J-lens matrix at layer l is the averaged Jacobian
    J_l = E_{t, t' >= t, prompt} [ d h_final,t' / d h_l,t ]
over pretraining-like text, read out as lens(h_l) = softmax(W_U norm(J_l h_l)). The rows of
W_U J_l are the J-lens vectors, one per vocabulary token; a token's score is about <v_tok, h_l>.

We only need the vectors for a handful of target tokens, so we never build J_l. For token u:
    S = sum over positions t' of logit_t'[u]
    dS / d h_l,t = sum_{t'} (d logit_t'[u] / d h_l,t) = sum_{t' >= t} J_{t',t}^T W_U[u]
(causality zeroes t' < t), so one backward pass gives that token's vector at every layer and every
source position. Averaging over t and over prompts gives v_l[u]. The logit already includes the
final norm, so this is the first-order effect on the output logit, as in the paper. The paper's
exact readout normalization is not stated; we read scores as cosines, which the paper names as an
option for the probe form.

Usage (writes a cache the bear script loads):
    uv run python -m whitebears.jlens --model Qwen/Qwen2.5-1.5B-Instruct --prompts 200
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch


def corpus_texts(n, min_chars=600, seed=0):
    """Pretraining-like text: long paragraphs from WikiText-103, streamed."""
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=10_000)
    out = []
    for row in ds:
        t = row["text"].strip()
        if len(t) >= min_chars and not t.startswith("="):
            out.append(t)
            if len(out) >= n:
                break
    return out


def jlens_vectors(model, tok, token_ids, texts, seq_len=128, log_every=25):
    """Returns v [n_layers, n_tokens, d_model] (fp32): J-lens vectors for token_ids at every layer."""
    n_layers, d = model.config.num_hidden_layers, model.config.hidden_size
    acc = torch.zeros(n_layers, len(token_ids), d, dtype=torch.float32, device=model.device)
    count = 0
    head = model.lm_head
    t0 = time.time()
    for i, text in enumerate(texts):
        ids = tok(text, add_special_tokens=False, return_tensors="pt")["input_ids"][:, :seq_len].to(model.device)
        if ids.shape[1] < 16:
            continue
        # parameters are frozen, so start the graph at the embeddings
        emb = model.get_input_embeddings()(ids).detach().requires_grad_(True)
        out = model(inputs_embeds=emb, output_hidden_states=True)
        hs = out.hidden_states[1 : n_layers + 1]  # layer outputs; HF feeds these same tensors onward
        # hs[-1] is post final-norm in HF Qwen2/Llama; logits = lm_head(hs[-1])
        for h in hs[:-1]:
            h.retain_grad()
        final = hs[-1]
        final.retain_grad()
        logits = head(final)  # [1, T, V]
        for j, u in enumerate(token_ids):
            for h in hs:
                h.grad = None
            logits[0, :, u].float().sum().backward(retain_graph=j < len(token_ids) - 1)
            for L in range(n_layers - 1):
                acc[L, j] += hs[L].grad[0].float().mean(0)
            # the last layer's own output: its gradient is just the final-norm-inclusive readout
            acc[n_layers - 1, j] += final.grad[0].float().mean(0)
        count += 1
        if log_every and (i + 1) % log_every == 0:
            print(f"  {i + 1}/{len(texts)} prompts ({time.time() - t0:.0f}s)", flush=True)
    return acc / max(count, 1)


def main(argv=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .bears import CONCEPTS

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--prompts", type=int, default=200)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args(argv)

    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)  # gradients flow to activations only

    concepts = [(c, tok(" " + c, add_special_tokens=False)["input_ids"]) for c in CONCEPTS]
    concepts = [(c, t[0]) for c, t in concepts if len(t) == 1]
    print(f"model={args.model} device={device} concepts={len(concepts)} prompts={args.prompts} seq_len={args.seq_len}")
    texts = corpus_texts(args.prompts)
    v = jlens_vectors(model, tok, [t for _, t in concepts], texts, args.seq_len)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"jlens_{args.model.split('/')[-1]}_p{args.prompts}.pt"
    torch.save({"model": args.model, "concepts": [c for c, _ in concepts], "token_ids": [t for _, t in concepts],
                "vectors": v.cpu(), "prompts": len(texts), "seq_len": args.seq_len}, path)
    print(f"wrote {path}  shape {tuple(v.shape)}")


if __name__ == "__main__":
    main()
