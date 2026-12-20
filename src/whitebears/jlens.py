"""
jlens.py: J-lens vectors in probe form, following "Verbalizable Representations Form a Global
Workspace in Language Models" (Gurnee et al., 2026).

The paper's J-lens matrix at layer l is the averaged Jacobian between residual streams
    J_l = E_{t, t' >= t, prompt} [ d h_final,t' / d h_l,t ]
over pretraining-like text, read out as lens(h_l) = softmax(W_U norm(J_l h_l)): normalization and
unembedding come AFTER the averaged Jacobian. With an RMSNorm of gain g, norm(z) = g * z / rms(z),
and the rms is shared by every token, so token u's score is proportional to
    <g * W_U[u], J_l h_l> = <J_l^T (g * W_U[u]), h_l>.
The J-lens vector is v_l[u] = J_l^T w_u with w_u = g * W_U[u].

We never build J_l. For token u, with h_final the PRE-norm final residual:
    S = sum over positions t' of <w_u, h_final,t'>
    dS / d h_l,t = sum_{t' >= t} J_{t',t}^T w_u        (causality zeroes t' < t)
so one backward pass gives the vector at every layer and source position; averaging over t and
prompts gives v_l[u]. At the final layer only t' = t contributes, so v_final[u] = w_u exactly,
which the tests check.

--mode logit instead differentiates the actual output logit, which folds the final norm's
Jacobian into the average: a reasonable probe of first-order influence on logits, but not the
paper's definition. It is kept for comparison.

The cache also stores each layer's corpus-mean residual, so readouts can subtract it: middle-layer
residuals carry a few very large shared directions that otherwise dominate every cosine.

--split-check estimates the vectors on two disjoint halves of the corpus and prints their cosine
per layer, so unstable directions show up before anything is read into them.

Usage (writes a cache the bear script loads):
    uv run python -m whitebears.jlens --model Qwen/Qwen2.5-1.5B-Instruct --prompts 200 --split-check
    uv run python -m whitebears.jlens --set replication      # fresh concepts for the replication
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


def readout_weights(model, token_ids, mode):
    """w_u per token: g * W_U[u] (paper) or W_U[u] (logit mode, where the norm is differentiated)."""
    W = model.lm_head.weight[token_ids].float()
    if mode == "paper":
        W = W * model.model.norm.weight.float()
    return W  # [n_tokens, d]


def jlens_vectors(model, token_ids, id_batches, mode="paper", log_every=25, return_means=False):
    """id_batches: iterable of LongTensor [1, T]. Returns v [n_layers, n_tokens, d_model] in fp32.
    With return_means, also returns the corpus-mean residual per layer, means [n_layers, d] (last row:
    pre-norm final residual) and mean_normed [d] (normalized final residual), for centering readouts."""
    n_layers, d = model.config.num_hidden_layers, model.config.hidden_size
    acc = torch.zeros(n_layers, len(token_ids), d, dtype=torch.float32, device=model.device)
    mean_acc = torch.zeros(n_layers, d, dtype=torch.float32, device=model.device)
    mean_normed_acc = torch.zeros(d, dtype=torch.float32, device=model.device)
    W = readout_weights(model, token_ids, mode).to(model.device)
    captured = {}
    hook = model.model.norm.register_forward_hook(lambda m, inp, out: captured.__setitem__("pre", inp[0]))
    count, t0 = 0, time.time()
    try:
        for i, ids in enumerate(id_batches):
            ids = ids.to(model.device)
            emb = model.get_input_embeddings()(ids).detach().requires_grad_(True)  # params frozen
            out = model(inputs_embeds=emb, output_hidden_states=True)
            mids = list(out.hidden_states[1:n_layers])  # outputs of layers 1..n-1, fed onward unchanged
            pre = captured["pre"]  # output of the last layer, before the final norm
            normed = out.hidden_states[n_layers]
            last = pre if mode == "paper" else normed
            with torch.no_grad():
                for L, h in enumerate(mids + [pre]):
                    mean_acc[L] += h[0].float().mean(0)
                mean_normed_acc += normed[0].float().mean(0)
            for h in mids + [last]:
                h.retain_grad()
            for j in range(len(token_ids)):
                for h in mids + [last]:
                    h.grad = None
                S = (last[0].float() * W[j]).sum()
                S.backward(retain_graph=j < len(token_ids) - 1)
                for L, h in enumerate(mids + [last]):
                    acc[L, j] += h.grad[0].float().mean(0)
            count += 1
            if log_every and (i + 1) % log_every == 0:
                print(f"  {i + 1} prompts ({time.time() - t0:.0f}s)", flush=True)
    finally:
        hook.remove()
    n = max(count, 1)
    if return_means:
        return acc / n, mean_acc / n, mean_normed_acc / n
    return acc / n


def main(argv=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .bears import CONCEPTS
    from .replication import CORPUS, REP_CONCEPTS

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--prompts", type=int, default=200)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--mode", choices=["paper", "logit"], default="paper")
    ap.add_argument("--split-check", action="store_true", help="also report agreement between corpus halves")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--set", choices=["main", "replication"], default="main",
                    help="concept list: the original 20, or the 20 fresh replication concepts")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args(argv)

    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    names = REP_CONCEPTS if args.set == "replication" else CONCEPTS
    concepts = [(c, tok(" " + c, add_special_tokens=False)["input_ids"]) for c in names]
    concepts = [(c, t[0]) for c, t in concepts if len(t) == 1]
    if args.set == "replication" and len(concepts) != len(names):
        ap.error("Every replication concept must tokenize as a single token")
    token_ids = [t for _, t in concepts]
    print(f"model={args.model} device={device} mode={args.mode} concepts={len(concepts)} "
          f"prompts={args.prompts} seq_len={args.seq_len}")
    texts = corpus_texts(args.prompts)
    batches = [tok(t, add_special_tokens=False, return_tensors="pt")["input_ids"][:, : args.seq_len] for t in texts]
    batches = [b for b in batches if b.shape[1] >= 16]

    if args.split_check:
        half = len(batches) // 2
        va, ma, na = jlens_vectors(model, token_ids, batches[:half], args.mode, return_means=True)
        vb, mb, nb = jlens_vectors(model, token_ids, batches[half:], args.mode, return_means=True)
        wa, wb = half / len(batches), (len(batches) - half) / len(batches)
        v, means, mean_normed = va * wa + vb * wb, ma * wa + mb * wb, na * wa + nb * wb
        cos = torch.nn.functional.cosine_similarity(va, vb, dim=-1)  # [L, C]
        ca, cb = va - va.mean(1, keepdim=True), vb - vb.mean(1, keepdim=True)
        ccos = torch.nn.functional.cosine_similarity(ca, cb, dim=-1)
        print(f"\nsplit-half agreement ({half} vs {len(batches) - half} prompts), mean over concepts:")
        print("layer   raw cos   centered cos   worst centered")
        for L in range(cos.shape[0]):
            print(f"{L + 1:>5} {cos[L].mean():>9.3f} {ccos[L].mean():>14.3f} {ccos[L].min():>16.3f}")
    else:
        v, means, mean_normed = jlens_vectors(model, token_ids, batches, args.mode, return_means=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    suffix = "_replication" if args.set == "replication" else ""
    path = out / f"jlens_{args.model.split('/')[-1]}_{args.mode}_p{len(batches)}{suffix}.pt"
    torch.save({"model": args.model, "mode": args.mode, "concepts": [c for c, _ in concepts],
                "corpus": CORPUS, "dtype": str(model.dtype), "device": device,
                "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
                "revision": getattr(model.config, "_commit_hash", None),
                "token_ids": token_ids, "vectors": v.cpu(), "mean_residual": means.cpu(),
                "mean_normed_final": mean_normed.cpu(), "prompts": len(batches), "seq_len": args.seq_len}, path)
    print(f"wrote {path}  shape {tuple(v.shape)}")


if __name__ == "__main__":
    main()
