"""
toy.py: tiny causal LM that hosts DelayScheduler, as a test harness.

Pre-LN transformer, learned positions. Layers listed in `async_layers` route
their attention output through a DelayScheduler instead of adding it directly.
The router reads the pre-attention residual.

`blocked_keys` [B, T] bool masks those positions as keys for every LATER
query in every layer (a position can still attend to itself). That is
condition A: ordinary attention cannot retrieve the payload.

Placement matters under condition A. At k = 0 the payload stays at its own
masked position; any k > 0 lands it at an unmasked position, where attention in
LATER blocks can relay it onward. So a scheduler in an intermediate block lets
a fixed k = 1 solve every recall distance. For the strict timer experiment put
the scheduler in the final block (async_layers=(n_layers - 1,)), where nothing
can relay an early delivery; use an intermediate block to study whether the
model prefers early delivery plus retrieval.

Both a parallel forward and a KV-cached incremental step are provided so the
whole model, not just the scheduler, can be checked for agreement.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .scheduler import DelayScheduler


class Attention(nn.Module):
    def __init__(self, d, n_heads):
        super().__init__()
        self.h = n_heads
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)

    def _split(self, x):
        B, T, D = x.shape
        return x.view(B, T, self.h, D // self.h).transpose(1, 2)  # [B, H, T, hd]

    def forward(self, x, blocked_keys=None):
        B, T, D = x.shape
        q, k, v = (self._split(t) for t in self.qkv(x).chunk(3, dim=-1))
        allow = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()  # [q, k]
        allow = allow.expand(B, T, T)
        if blocked_keys is not None:
            later = torch.ones(T, T, dtype=torch.bool, device=x.device).tril(-1)  # q > k
            allow = allow & ~(blocked_keys[:, None, :] & later)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=allow[:, None])
        return self.proj(y.transpose(1, 2).reshape(B, T, D))

    def step(self, x_t, cache, blocked_t):
        """x_t [B, D]; cache dict with 'k','v' lists; blocked_t [B] bool marks this position as a key to hide later."""
        B, D = x_t.shape
        q, k, v = (t.view(B, self.h, 1, D // self.h) for t in self.qkv(x_t).chunk(3, dim=-1))
        cache["k"].append(k)
        cache["v"].append(v)
        cache["blk"].append(blocked_t)
        K = torch.cat(cache["k"], dim=2)
        V = torch.cat(cache["v"], dim=2)
        blk = torch.stack(cache["blk"], dim=1)  # [B, t+1]
        allow = ~blk
        allow[:, -1] = True  # self is always visible
        y = F.scaled_dot_product_attention(q, K, V, attn_mask=allow[:, None, None, :])
        return self.proj(y.reshape(B, D))


class Block(nn.Module):
    def __init__(self, d, n_heads, scheduler: DelayScheduler | None):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = Attention(d, n_heads)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.sched = scheduler

    def forward(self, h, blocked_keys=None, sched_kw=None):
        a = self.attn(self.ln1(h), blocked_keys)
        diag = None
        if self.sched is not None:
            a, diag = self.sched(a, h, **(sched_kw or {}))
        h = h + a
        return h + self.mlp(self.ln2(h)), diag

    def step(self, h_t, cache, blocked_t, sched_state, sched_kw_t):
        a = self.attn.step(self.ln1(h_t), cache, blocked_t)
        if self.sched is not None:
            a, _ = self.sched.step(sched_state, a, h_t, **sched_kw_t)
        h_t = h_t + a
        return h_t + self.mlp(self.ln2(h_t))


class ToyLM(nn.Module):
    def __init__(self, vocab, d=128, n_layers=4, n_heads=4, max_len=64, async_layers=(2,), sched_kwargs=None):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(max_len, d)
        sk = sched_kwargs or {}
        self.blocks = nn.ModuleList(
            Block(d, n_heads, DelayScheduler(d, **sk) if i in async_layers else None) for i in range(n_layers)
        )
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, idx, blocked_keys=None, producer_mask=None, delay_override=None, non_producer="sync"):
        B, T = idx.shape
        h = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        kw = dict(producer_mask=producer_mask, delay_override=delay_override, non_producer=non_producer)
        diags = []
        for blk in self.blocks:
            h, d = blk(h, blocked_keys, kw)
            if d is not None:
                diags.append(d)
        return self.head(self.ln_f(h)), diags

    @torch.no_grad()
    def generate_logits_incremental(self, idx, blocked_keys=None, producer_mask=None, delay_override=None, non_producer="sync"):
        """Feeds idx one token at a time with KV cache + scheduler ring buffers; returns logits [B, T, V]."""
        B, T = idx.shape
        caches = [{"k": [], "v": [], "blk": []} for _ in self.blocks]
        dtype = self.tok.weight.dtype  # ring buffer must match the residual stream, or bf16/fp16 decode promotes to fp32
        states = [b.sched.init_state(B, idx.device, dtype) if b.sched is not None else None for b in self.blocks]
        out = []
        for t in range(T):
            h = self.tok(idx[:, t]) + self.pos.weight[t]
            blk_t = blocked_keys[:, t] if blocked_keys is not None else torch.zeros(B, dtype=torch.bool, device=idx.device)
            kw = dict(
                producer_t=producer_mask[:, t] if producer_mask is not None else None,
                delay_override_t=delay_override[:, t] if delay_override is not None else None,
                non_producer=non_producer,
            )
            for blk, cache, st in zip(self.blocks, caches, states):
                h = blk.step(h, cache, blk_t, st, kw)
            out.append(self.head(self.ln_f(h)))
        return torch.stack(out, dim=1)
