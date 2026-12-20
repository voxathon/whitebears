"""
scheduler.py: producer-controlled delayed delivery of attention outputs.

Drop-in for the residual update of an attention sublayer:

    h = h + attn_out                      # usual
    delivered, diag = sched(attn_out, h)  # this module
    h = h + delivered

At each position t a router picks a delay k in {0..k_max} and the message
computed at t is added into the residual stream of position t+k. Each message
is delivered exactly once (dropped only past the end of the sequence).
Collisions sum; an empty slot delivers zero (identity through the sublayer).

Two code paths that must agree under identical routing:
  forward(...)  parallel, whole sequence, used for teacher-forced training
  step(...)     incremental, one token at a time, ring buffer of k_max+1 slots

Routing is hard in the forward pass. In training mode the backward pass uses a
straight-through estimator (optionally Gumbel-softmax). delay_override replaces
the router entirely (oracle or fixed-delay baselines); no gradient reaches the
router then.

Message modes:
  "attn"   the attention output itself (main line, comparable to Knupp et al.)
  "resid"  a learned message W_send @ h
  "const"  one frozen nonzero vector: timing-only channel

Non-producer positions (producer_mask False) either deliver synchronously
("sync", k = 0) or send nothing ("drop").
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class SchedulerState:
    buffer: torch.Tensor  # [B, K, D] pending deliveries, slot (ptr + j) % K arrives j steps from now
    ptr: int = 0


class DelayScheduler(nn.Module):
    def __init__(
        self,
        d_model: int,
        k_max: int = 8,
        n_loops: int = 1,
        message: str = "attn",
        sync_bias: float = 0.0,
        gumbel: bool = False,
        tau: float = 1.0,
    ):
        super().__init__()
        if message not in ("attn", "resid", "const"):
            raise ValueError(f"unknown message mode {message!r}")
        self.d_model = d_model
        self.k_max = k_max
        self.K = k_max + 1
        self.message = message
        self.gumbel = gumbel
        self.tau = tau

        self.router = nn.Linear(d_model, self.K)
        nn.init.zeros_(self.router.weight)
        with torch.no_grad():
            self.router.bias.zero_()
            self.router.bias[0] = sync_bias  # >0 starts the router synchronous, useful for retrofits

        # loop-index signal for shared weights in a looped model
        self.loop_emb = nn.Embedding(n_loops, d_model) if n_loops > 1 else None
        if self.loop_emb is not None:
            nn.init.zeros_(self.loop_emb.weight)

        if message == "resid":
            self.send = nn.Linear(d_model, d_model, bias=False)
        if message == "const":
            g = torch.Generator().manual_seed(0)
            v = torch.randn(d_model, generator=g)
            self.register_buffer("const_vec", v / v.norm() * math.sqrt(d_model))

    # ------------------------------------------------------------------ pieces

    def _router_input(self, resid: torch.Tensor, loop_index: int | None) -> torch.Tensor:
        if self.loop_emb is not None and loop_index is not None:
            return resid + self.loop_emb.weight[loop_index]
        return resid

    def _message(self, attn_out: torch.Tensor, resid: torch.Tensor) -> torch.Tensor:
        if self.message == "attn":
            return attn_out
        if self.message == "resid":
            return self.send(resid)
        return self.const_vec.to(attn_out.dtype).expand_as(attn_out)

    def _route(self, resid, producer_mask, loop_index, delay_override, non_producer):
        """Returns weights w [..., K] (hard one-hot forward), chosen delays idx [...], logits [..., K]."""
        logits = self.router(self._router_input(resid, loop_index))
        K = self.K

        if delay_override is not None:
            if (delay_override < 0).any() or (delay_override > self.k_max).any():
                raise ValueError("delay_override outside [0, k_max]")
            idx = delay_override.long()
            w = F.one_hot(idx, K).to(resid.dtype)
        else:
            if self.training:
                z = logits.float()  # noise and softmax in fp32 so low-precision models route the same way
                if self.gumbel:
                    u = torch.rand_like(z).clamp_(1e-9, 1 - 1e-9)
                    z = z - torch.log(-torch.log(u))
                # decide on z itself, as eval decides on logits: softmax can round distinct logits into a tie
                idx = z.argmax(-1)
                soft = F.softmax(z / self.tau, dim=-1)
                hard = F.one_hot(idx, K).to(soft.dtype)
                w = (hard - soft.detach() + soft).to(resid.dtype)  # straight-through
            else:
                idx = logits.argmax(-1)
                w = F.one_hot(idx, K).to(resid.dtype)

        if producer_mask is not None:
            pm = producer_mask.bool()
            if non_producer == "sync":
                fallback = F.one_hot(torch.zeros_like(idx), K).to(w.dtype)
                fill_idx = 0
            elif non_producer == "drop":
                fallback = torch.zeros_like(w)
                fill_idx = -1
            else:
                raise ValueError(f"unknown non_producer policy {non_producer!r}")
            w = torch.where(pm[..., None], w, fallback)
            idx = torch.where(pm, idx, torch.full_like(idx, fill_idx))
        return w, idx, logits

    # ---------------------------------------------------------------- parallel

    def forward(
        self,
        attn_out: torch.Tensor,  # [B, T, D]
        resid: torch.Tensor,  # [B, T, D] residual the router reads
        producer_mask: torch.Tensor | None = None,  # [B, T] bool
        loop_index: int | None = None,
        delay_override: torch.Tensor | None = None,  # [B, T] long
        non_producer: str = "sync",
    ):
        B, T, D = attn_out.shape
        w, idx, logits = self._route(resid, producer_mask, loop_index, delay_override, non_producer)
        m = self._message(attn_out, resid)

        out = torch.zeros_like(m)
        arrivals = torch.zeros(B, T, device=m.device, dtype=w.dtype)
        for k in range(self.K):
            if k >= T:
                break
            contrib = m * w[..., k : k + 1]
            if k == 0:
                out = out + contrib
                arrivals = arrivals + w[..., 0].detach()
            else:
                out = out + F.pad(contrib[:, : T - k], (0, 0, k, 0))
                arrivals = arrivals + F.pad(w[:, : T - k, k].detach(), (k, 0))

        # Cost from the routing actually used: hard value forward, straight-through gradient in
        # training, and no router gradient under delay_override (w carries none there).
        # Reductions in fp32: fp16 overflows past 65,504 producers per batch.
        pm = producer_mask.float() if producer_mask is not None else torch.ones_like(w[..., 0], dtype=torch.float32)
        n = pm.sum().clamp_min(1.0)
        sync_cost = (w[..., 0].float() * pm).sum() / n
        # Soft expectation, diagnostic only: it reflects the router even when an override bypasses it.
        sync_prob = (F.softmax(logits.float(), dim=-1)[..., 0].detach() * pm).sum() / n

        sent = (idx >= 0) & (idx + torch.arange(T, device=idx.device) < T)
        diag = {
            "delays": idx,  # [B, T], -1 where nothing was sent
            "logits": logits,
            "arrivals": arrivals,  # [B, T] deliveries landing at each position
            "sync_cost": sync_cost,  # fraction of producers delivering at k = 0
            "sync_prob": sync_prob,
            "dropped": ((idx >= 0) & ~sent).sum(),  # tensor; .item() only when logging (avoids a CUDA sync)
        }
        return out, diag

    # ------------------------------------------------------------- incremental

    def init_state(self, batch: int, device=None, dtype=torch.float32) -> SchedulerState:
        return SchedulerState(torch.zeros(batch, self.K, self.d_model, device=device, dtype=dtype), 0)

    @torch.no_grad()
    def step(
        self,
        state: SchedulerState,
        attn_t: torch.Tensor,  # [B, D]
        resid_t: torch.Tensor,  # [B, D]
        producer_t: torch.Tensor | None = None,  # [B] bool
        loop_index: int | None = None,
        delay_override_t: torch.Tensor | None = None,  # [B] long
        non_producer: str = "sync",
    ):
        """Decode-time path. Eval only; no gradients."""
        w, idx, logits = self._route(resid_t, producer_t, loop_index, delay_override_t, non_producer)
        m = self._message(attn_t, resid_t)
        K, p = self.K, state.ptr
        for k in range(K):
            state.buffer[:, (p + k) % K] += m * w[:, k : k + 1]
        out = state.buffer[:, p].clone()
        state.buffer[:, p].zero_()
        state.ptr = (p + 1) % K
        return out, {"delays": idx, "logits": logits}
