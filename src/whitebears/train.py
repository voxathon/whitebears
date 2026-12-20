"""
train.py: synthetic recall runs for Road 1 boxes 3-5.

Sequence layout (positions):
    0        interval token INT_D (announced) or GENERIC (hidden interval)
    1        payload token, the only producer
    2..r-1   distractors
    r = 1+D  RECALL token; the model must output the payload here
    r+1..    distractor padding to a fixed length

The receiver is position r, so the oracle delay is exactly D.
Loss is cross-entropy at r only.

Presets (pick with --preset; any flag after it overrides):
    oracle      final block, attn, oracle schedule, condition A        (box 3)
    fixed       same, every delivery at --fixed-k                      (box 3 baseline)
    learned     final block, attn, learned router, condition A         (box 4)
    resid       final block, learned message W_send h, learned router
    ppm         penultimate block, frozen constant message, learned    (box 5)
                router, recall at p + k_max, ceiling min(1, 9/N)
                (--route code fixes delay = payload mod 9 to test the decoder alone;
                 --estimator enum --lambda-mi 1 --confidence-ramp 250 discovers a full code)
    redundancy  intermediate block, attn, learned router, condition C

Placement reasons: in the final block nothing can relay an early delivery, so
a receiver sees only what lands at its own position (timing-only ceiling 2/N).
PPM needs a later attention layer to read the arrival history, hence penultimate.

Conditions: A masks the payload as a key for every later query in every layer;
B does that on a random fraction --b-frac of examples; C masks nothing.

Leakage check for hidden intervals: the per-example correlation between the
chosen delay and the true D should be ~0. Anything clearly above that means
future information is reaching the router.

Usage:
    uv run python -m whitebears.train --preset oracle
    uv run python -m whitebears.train --preset learned --lambda-sync 0.1
    uv run python -m whitebears.train --preset ppm --payload-classes 16
    uv run python -m whitebears.train --preset learned --interval hidden   # leakage control
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .toy import ToyLM

PRESETS = {
    "oracle": dict(block="final", message="attn", route="oracle", cond="A", non_producer="sync"),
    "fixed": dict(block="final", message="attn", route="fixed", cond="A", non_producer="sync"),
    "learned": dict(block="final", message="attn", route="learned", cond="A", non_producer="sync"),
    "resid": dict(block="final", message="resid", route="learned", cond="A", non_producer="sync"),
    "ppm": dict(block="penultimate", message="const", route="learned", cond="A", non_producer="drop", ppm=True),
    "redundancy": dict(block="intermediate", message="attn", route="learned", cond="C", non_producer="sync"),
}


class Vocab:
    def __init__(self, n_payload, n_distract, k_max):
        self.n_payload = n_payload
        self.distract0 = n_payload
        self.int0 = n_payload + n_distract  # INT_1..INT_kmax
        self.generic = self.int0 + k_max
        self.recall = self.generic + 1
        self.size = self.recall + 1
        self.n_distract = n_distract


def make_batch(V: Vocab, B, k_max, interval, ppm, cond, b_frac, device, gen):
    T = 2 + k_max + 1
    if ppm:
        D = torch.full((B,), k_max, dtype=torch.long)  # receiver after every possible arrival
    else:
        D = torch.randint(1, k_max + 1, (B,), generator=gen)
    payload = torch.randint(0, V.n_payload, (B,), generator=gen)
    x = torch.randint(V.distract0, V.distract0 + V.n_distract, (B, T), generator=gen)
    x[:, 0] = V.int0 + D - 1 if interval == "announced" else V.generic
    x[:, 1] = payload
    r = 1 + D
    x[torch.arange(B), r] = V.recall

    producer = torch.zeros(B, T, dtype=torch.bool)
    producer[:, 1] = True
    if cond == "A":
        blocked = producer.clone()
    elif cond == "B":
        blocked = producer & (torch.rand(B, 1, generator=gen) < b_frac)
    else:
        blocked = None
    oracle = torch.zeros(B, T, dtype=torch.long)
    oracle[:, 1] = D
    to = lambda t: None if t is None else t.to(device)
    return to(x), to(payload), to(r), to(D), to(producer), to(blocked), to(oracle)


def block_index(name, n_layers):
    return {"final": n_layers - 1, "penultimate": n_layers - 2, "intermediate": 1}[name]


def pearson(a, b):
    a, b = a.float() - a.float().mean(), b.float() - b.float().mean()
    den = (a.norm() * b.norm()).clamp_min(1e-9)
    return (a @ b / den).item()


def entropy(q):
    return -(q * q.clamp_min(1e-12).log()).sum(-1)


def run(args):
    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    V = Vocab(args.payload_classes, args.distractors, args.k_max)
    T = 2 + args.k_max + 1
    layer = block_index(args.block, args.n_layers)
    model = ToyLM(
        V.size, d=args.d, n_layers=args.n_layers, n_heads=args.n_heads, max_len=T, async_layers=(layer,),
        sched_kwargs=dict(k_max=args.k_max, message=args.message, gumbel=args.gumbel, tau=args.tau,
                          sync_bias=args.sync_bias),
    ).to(device)
    sched = model.blocks[layer].sched
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    amp = torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.bf16)

    ceiling = min(1.0, (args.k_max + 1) / args.payload_classes) if args.ppm else None
    print(f"device={device} layer={layer}/{args.n_layers - 1} vocab={V.size} T={T} params="
          f"{sum(p.numel() for p in model.parameters()):,}")
    if ceiling is not None:
        print(f"timing-only ceiling min(1, {args.k_max + 1}/{args.payload_classes}) = {ceiling:.4f}")

    def forward(batch, train, route=None):
        route = route or args.route
        x, payload, r, D, producer, blocked, oracle = batch
        override = None
        if route == "oracle":
            override = oracle
        elif route == "fixed":
            override = torch.where(producer, torch.full_like(oracle, args.fixed_k), torch.zeros_like(oracle))
        elif route == "code":
            # fixed codebook: delay = payload mod (k_max + 1). Trains only the receiver, so it measures
            # whether the decoder can reach the timing-only ceiling without the router having to learn.
            code = (payload % (args.k_max + 1))[:, None].expand_as(oracle)
            override = torch.where(producer, code, torch.zeros_like(oracle))
        model.train(train)
        with amp:
            logits, diags = model(x, blocked_keys=blocked, producer_mask=producer,
                                  delay_override=override, non_producer=args.non_producer)
        lr = logits[torch.arange(len(x)), r].float()
        loss = F.cross_entropy(lr, payload)
        return loss, lr, diags[0]

    K = args.k_max + 1
    labels = torch.arange(args.payload_classes, device=device)
    matched_ok = args.ppm and args.message == "const" and args.cond == "A"
    prev_mapping = None

    def mi_terms(router_logits, step):
        """-(H(mean p) - beta(t) * mean H(p)): full reward for spreading over slots at once; the reward for
        committing each payload to one slot is ramped in over --confidence-ramp steps after warmup."""
        pr = F.softmax(router_logits.float(), dim=-1)
        t0_ramp = args.warmup_code if args.route == "learned" else 0
        if args.damage_mode == "reset" and args.damage_at and step >= args.damage_at:
            t0_ramp = args.damage_at  # a reset router gets a fresh ramp
        t = step - t0_ramp
        beta = min(1.0, t / args.confidence_ramp) if args.confidence_ramp else 1.0
        return -(entropy(pr.mean(0)) - beta * entropy(pr).mean())

    def enum_loss(step):
        """Exact expected loss over all K delays. Under condition A with a constant message the receiver's
        output for a given delay and context does not depend on the payload, so one receiver pass per
        (delay, context) scores every payload. No straight-through estimate is needed."""
        P, C = args.payload_classes, args.enum_contexts
        x, _, r, _, producer, blocked, override = make_batch(V, P + K * C, args.k_max, args.interval, True,
                                                             args.cond, args.b_frac, device, gen)
        x[:P, 1] = labels
        x[P:, 1] = 0  # invisible to the receiver under condition A
        override[P:, 1] = torch.arange(K, device=device).repeat(C)
        model.train(True)
        with amp:
            logits, diags = model(x, blocked_keys=blocked, producer_mask=producer,
                                  delay_override=override, non_producer=args.non_producer)
        rl = diags[0]["logits"][:P, 1].float()  # override bypasses delivery but keeps the router's logits
        log_p = rl.log_softmax(-1)
        log_q = logits[P:, r[0]].float().log_softmax(-1)[:, :P].reshape(C, K, P).mean(0).T  # [payload, delay]
        ce = -(log_p.exp() * log_q).sum() / P
        sync = log_p.exp()[:, 0].mean()  # exact expected fraction of synchronous deliveries
        return ce + args.lambda_mi * mi_terms(rl, step) + args.lambda_sync * sync

    @torch.no_grad()
    def matched_eval():
        """All payloads against the same distractor contexts, with the real (hard) router. A deterministic
        channel with S used slots gets at most S payloads right per context: asserted."""
        P, C = args.payload_classes, args.matched_contexts
        mg = torch.Generator().manual_seed(1701)
        x, _, r, _, producer, blocked, _ = make_batch(V, C * P, args.k_max, args.interval, True, args.cond,
                                                      args.b_frac, device, mg)
        x = x[::P].repeat_interleave(P, dim=0)
        x[:, 1] = labels.repeat(C)
        model.train(False)
        with amp:
            logits, diags = model(x, blocked_keys=blocked, producer_mask=producer, non_producer=args.non_producer)
        delays = diags[0]["delays"][:, 1].reshape(C, P)
        assert (delays == delays[:1]).all(), "router output differs across contexts with an identical prefix"
        correct = (logits[torch.arange(len(x)), r].argmax(-1) == x[:, 1]).reshape(C, P)
        slots = delays[0].unique().numel()
        assert (correct.sum(1) <= slots).all(), "matched-context accuracy exceeds the slot bound"
        rl = diags[0]["logits"][:P, 1].float()
        pr = F.softmax(rl, dim=-1)
        top2 = rl.topk(2, dim=-1).values
        hard = torch.bincount(delays[0], minlength=K).float() / P
        return {
            "acc": round(correct.float().mean().item(), 4),
            "slots": slots,
            "mapping": delays[0].tolist(),
            "h_marg_hard": round(entropy(hard).item(), 4),
            "h_marg_soft": round(entropy(pr.mean(0)).item(), 4),
            "h_cond": round(entropy(pr).mean().item(), 4),
            "logit_margin": round((top2[:, 0] - top2[:, 1]).mean().item(), 4),
        }

    history = []
    t0 = time.time()
    for step in range(1, args.steps + 1):
        if args.damage_at and step == args.damage_at:
            with torch.no_grad():
                if args.damage_mode == "bias":
                    sched.router.bias[args.damage_slot] -= args.damage_size
                    print(f"step {step}: knocked out slot {args.damage_slot} (router bias -{args.damage_size})")
                else:  # reset: router forgets its code, receiver keeps reading all slots
                    sched.router.weight.zero_()
                    sched.router.bias.zero_()
                    # also drop Adam's moments, or momentum from the old code survives the reset
                    for prm in (sched.router.weight, sched.router.bias):
                        opt.state.pop(prm, None)
                    print(f"step {step}: reset the router to zero (optimizer state cleared)")
        warm = args.route == "learned" and step <= args.warmup_code
        if args.estimator == "enum" and not warm:
            total = enum_loss(step)
        else:
            batch = make_batch(V, args.batch, args.k_max, args.interval, args.ppm, args.cond, args.b_frac,
                               device, gen)
            loss, _, diag = forward(batch, train=True, route="code" if warm else None)
            total = loss
            if warm and args.warmup_imitate:
                # Teach the router the codebook too, so it leaves warmup already using all slots.
                code = batch[1] % (args.k_max + 1)
                total = total + F.cross_entropy(diag["logits"][:, 1].float(), code)
            if args.route == "learned" and not warm:
                total = total + args.lambda_sync * diag["sync_cost"]
                if args.lambda_mi:
                    total = total + args.lambda_mi * mi_terms(diag["logits"][:, 1], step)
        opt.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % args.eval_every == 0 or step == args.steps:
            with torch.no_grad():
                eb = make_batch(V, args.eval_batch, args.k_max, args.interval, args.ppm, args.cond, args.b_frac,
                                device, gen)
                in_warmup = args.route == "learned" and step <= args.warmup_code
                eloss, elog, ediag = forward(eb, train=False, route="code" if in_warmup else None)
                x, payload, r, D, producer, *_ = eb
                acc = (elog.argmax(-1) == payload).float().mean().item()
                chosen = ediag["delays"][:, 1]
                rec = {
                    "step": step,
                    "loss": round(eloss.item(), 4),
                    "acc": round(acc, 4),
                    "delay_eq_D": round((chosen == D).float().mean().item(), 4),
                    "corr_delay_D": None if args.ppm else round(pearson(chosen, D), 4),
                    "sync_frac": round(ediag["sync_cost"].item(), 4),
                    "delay_hist": torch.bincount(chosen.clamp_min(0), minlength=args.k_max + 1).tolist(),
                    "eval_route": "code" if in_warmup else args.route,
                }
                if matched_ok:
                    m = matched_eval()  # always the learned router, also during warmup
                    m["changed"] = (None if prev_mapping is None else
                                    round(sum(a != b for a, b in zip(m["mapping"], prev_mapping)) / len(prev_mapping), 4))
                    prev_mapping = m["mapping"]
                    rec["matched"] = m
                history.append(rec)
                extra = f" ceiling={ceiling:.3f}" if ceiling is not None else ""
                extra += " [warmup: code route]" if in_warmup else ""
                used = sum(1 for c in rec["delay_hist"] if c > 0)
                if ceiling is not None:
                    extra += f" slots_used={used} slot_ceiling={min(1.0, used / args.payload_classes):.3f}"
                print(f"step {step:6d} loss {rec['loss']:.4f} acc {rec['acc']:.3f}{extra} "
                      f"delay==D {rec['delay_eq_D']:.3f} corr {rec['corr_delay_D']} sync {rec['sync_frac']:.3f} "
                      f"hist {rec['delay_hist']} ({time.time() - t0:.0f}s)")
                if "matched" in rec:
                    m = rec["matched"]
                    print(f"         matched acc {m['acc']:.4f} slots {m['slots']} changed {m['changed']} "
                          f"H_marg {m['h_marg_hard']:.3f}/{m['h_marg_soft']:.3f} H_cond {m['h_cond']:.3f} "
                          f"margin {m['logit_margin']:.2f} mapping {m['mapping']}")

    final = history[-1]
    if ceiling is not None and final["acc"] > ceiling:
        se = math.sqrt(ceiling * (1 - ceiling) / args.eval_batch) if ceiling < 1 else 0.0
        if final["acc"] > ceiling + 3 * se:
            print(f"WARNING: accuracy {final['acc']:.3f} exceeds the timing-only ceiling {ceiling:.3f} "
                  f"by more than 3 standard errors: look for an unintended pathway")
    if args.interval == "hidden" and final["corr_delay_D"] is not None and abs(final["corr_delay_D"]) > 0.1:
        print(f"WARNING: |corr(delay, D)| = {abs(final['corr_delay_D']):.3f} with a hidden interval: possible leakage")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = f"{args.preset}_{args.interval}_N{args.payload_classes}_k{args.k_max}_s{args.seed}_{int(time.time())}.json"
    (out / name).write_text(json.dumps({"args": vars(args), "ceiling": ceiling, "history": history}, indent=1))
    print(f"wrote {out / name}")
    return history


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preset", choices=sorted(PRESETS), required=True)
    p.add_argument("--block", choices=["final", "penultimate", "intermediate"])
    p.add_argument("--message", choices=["attn", "resid", "const"])
    p.add_argument("--route", choices=["oracle", "fixed", "learned", "code"])
    p.add_argument("--cond", choices=["A", "B", "C"])
    p.add_argument("--non-producer", choices=["sync", "drop"])
    p.add_argument("--b-frac", type=float, default=0.5, help="condition B: fraction of examples with the payload key masked")
    p.add_argument("--interval", choices=["announced", "hidden"], default="announced")
    p.add_argument("--fixed-k", type=int, default=1)
    p.add_argument("--k-max", type=int, default=8)
    p.add_argument("--payload-classes", type=int, default=32)
    p.add_argument("--distractors", type=int, default=32)
    p.add_argument("--d", type=int, default=128)
    p.add_argument("--n-layers", type=int, default=4)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--eval-batch", type=int, default=2048)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lambda-sync", type=float, default=0.0, help="weight on the fraction of synchronous deliveries")
    p.add_argument("--lambda-mi", type=float, default=0.0,
                   help="learned route: weight on payload-delay mutual information (counters slot collapse)")
    p.add_argument("--warmup-code", type=int, default=0,
                   help="learned route: train this many steps on the fixed codebook first, so the receiver can read every slot")
    p.add_argument("--warmup-imitate", action="store_true",
                   help="during --warmup-code, also train the router to output the codebook delays")
    p.add_argument("--estimator", choices=["st", "enum"], default="st",
                   help="learned router gradient: straight-through, or exact enumeration over all delays "
                        "(ppm, condition A, const message only)")
    p.add_argument("--enum-contexts", type=int, default=2, help="enum: distractor contexts per delay per step")
    p.add_argument("--confidence-ramp", type=int, default=0,
                   help="ramp the commit-to-one-slot part of the MI term in over this many steps (0 = constant)")
    p.add_argument("--matched-contexts", type=int, default=32, help="contexts in the matched-context evaluation")
    p.add_argument("--damage-at", type=int, default=0, help="knock out one slot at this step to test recovery")
    p.add_argument("--damage-mode", choices=["bias", "reset"], default="bias",
                   help="bias: push one slot's router bias down; reset: zero the router, keep the receiver")
    p.add_argument("--damage-slot", type=int, default=0)
    p.add_argument("--damage-size", type=float, default=10.0, help="amount subtracted from that slot's router bias")
    p.add_argument("--gumbel", action="store_true")
    p.add_argument("--tau", type=float, default=1.0)
    p.add_argument("--sync-bias", type=float, default=0.0)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="runs")
    args = p.parse_args(argv)
    preset = PRESETS[args.preset]
    for key in ("block", "message", "route", "cond", "non_producer"):
        if getattr(args, key) is None:
            setattr(args, key, preset[key])
    args.ppm = preset.get("ppm", False)
    if args.ppm and args.block == "final":
        p.error("ppm in the final block can only distinguish arrival-at-own-position (ceiling 2/N); use penultimate")
    if args.estimator == "enum" and not (args.ppm and args.message == "const" and args.cond == "A"
                                          and args.route == "learned"):
        p.error("--estimator enum needs the ppm preset with const message, condition A and the learned route")
    if not 0 <= args.damage_slot <= args.k_max:
        p.error("--damage-slot must be within [0, k_max]")
    if not 0 <= args.fixed_k <= args.k_max:
        p.error("--fixed-k must be within [0, k_max]")
    return args


def main(argv=None):
    run(parse(argv))


if __name__ == "__main__":
    main()
