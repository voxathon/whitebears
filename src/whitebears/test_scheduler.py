"""
Run:  python -m pytest -q test_scheduler.py

Covers Road 1 boxes 1 and 2 (parallel == incremental, identical-prefix
causality) plus the plumbing the later boxes rely on: exactly-once delivery,
straight-through gradients, oracle override, and the condition-A key mask.
"""
import itertools

import pytest
import torch

from whitebears.scheduler import DelayScheduler
from whitebears.toy import ToyLM

torch.manual_seed(0)
ATOL = 1e-5


def randomize_router(sched: DelayScheduler, scale=2.0):
    with torch.no_grad():
        sched.router.weight.normal_(0, scale / sched.d_model**0.5)
        sched.router.bias.normal_(0, scale)


def make_model(**sk):
    sk.setdefault("k_max", 4)
    m = ToyLM(vocab=50, d=32, n_layers=3, n_heads=4, max_len=32, async_layers=(1,), sched_kwargs=sk)
    for b in m.blocks:
        if b.sched is not None:
            randomize_router(b.sched)
    return m.eval()


# ---------------------------------------------------------------- box 1


@pytest.mark.parametrize(
    "message,non_producer,use_override",
    list(itertools.product(["attn", "resid", "const"], ["sync", "drop"], [False, True])),
)
def test_scheduler_parallel_matches_incremental(message, non_producer, use_override):
    B, T, D, kmax = 3, 13, 16, 5
    s = DelayScheduler(D, k_max=kmax, message=message).eval()
    randomize_router(s)
    attn, resid = torch.randn(B, T, D), torch.randn(B, T, D)
    pm = torch.rand(B, T) < 0.6
    ov = torch.randint(0, kmax + 1, (B, T)) if use_override else None

    par, diag = s(attn, resid, producer_mask=pm, delay_override=ov, non_producer=non_producer)
    assert (diag["delays"][pm] > 0).any(), "test is vacuous: router never delays"

    st = s.init_state(B)
    inc = []
    for t in range(T):
        o, _ = s.step(st, attn[:, t], resid[:, t], producer_t=pm[:, t],
                      delay_override_t=None if ov is None else ov[:, t], non_producer=non_producer)
        inc.append(o)
    torch.testing.assert_close(par, torch.stack(inc, 1), atol=ATOL, rtol=0)


def test_model_parallel_matches_incremental():
    m = make_model()
    B, T = 4, 20
    idx = torch.randint(0, 50, (B, T))
    pm = torch.rand(B, T) < 0.5
    blocked = torch.zeros(B, T, dtype=torch.bool)
    blocked[:, 3] = True
    par, diags = m(idx, blocked_keys=blocked, producer_mask=pm)
    assert (diags[0]["delays"] > 0).any()
    inc = m.generate_logits_incremental(idx, blocked_keys=blocked, producer_mask=pm)
    torch.testing.assert_close(par, inc, atol=ATOL, rtol=0)


# ---------------------------------------------------------------- box 2


def identical_prefix_batch(p=6, T=18, n=8, vocab=50):
    prefix = torch.randint(0, vocab, (1, p + 1)).expand(n, -1)
    suffix = torch.randint(0, vocab, (n, T - p - 1))
    return torch.cat([prefix, suffix], 1)


def check_identical_prefix(model, p=6):
    idx = identical_prefix_batch(p)
    pm = torch.zeros_like(idx, dtype=torch.bool)
    pm[:, p] = True
    logits, diags = model(idx, producer_mask=pm, non_producer="drop")
    rl = diags[0]["logits"][:, p]  # router logits at the producer
    return (
        torch.allclose(rl, rl[:1].expand_as(rl), atol=ATOL),
        torch.allclose(logits[:, : p + 1], logits[:1, : p + 1].expand(len(idx), -1, -1), atol=ATOL),
    )


def test_identical_prefix_causality():
    router_ok, logits_ok = check_identical_prefix(make_model())
    assert router_ok and logits_ok


def test_identical_prefix_catches_a_leak():
    """The test must have teeth: a router that peeks at the future has to fail it."""

    class Leaky(DelayScheduler):
        def _router_input(self, resid, loop_index):
            return resid + resid.mean(dim=1, keepdim=True)  # whole-sequence mean includes future positions

    m = make_model()
    blk = m.blocks[1]
    leaky = Leaky(blk.sched.d_model, k_max=blk.sched.k_max)
    leaky.load_state_dict(blk.sched.state_dict())
    blk.sched = leaky.eval()
    router_ok, _ = check_identical_prefix(m)
    assert not router_ok


# ---------------------------------------------------------------- plumbing


def test_exactly_once_delivery():
    B, T, D, kmax = 2, 10, 8, 4
    s = DelayScheduler(D, k_max=kmax, message="const").eval()
    ov = torch.randint(0, kmax + 1, (B, T))
    pm = torch.ones(B, T, dtype=torch.bool)
    out, diag = s(torch.zeros(B, T, D), torch.randn(B, T, D), producer_mask=pm, delay_override=ov)
    in_bounds = (ov + torch.arange(T) < T).sum().item()
    assert diag["arrivals"].sum().item() == pytest.approx(in_bounds)
    assert diag["dropped"] == B * T - in_bounds
    # every delivered unit is one copy of the constant vector
    total = out.sum(dim=(0, 1))
    torch.testing.assert_close(total, s.const_vec * in_bounds, atol=1e-4, rtol=0)


def test_straight_through_gradients_reach_router():
    s = DelayScheduler(16, k_max=3, gumbel=True).train()
    randomize_router(s)
    attn = torch.randn(2, 9, 16)
    resid = torch.randn(2, 9, 16)
    out, diag = s(attn, resid)
    (out * torch.randn_like(out)).sum().backward()
    assert s.router.weight.grad is not None and s.router.weight.grad.abs().sum() > 0


def test_override_blocks_router_gradient():
    s = DelayScheduler(16, k_max=3).train()
    attn = torch.randn(2, 9, 16, requires_grad=True)
    out, _ = s(attn, torch.randn(2, 9, 16), delay_override=torch.randint(0, 4, (2, 9)))
    out.sum().backward()
    assert s.router.weight.grad is None or s.router.weight.grad.abs().sum() == 0


def test_sync_cost_is_differentiable():
    s = DelayScheduler(16, k_max=3).train()
    randomize_router(s)
    _, diag = s(torch.randn(2, 9, 16), torch.randn(2, 9, 16))
    diag["sync_cost"].backward()
    assert s.router.weight.grad.abs().sum() > 0


# ---------------------------------------------------------- condition A mask


def test_blocked_key_isolates_payload_without_scheduler():
    m = ToyLM(vocab=50, d=32, n_layers=3, n_heads=4, max_len=32, async_layers=()).eval()
    p, T = 2, 12
    a = torch.randint(0, 50, (1, T))
    b = a.clone()
    b[0, p] = (a[0, p] + 1) % 50
    blocked = torch.zeros(1, T, dtype=torch.bool)
    blocked[0, p] = True
    la, _ = m(a, blocked_keys=blocked)
    lb, _ = m(b, blocked_keys=blocked)
    torch.testing.assert_close(la[:, p + 1 :], lb[:, p + 1 :], atol=ATOL, rtol=0)
    assert not torch.allclose(la[:, p], lb[:, p], atol=ATOL)


def test_oracle_delivery_is_the_only_path_under_condition_a():
    """Payload at p, key blocked, one producer delivering at p+k: positions before p+k cannot see it, p+k can."""
    m = make_model(k_max=6)
    p, k, T = 2, 4, 14
    a = torch.randint(0, 50, (1, T))
    b = a.clone()
    b[0, p] = (a[0, p] + 1) % 50
    blocked = torch.zeros(1, T, dtype=torch.bool)
    blocked[0, p] = True
    pm = torch.zeros(1, T, dtype=torch.bool)
    pm[0, p] = True
    ov = torch.zeros(1, T, dtype=torch.long)
    ov[0, p] = k
    kw = dict(blocked_keys=blocked, producer_mask=pm, delay_override=ov, non_producer="drop")
    la, _ = m(a, **kw)
    lb, _ = m(b, **kw)
    torch.testing.assert_close(la[:, p + 1 : p + k], lb[:, p + 1 : p + k], atol=ATOL, rtol=0)
    assert not torch.allclose(la[:, p + k], lb[:, p + k], atol=ATOL)


# ------------------------------------------------- regressions from review


def test_override_blocks_router_gradient_through_sync_cost():
    s = DelayScheduler(16, k_max=3).train()
    randomize_router(s)
    attn = torch.randn(2, 9, 16, requires_grad=True)
    out, diag = s(attn, torch.randn(2, 9, 16), delay_override=torch.ones(2, 9, dtype=torch.long))
    assert diag["sync_cost"].item() == 0.0  # every message forced to k = 1
    (out.sum() + diag["sync_cost"]).backward()
    assert s.router.weight.grad is None or s.router.weight.grad.abs().sum() == 0
    assert s.router.bias.grad is None or s.router.bias.grad.abs().sum() == 0


def test_sync_cost_matches_actual_routing():
    s = DelayScheduler(16, k_max=4).eval()
    randomize_router(s)
    pm = torch.rand(3, 11) < 0.6
    _, diag = s(torch.randn(3, 11, 16), torch.randn(3, 11, 16), producer_mask=pm)
    actual = (diag["delays"][pm] == 0).float().mean()
    assert diag["sync_cost"].item() == pytest.approx(actual.item())


def test_train_and_eval_route_identically_on_near_ties():
    s = DelayScheduler(4, k_max=1)
    with torch.no_grad():
        s.router.bias.copy_(torch.tensor([0.0, 1e-8]))
    resid = torch.zeros(1, 3, 4)
    s.train()
    _, dtr = s(torch.randn(1, 3, 4), resid)
    s.eval()
    _, dev = s(torch.randn(1, 3, 4), resid)
    assert torch.equal(dtr["delays"], dev["delays"])


@pytest.mark.parametrize("dtype,atol", [(torch.bfloat16, 2e-2), (torch.float16, 2e-2)])
def test_low_precision_parallel_matches_incremental(dtype, atol):
    m = make_model().to(dtype)
    idx = torch.randint(0, 50, (2, 16))
    pm = torch.rand(2, 16) < 0.5
    par, _ = m(idx, producer_mask=pm)
    inc = m.generate_logits_incremental(idx, producer_mask=pm)
    assert inc.dtype == dtype
    torch.testing.assert_close(par.float(), inc.float(), atol=atol, rtol=0)


def _payload_influence(model, p, k, T):
    a = torch.randint(0, 50, (1, T))
    b = a.clone()
    b[0, p] = (a[0, p] + 1) % 50
    blocked = torch.zeros(1, T, dtype=torch.bool)
    blocked[0, p] = True
    pm = torch.zeros(1, T, dtype=torch.bool)
    pm[0, p] = True
    ov = torch.zeros(1, T, dtype=torch.long)
    ov[0, p] = k
    kw = dict(blocked_keys=blocked, producer_mask=pm, delay_override=ov, non_producer="drop")
    la, _ = model(a, **kw)
    lb, _ = model(b, **kw)
    return (la - lb).abs().amax(-1)[0]  # per-position influence


def test_final_block_scheduler_cannot_be_relayed():
    """Scheduler in the last block: the payload reaches exactly p+k and nowhere after it."""
    m = ToyLM(vocab=50, d=32, n_layers=3, n_heads=4, max_len=32, async_layers=(2,), sched_kwargs={"k_max": 6}).eval()
    p, k, T = 2, 3, 14
    infl = _payload_influence(m, p, k, T)
    assert infl[p + k] > ATOL
    assert (infl[p + 1 : p + k] <= ATOL).all() and (infl[p + k + 1 :] <= ATOL).all()


def test_intermediate_block_scheduler_is_relayed():
    """Scheduler mid-stack: an early delivery spreads to later positions through ordinary attention."""
    m = ToyLM(vocab=50, d=32, n_layers=3, n_heads=4, max_len=32, async_layers=(1,), sched_kwargs={"k_max": 6}).eval()
    p, k, T = 2, 1, 14
    infl = _payload_influence(m, p, k, T)
    assert (infl[p + k + 1 :] > ATOL).any()


def test_cost_reductions_survive_fp16_overflow():
    s = DelayScheduler(4).half().eval()
    x = torch.ones(64, 1024, 4, dtype=torch.float16)  # 65,536 producers > fp16 max
    _, diag = s(x, x)
    assert diag["sync_cost"].item() == pytest.approx(1.0)
    assert diag["sync_prob"].item() == pytest.approx(1 / 9, rel=1e-3)
