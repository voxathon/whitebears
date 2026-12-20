"""Enumerate PPM delays on voxathon/whitebears e8cc5aa. No codebook labels.
Run from repo root with uv run python ppm_discovery.py --seed 0
Use --ramp 0 for constant MI. CPU defaults reproduce the pilot.
"""
import argparse
import torch
from whitebears.train import ToyLM, Vocab, make_batch


def run(seed, ramp, steps, device):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    vocab = Vocab(16, 32, 8)
    model = ToyLM(vocab.size, d=128, n_layers=4, n_heads=4, max_len=11,
                  async_layers=(2,), sched_kwargs=dict(k_max=8, message="const")).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    gen = torch.Generator().manual_seed(seed)
    labels = torch.arange(16, device=device)

    def batch(size, rng=gen):
        return make_batch(vocab, size, 8, "announced", True, "A", .5, device, rng)

    @torch.no_grad()
    def evaluate(matched=False):
        model.eval()
        rng = torch.Generator().manual_seed(1701) if matched else gen
        x, _, _, _, producer, blocked, _ = batch(16 * 32, rng)
        if matched:
            x = x[::16].repeat_interleave(16, dim=0)
        x[:, 1] = labels.repeat(32)
        y, diag = model(x, blocked, producer, non_producer="drop")
        delays = diag[0]["delays"][:, 1].reshape(32, 16)
        assert (delays == delays[:1]).all()
        correct = (y[:, 9].argmax(-1) == x[:, 1]).reshape(32, 16)
        slots = delays[0].unique().numel()
        if matched:
            assert (correct.sum(1) <= slots).all()
        print("matched" if matched else "iid", "slots", slots, "acc", correct.float().mean().item(),
              "mapping", delays[0].tolist(), flush=True)

    for step in range(1, steps + 1):
        model.train()
        # 16 producer prefixes, then two receiver examples per forced delay.
        # The producer prefix is fixed except for the payload. Under condition A
        # the receiver sees a constant vector and cannot directly read that payload.
        x, _, _, _, producer, blocked, override = batch(34)
        x[:16, 1] = labels
        x[16:, 1] = 0
        override[16:, 1] = torch.arange(9, device=device).repeat(2)
        y, diag = model(x, blocked, producer, override, "drop")
        # Override bypasses the router for delivery but preserves its raw logits.
        log_p = diag[0]["logits"][:16, 1].log_softmax(-1)
        p = log_p.exp()
        log_q = y[16:, 9].log_softmax(-1)[:, :16].reshape(2, 9, 16).mean(0).T
        ce = -(p * log_q).sum() / 16
        avg = p.mean(0)
        h_slot = -(avg * avg.clamp_min(1e-20).log()).sum()
        h_given = -(p * log_p).sum() / 16
        weight = min(1., step / ramp) if ramp else 1.
        loss = ce - (h_slot - weight * h_given)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        if step in (1, 25, 50, 100, 200, 300, 500, steps):
            print("step", step, "expected CE", ce.item(), flush=True)
            evaluate()
    evaluate(matched=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--ramp", type=int, default=250)
    parser.add_argument("--device", default="cpu")
    run(**vars(parser.parse_args()))
