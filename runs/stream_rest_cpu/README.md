# Does practice at waiting preserve useful history?

Seed 0 on CPU. Each condition uses the same standard-library docstrings, batch order, 400 updates, 76,800 training targets per model, 256-byte validation prefixes, and mean reset interval of 512 bytes. Both start from the same initialization within each arm. Run from the repository root.

    uv run --no-sync python -m whitebears.stream --profile pilot --device cpu --arms shuffle sync lag --rest 0 --out runs/plain
    uv run --no-sync python -m whitebears.stream --profile pilot --device cpu --arms shuffle sync lag --rest 64 --out runs/wait
    uv run --no-sync python -m whitebears.stream_fork --run runs/plain --count 1 --ticks 2048
    uv run --no-sync python -m whitebears.stream_fork --run runs/wait --count 1 --ticks 2048

The second condition adds 13,230 silent updates per lane to 9,600 ordinary ticks, plus a waiting loss at 394 window boundaries. These are matched text budgets with different compute and supervision. The repeated byte at a chunk boundary is scored after silence before being fed in. Both conditions reset the same lanes at the same boundaries.

## Main test

After 2,048 silent ticks, the machine reads the next real byte. We measure how well it predicts the byte after that. The history cost is the additional BPB if we rotate the whole pre-arrival machine across the batch while keeping the incoming byte and target unchanged. Positive values mean that the original history helped. Each resumption measurement scores 64 targets. Ordinary text BPB covers 32,768 targets per arm.

| Arm | Training pauses | Text BPB | Resume BPB after 2,048 | History cost after 2,048 |
|---|---:|---:|---:|---:|
| learned | None | 3.4695 | 4.6014 | 0.0000 |
| learned | 0–64 | 3.5410 | 3.7561 | 0.3097 |
| shuffle | None | 3.5118 | 4.8470 | 0.0000 |
| shuffle | 0–64 | 3.5882 | 4.1008 | 0.1998 |
| sync | None | 3.4908 | 4.3840 | 0.0000 |
| sync | 0–64 | 3.5773 | 3.7780 | 0.3715 |
| lag | None | 3.4422 | 5.0282 | 0.0000 |
| lag | 0–64 | 3.5336 | 3.9147 | 0.0372 |

## Second set of prefixes

The fork tool tests 64 other windows per condition outside the first silence test. They are drawn from the same held-out lanes used in the age curve. The learned model's swap cost after 2,048 ticks was effectively zero without pause training and +0.3112 BPB with it. That closely tracks the first set (+0.3097 with pause training).

We also intervened on the pause-trained learned model during the pause alone. At re-entry it went back to its own router.

| During silence | Resume BPB ↓ | History cost |
|---|---:|---:|
| Original | 3.9844 | +0.3112 |
| Clear pending work once at the cut | 3.9908 | +0.3114 |
| Borrow another example's schedules | 3.9882 | +0.2984 |
| Force new messages immediate | 3.9697 | +0.3440 |

History still mattered after disabling new delays during the wait. This does not test whether timing mattered while reading the prefix, or in training. A settled state can carry useful information. A nonzero swap cost does not demonstrate that additional updates kept improving a prediction. Treat this as an exploratory single-seed result.
