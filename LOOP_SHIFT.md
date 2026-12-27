# Does delayed attention keep a tied transformer doing useful work?

A learned head can put a message into the future. It can also put it **past the readout**. These two uses make different predictions about what happens if we move the message again.

In a small CPU pilot, the models cared much more about **which messages made the deadline** than about the exact delivery times of messages arriving before it. A constant one-loop delay nearly tied learned routing at the trained depth. The learned model lost accuracy under extra loops, and its query representations had *lower* effective rank than synchronous attention. This is weak evidence for a general remedy for collapse.

![Mean test accuracy and effective rank by recurrence depth](runs/loop_shift_cpu/late.svg)

## Reproduce the pilot

From the repository root, run the following one-line command. The default device is CUDA when available. The pilot used CPU, one OpenMP thread, PyTorch 2.16.0+cpu and fresh random data at every step. Hardware, thread count and PyTorch version can affect hard routing decisions. In PowerShell set `$env:OMP_NUM_THREADS = "1"` before running for the closest match.

```sh
uv run python -m whitebears.loop_shift --device cpu --tasks late --seeds 0 1 2 --steps 1000 --width 48 --batch 32 --eval-batch 512 --loops 6 --depth 64 --symbols 6 --out runs/late_reproduction
```

There are 256 independent pairs in each evaluation draw. The cue first appears on loop 4. The loss supervises only loop 6. Depths 7–64 continue the same trajectory, with no further cues or training. Each checkpoint comes from a fixed training step. The pilot combined separately executed arm groups using identical seeds and data streams. Repeated learned runs reproduced the shared metrics exactly. Only the compact [seed scores](runs/loop_shift_cpu/scores.csv), [paired comparisons](runs/loop_shift_cpu/paired.csv) and plot are checked in.

| Arm | Loop 6 | Loop 12 | Loop 64 | Query rank at 6 | Erase cost at 6, pp |
|---|---:|---:|---:|---:|---:|
| sync | 79.75% | 76.63% | 38.15% | 11.05 | 0 |
| clock | 80.27% | 78.32% | 39.52% | 11.00 | 0 |
| lag | 99.93% | 91.80% | 23.11% | 9.47 | 0.20 |
| heads | 96.35% | 85.48% | 24.35% | 10.95 | 15.30 |
| learned | 100.00% | 94.34% | 51.56% | 8.39 | 2.99 |
| shuffle | 91.60% | 90.95% | 26.30% | 11.67 | 21.22 |
| inject | 88.28% | 86.59% | 59.64% | 13.89 | 0 |

These are unweighted means over three seeds. Learned loop-64 accuracy ranged from 27.3% to 65.0%. Input reinjection had the best mean at 64. Chance is 1/6 for a uniform guess, but a model that knows the two candidate values can reach 50% without using the cue. Fresh samples can overlap training examples in this finite task. This measures in-distribution accuracy and depth extrapolation, not generalization to unseen algorithms.

### What did the router actually learn?

On average, 32.2% of learned head emissions were scheduled past loop 6. Replay the learned model with its own learned weights, forcing different delay choices at inference. Each intervention starts from the original inputs, so changes can propagate through later messages.

| Forced replay | Fraction of all routes changed | Mean accuracy loss, percentage points |
|---|---:|---:|
| Borrow an unrelated example's complete schedule | varies | 33.72 |
| Borrow only when donor and recipient disagree about making the deadline | 13.49% | 33.79 |
| Shuffle delivery times among on-time messages, preserving every deadline decision | 15.50% | 0.07 |

For the last intervention we permute eligible examples separately at each loop, position and head. This preserves the exact delay histogram and leaves all late routes untouched. The middle intervention preserves the total number of on-time deliveries but can change the delay histogram. These contrasts suggest a learned gate at the readout boundary. They do not isolate the effect of timing during training. Forcing routes also cuts off adaptation to earlier changes, and the two interventions affect different locations. A follow-up should train with **unannounced, randomized readout depths** to see whether this mechanism survives a moving deadline.

## Larger runs

Start with the sealed task, which removes a shortcut in the pilot. In the open task the query can simply reread the table after seeing the cue. With `--seal`, it can attend only to itself from the cue onward. Previously scheduled messages still arrive. The query may carry both candidates in its residual, so a queue is never required by construction.

```sh
uv run python -m whitebears.loop_shift --tasks late --seal --seeds 0 1 2 3 4 --steps 3000 --save --out runs/late_sealed
uv run python -m whitebears.loop_shift --tasks late --seeds 0 1 2 3 4 --steps 3000 --out runs/late_open
uv run python -m whitebears.loop_shift --tasks pointer compose --hops 3 --teach-hops --seeds 0 1 2 3 4 --out runs/hops_supervised
uv run python -m whitebears.loop_shift --tasks pointer compose --hops 3 --seeds 0 1 2 3 4 --out runs/hops_final
```

Each command runs all seven arms. To screen a smaller set, add `--arms sync lag shuffle`, which also trains learned as the source of shuffle's routes. Default runs use 128 channels, four heads, delays 0–3, eight trained loops and 64 evaluation loops. AdamW uses learning rate 0.0005, gradient norm clipping at 1 and full precision. Reduce `--batch` or `--eval-batch` for memory, keeping both even and at least four. The learned/shuffle pair trains in lockstep. The other arms run separately. Add `--resume` to the same command to skip completed groups. An interrupted group starts over. Use a fresh output directory after changing code.

A quick pipeline check and the relevant tests:

```sh
uv run python -m whitebears.loop_shift --steps 2 --width 32 --batch 8 --eval-batch 16 --loops 4 --depth 8
uv run python -m pytest -q src/whitebears/test_loop_shift.py src/whitebears/test_scheduler.py
```

### Tasks and donor pairs

Table cells contain a key, value and table identity. A final query position holds the start key or ordered pair of candidates. A causal mask prevents the table from reading the query. The target is never embedded. All tables are permutations, so changing the input to a fixed composition always changes the answer.

* **pointer** applies the same random permutation repeatedly. A donor has the same table and a different start. Short cycles permit shortcuts. Always compare against simply predicting the initial key.
* **compose** alternates two independent random permutations, starting with A. A donor has the same two tables and a different start. The order is fixed. The task does not require parsing instructions.
* **late** asks for one of two candidate lookups. A random binary cue is added once to the query after half the trained loops. Donors share both keys and cue, with the two candidate values exchanged in the table. No pre-cue state can identify which candidate was selected from the cue.

For pointer and compose, `--teach-hops` adds the mean intermediate cross-entropy to final loss. Hop j is supervised at floor(j × trained loops / hops) using the same readout. Compare this separately. In a seed-0 two-hop composition check (width 64, six loops, six symbols, batch 48, 2,000 steps), sync scored 16.0% with final loss alone and 100% with intermediate supervision. A model that never learned the task provides little evidence about recurrent collapse. In a separate sealed pilot with the six-loop settings above, seed 0 learned reached 60.5% and sync 52.5%. Rereading is a serious confound.

### Mechanics

This is a depth-only variant of White Bears. No next-token speculation, KV-cache changes or overlap kernels are involved. One pre-LN block from `toy.py` repeats. At each token position and head, route the raw attention output emitted on loop r to loop r+k. Sum collisions, concatenate arriving heads and apply the shared bias-free output projection once. An empty slot contributes zero. The MLP consumes the updated residual. Gradients flow through pending slots. The queue starts empty and continues intact during depth extrapolation. Messages beyond a readout cannot influence that readout.

| Arm | Intervention |
|---|---|
| sync | k = 0 for every emission |
| clock | Sync plus a learned loop embedding, cycled beyond trained depth |
| lag | k = 1 everywhere |
| heads | Head j uses j modulo (maximum delay + 1) |
| learned | Linear router on the normalized pre-attention residual, hard argmax with straight-through softmax gradients |
| shuffle | Separate model trained on another pair's whole learned schedule, randomly reassigned every batch with no self or partner donors |
| inject | Sync plus the initial input divided by the square root of trained depth before each subsequent loop |

Shared parameters start identically. Training data and permutation generators are separate. Clock and learned have extra parameters. Shuffle matches learned delay counts, empty slots and collisions across the batch and preserves temporal correlations within schedules. Unlike replay it can adapt its weights to the reassignment. Use the same seed for paired contrasts. The experiment matches update counts and examples, not wall time or total FLOPs.

### Reading a run

* `scores.csv` records raw accuracy fractions and intervention metrics. `paired.csv` gives learned minus each baseline within seed, with the sample SD across seeds. A negative NLL difference favors learned. Treat seeds as the replication unit.
* Per-task SVGs show accuracy and effective rank. Per-arm CSVs give every loop, including normalized update size, residual RMS, lag-one and lag-two query cosine, last-query attention Jensen–Shannon divergence, output entropy, head delay histograms, mean within-head delay entropy, empty bins, collisions and deadline misses. Entropies use natural logs. In sealed mode the query map becomes a point mass after the cue by design.
* Rank is exp(entropy of normalized centered covariance eigenvalues), computed for all positions, query states and query updates. Changes in rank can reflect compression into answer classes. High lag-two similarity with low lag-one similarity suggests checking for oscillation. High rank or continued movement alone earns no credit.
* Erase and swap modify only pending slots halfway through the run, just before the cue on late. Residuals at the cut remain unchanged. Compare donor accuracy and donor-minus-true logit margin against **erasure**. A corrupted prediction can move toward the donor just by losing confidence. For learned, subsequent routing can adapt. For shuffle the forced schedule stays fixed.
* The primary outcome is accuracy at trained depth. Check paired NLL, improvement from halfway, and mean accuracy over the last eight extra loops. Require useful additional computation on tasks the baseline learns, across seeds, before attributing gains to avoiding premature convergence. This experiment does not measure diversity of free-running text generation.

Background: [Knupp et al., Async Attention](https://arxiv.org/abs/2612.13771). This experiment studies recurrent dynamics independently of decode latency.
