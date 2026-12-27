# Railway · can a useful answer survive a change of plan?

At an unused switch, two otherwise identical railways receive opposite reports. The same diversion later sends both trains through that switch. Can the model predict **both** destinations? Immediately before the diversion, can it still answer from the unused switch itself?

[Open the pilot replay locally](runs/railway_cpu/replay.html) after pulling the branch. It shows the first matched pair, with one slider for the two histories. Bars are actual terminal probabilities. The route diagram comes from the switch settings. [Pilot scores](runs/railway_cpu/scores.csv) cover 128 pairs.

## Run

Start with the CPU pilot settings on your GPU. Remove `--save` to keep only metrics and replays.

```sh
uv run python -m whitebears.railway --views sealed --arms sync shuffle uniform --width 32 --nodes 10 --loops 4 --train-hops 3 --terminals 4 --steps 1200 --seeds 0 1 2 3 4 --save --out runs/railway_small
```

For a larger matched experiment, change the output directory for each objective. Run groups sequentially. Adding `--resume` to the identical command skips completed groups and restarts any interrupted group from its seed. Resume requires the same configuration, PyTorch version and CPU thread count.

```sh
uv run python -m whitebears.railway --views sealed open --arms sync lag heads shuffle uniform --seeds 0 1 2 --loss random --depth 128 --save --out runs/railway_random
uv run python -m whitebears.railway --views sealed open --arms sync lag heads shuffle uniform --seeds 0 1 2 --loss final --depth 128 --save --out runs/railway_final
```

A short plumbing check:

```sh
uv run python -m whitebears.railway --steps 2 --batch 4 --eval-batch 8 --width 16 --loops 4 --depth 16
uv run python -m pytest -q src/whitebears/test_railway.py
```

## What the model sees

Each random DAG has binary junctions, terminal IDs and an active path of a chosen length. The generator plants an alternate branch with its own switch, a detour to the original terminal, and a distractor. Junction slots, left/right assignments, terminal labels, fork location and remaining edges vary. Three spare junctions are needed, so use at least 67 nodes to test 64-hop paths. An independent pointer walk computes targets and route lengths. Training receives only destination cross-entropy.

This is a **graph attention** experiment. Each junction has a persistent residual and attends to the two possible next stops. Topology is compiled into the attention connections and terminal IDs have fixed embeddings during an episode. The readout selects the departure junction. That makes a departure change a change of read address. It also lets us read a different junction without fitting a probe. This design supplies a spatial inductive bias and removes the need to learn graph parsing. Neither condition tests memorization of the topology itself.

* **Sealed** initializes the residuals from the switches once. Only sparse absolute switch reports enter after initialization. No ground truth switch array is carried by the model in this condition.
* **Open** adds the current switch embeddings every step, including after updates. Both conditions preserve residuals and queues across edits. The open arm also changes the amount of residual input, so treat it as an access control with a scale confound.

One iteration passes information back one edge before any additional delay. Inactive edges can be shortcuts. Selected route length is a difficulty variable, not a strict lower bound on computation. No auxiliary loss uses terminal labels, path lengths or event types.

The `sync`, `lag` and `heads` arms use zero, one and head-index-modulo-bin-count delays. `learned` uses hard per-junction, per-head choices and straight-through gradients. `shuffle` trains a second model with complete learned schedules cyclically reassigned to other graphs. It automatically includes learned and uses donor schedules at evaluation, so it costs two models. `uniform` independently samples delays at every step. All use the existing differentiable depth queue. Collisions sum, and messages in flight survive updates.

## Time and tests

Let L be `--loops`. One **training episode lasts 3L iterations**. Each training batch draws its initial route lengths from 1 through `--train-hops` and mixes cases. The first edit opportunity follows L loops. In 65% of batches there is another after 2L. The default random objective samples one unannounced readout in the latter half of each of the three spans. Final-only supervises just loop 3L on the same graph stream. The number of supervised observations changes along with the timing. No objective explicitly scores stability or recovery.

| Question | Where to look |
|---|---|
| Does more compute help longer paths? | Per-group `curves.csv` contains accuracy and NLL at every loop. `frontier.csv` gives the longest tested path at ≥95% for each loop, or zero. Gaps between tested lengths are unmeasured. |
| Does the model hold an answer? | `hold` rows in root `scores.csv` give accuracy at L, 3L and final depth. Survival requires remaining correct every subsequent loop, conditional on being correct at 3L. |
| Does it adapt selectively? | Compare active, multi-switch and departure edits against inactive, redundant and reconverging routes. `end_acc` is measured L ticks after the event. `restored` follows the subsequent return to the original route, or continued observation for irrelevant changes. |
| How fast does it respond? | `first_hit` counts the first correct tick in the window, conditional on a hit. `censored_latency` charges misses window length + 1. `first_streak` measures consecutive correct ticks from the first hit. `regained` conditions on losing an answer after a hit. |
| Can it recover after a shock? | Residual and pending queue trials perturb the state after L ticks with Gaussian noise scaled by `--shock` times each example's RMS per tensor. `damaged` counts immediate errors where the clean model was correct before and after. Recovery is measured only on those examples. Check that denominator. |
| Did it remember the unused switch? | In `latent_G`, report B after L ticks, issue a distractor halfway through the wait, then divert through B after G more ticks. Restore the route after 4L further ticks. G is L or depth − 3L. The longer episode therefore spans depth + 3L ticks. |

For the latent test the control confirms B's initial setting instead of changing it. Other observations and external schedules match exactly. `local_pair` checks both terminal predictions when reading B immediately before diversion. `paired_acc` checks both from departure after L ticks, `paired_if_local` restricts that check to locally correct pairs. `paired_2x` and `paired_4x` allow longer. `pre_diversion` checks both original predictions right before diversion. Null means no eligible examples. A local success can coexist with a stale upstream prediction. It does not identify why the upstream circuit failed.

Open any group's `replay.html` offline to inspect the longest paired trial. The script also saves `examples.json`, a training log and optional final weights. For a full run use the root scores to compare the same seeds across arms. Treat seeds as replication units.

## Sealed CPU pilot

One exploratory seed, 10 junctions, 4 terminals, 1–3 training hops, width 32, four heads, L = 4, evaluation depth 64. The first command reproduces the setup with `--device cpu --seeds 0` and a new output directory. The recorded runs used PyTorch 2.16.0+cpu with OMP_NUM_THREADS=1. Arm groups were trained separately and evaluated together from the final weights.

| Arm | Both correct after a 4-loop wait | B locally correct on both after 52 | Both correct from departure after 52 | Same, with 16 response loops |
|---|---:|---:|---:|---:|
| Sync | 98.44% | 74.22% | 23.44% | 25.00% |
| Learned | 88.28% | 64.06% | 11.72% | 13.28% |
| Shuffle | 80.47% | 52.34% | 12.50% | 14.84% |
| Uniform | 49.22% | 12.50% | 0.78% | 0.78% |

All columns except the last use four response loops where applicable. Sync had 95 locally correct long-wait pairs, but only 29 of those were correct at departure after diversion. Extra processing alone did little to restore performance. Ordinary drift is also present, with only 53.91% correct on both original routes just before the long-wait diversion. No general ranking follows from this seed.
