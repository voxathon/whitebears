# Can a frozen block use an old answer when a new cue arrives?

Run from the checkout containing the weights.

    uv run --no-sync python -m whitebears.surprise --device cuda

This reads completed sealed late-cue jobs in `runs/night` from [overnight](OVERNIGHT.md) with `--keep`. The result is **runs/surprise/surprise.zip**. All networks stay frozen, including routers and donors. The only fits are offline affine probes. Jobs cache separately by weights, source, runtime and settings. Rerun as training finishes. For the older [loop_shift](LOOP_SHIFT.md) format use `--run runs/late_sealed --out runs/surprise_legacy` on a run with `--save --seal`. The score archives alone contain no weights.

For a smaller run use `--ages 8 32 256 --fit 512 --test 256 --out runs/surprise_small`. The default ages are 8, 16, 32, 64, 128 and 256. Fit and test use independent generated banks of 1,024 and 512 examples, with adjacent twins in the same bank. Change `--bank` to repeat on another draw. Use the same depth settings for cross-model comparisons because marginal shuffling permutes the donor's full timeline.

## Two tests

In both tests the query loses access to the table after loop 4. Already scheduled messages can arrive. Every test forks exactly the same waiting state, including pending deliveries, into both possible commands. A twin has the two candidate table values exchanged but identical keys and original cue. The main score requires all four predictions to be right across two commands and two twins. The scoring unit is the twin pair. Each pair counts once.

**Choose** withholds the original cue. The model waits without it until the specified age. It then sees either familiar cue exactly once. The original output head must report the corresponding table value after four more updates. Age 4 is the ordinary task and provides a positive control. This directly tests a trained behavior under a new delay. The waiting state differs from the state reached after answering.

**XOR** gives the original cue on time. At the specified age, after an answer already exists, the two original cue embeddings are reused as new commands to keep or invert the low bit of the correct original answer. The first cue is independent of the second. Use only pairs whose original answers have opposite parity. This gives the following targets for a pair whose first answer is even.

| | Keep | Invert |
|---|---:|---:|
| Original example | 0 | 1 |
| Exchanged table | 1 | 0 |

The old network was never taught this convention. One affine probe is fitted on both commands together, with a single set of weights and no command ID as a separate input. A purely additive response of the form `f(old) + g(command)` cannot solve all four cases. The difference in scores between twins would have to reverse sign with the command. That makes a successful quartet evidence of usable interaction features. A random nonlinear block can generate those too. This test cannot establish that the model intentionally executes XOR, that the old answer is the only internal route to the bit, or that a subsequent layer actually uses those features.

## Reading the tables

Start with `states.csv` for each seed. Check native accuracy at the nominal horizon before interpreting late failures. `native` and `fresh` read the full original answer from the ordinary history before the second command. The fresh probe receives the same normalized features as the output head. `candidate_both` uses two separate affine probes on the waiting history before the first cue, requiring both candidate values correct per example. `rms` and `waiting_rms` measure query size in the two histories.

`cos_young` compares ordinary states to their nominal-horizon directions. At age t with t/4 and t/2 also sampled, `cos_secants` compares displacements over those consecutive intervals. `linear_error` is the RMS error from predicting the last state as h(t/2) + 2 × (h(t/2) − h(t/4)), divided by the actual RMS displacement over the last interval. A constant-velocity trajectory has cosine one and error zero for nonzero motion.

`scores.csv` contains individual checkpoints, with seed averages in `means.csv` and `state_means.csv`. Scores are fractions. Rows measure the instant after command addition, one update later and after the normal response budget (four updates with the overnight defaults). The immediate raw quartet is an additive negative control. At step zero the three distinct input conditions are recorded once each.

| Prefix | What is available to the reader |
|---|---|
| native | Original head, only for the familiar choice task |
| raw | One affine probe on the final query residual |
| norm | One affine probe after the original final LayerNorm, itself nonlinear |
| delta | One affine probe on the change since immediately after command injection |

The delta reader has access to two times. A readable change can remain buried in a large residual. A high delta score alone cannot show that the updated state is easy to read. The probes use the [collapse audit](COLLAPSE.md) ridge fit. Each is fitted separately by checkpoint, task, intervention, age and response step. The live `*_early_quartet` columns reuse the earliest fit at the same response step. No test labels are used for fitting. XOR's `both_missed` counts eligible test pairs where the original native head got both full answers wrong immediately before intervention. Divide `*_solved_missed` by that count for conditional success. A zero denominator gives no estimate. Use individual rows for this calculation.

## Interventions

| Mode | Change for the short response window |
|---|---|
| live | Ordinary trained execution |
| empty | Remove pending messages once and continue normally |
| sync | Keep pending deliveries and force all new messages immediate |
| replay | Force the schedule from the same history continuing without the new command |
| radius | Preserve direction and set each query's RMS to the early fit-bank median before adding the command |
| louder | Multiply the command by the fit-bank ratio of current to early median RMS, shared by all examples |
| radius_replay, louder_replay | Apply the same size intervention with the no-command schedule |
| random, radius_random, louder_random | Replace the response block with a freshly initialized block and use that same no-command schedule |

The early reference is loop 4 for Choose and 8 for XOR. Compare random controls to their **replay** counterparts to hold routing fixed. Random controls retain the trained prefix, input embeddings, pending messages and final normalization. There is one random initialization per training seed. Binary and matched-drop policies also re-enable suppressed messages under sync. Externally scheduled controls keep the same draws across command forks. The static schedule retains its initial decision. Legacy clocks and repeated query injection continue as trained. The reduced query-only recurrence is tested against the original full model.

## CPU pilot

I ran the defaults on all 18 [small CPU replicas](runs/collapse_cpu/pilot.py), separately from the CUDA checkpoints. The [state measurements](runs/surprise_cpu/states.csv) include every sampled age. The [summary](runs/surprise_cpu/summary.csv) records quartet fractions after four response updates. Numbered columns show the live trajectory. Columns named for an intervention are measured at age 256. The native columns refer to Choose, and the raw, delta and missed columns refer to XOR.

Five checkpoints scored over 90% on the original task at loop 8. They are the five rows below. Every one failed all native Choose quartets when the first cue arrived after 256 loops. All 18 checkpoints failed all live XOR quartets at that age, both on raw state and on change. Those zeros are strict four-way scores, not per-example accuracy.

| Training and seed | Choose on time | XOR at 8, raw | XOR at 256, raw after radius reset | Same with schedule replay | Random block with same reset and replay |
|---|---:|---:|---:|---:|---:|
| Fixed learned 0 | 96.5% | 6.6% | 17.9% | 20.5% | 17.2% |
| Fixed learned 1 | 100% | 29.8% | 24.5% | 20.5% | 14.6% |
| Fixed shuffle 0 | 96.5% | 2.6% | 22.5% | 22.5% | 19.9% |
| Fixed shuffle 1 | 85.9% | 4.0% | 17.2% | 17.2% | 10.6% |
| Variable sync 0 | 100% | 58.3% | 93.4% | 93.4% | 59.6% |

For fixed learned seed 1 at 256, the original answer scored 19.7% with the native head and 97.9% with a fresh normalized probe. Among 151 opposite-parity pairs, 92 had both original answers wrong. Scaling the new cue by about 56× let an affine probe on the four-step change solve 48 of those 92 quartets, while the final raw state probe solved zero. With routing held fixed, the change probe solved 47 with the trained response block and 15 with its random replacement. This suggests that a new input can affect the update even when the accumulated residual obscures the effect.

The comparison is exploratory. On variable sync seed 0, the amplified-cue change probe scored 96.7% with **either** response block. A probe trained on nonlinear features can look extremely capable even when the weights producing those features are random. Use the native choice test for direct behavioral evidence and keep the random controls alongside the probe results.
