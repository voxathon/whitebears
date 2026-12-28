# Can the answer still be read after the model gets it wrong?

The [surprise instruction experiments](SURPRISE.md) test whether the recurrent block can combine retained information with a later cue.

From the checkout with the original weights, run the following.

    uv run --no-sync python -m whitebears.collapse --device cuda

This reads completed sealed late-cue jobs under `runs/night` from an [overnight run](OVERNIGHT.md) with `--keep`. It fits small probes without changing the networks. Repeat the command as more jobs finish. Each completed audit is cached by checkpoint bytes, job, code, runtime and options. Results go to **runs/collapse/collapse.zip**. The archive contains CSV tables and a manifest, with no model weights. Training directories are read-only. Keep separate output directories for separate runs.

The earlier [loop_shift](LOOP_SHIFT.md) battery with `--save --seal` also works.

    uv run --no-sync python -m whitebears.collapse --device cuda --run runs/late_sealed --out runs/collapse_legacy

Both commands require the original training directory. The overnight share archive contains no weights. Railway and open-table jobs have different information paths and are excluded.

## What we measure

For the default eight-loop setup the table closes after loop 4, the cue arrives at 5, and the intervention boundary is after 8. The variable-horizon jobs use the same reference tick even though their training losses occur at 6–16. After sealing, only the query's own value projection and pending deliveries can enter its attention update. The audit captures the original prefix and runs this reduced recurrence, retaining the original MLP, routing, clock and injection behavior. Tests compare with full-sequence execution, including queue contents and forced synchronous continuations.

Each fit and test bank has an independent input generator and independent schedule draws. Adjacent examples have the same cue and keys with the two candidate values exchanged. Twins stay together. Defaults are 1,024 fit examples and 512 held-out examples (256 pairs). Seeds and policies share evaluation examples on a given device. Use `--fit`, `--test`, `--bank` and `--depth` to vary them. Batch sizes are even. GPU kernels and generator sequences can differ from CPU. Keep depth fixed across comparisons because the marginal control permutes the whole donor timeline.

### scores.csv

Each row is one checkpoint at one depth. We sample the cue through the nominal horizon, the next tick, the end of the original pending queue, successive doublings and the last tick (default 256). Each accuracy is a fraction. Chance for uniform guessing is 1/8, while randomly choosing between the two correct candidates gives 1/2.

| Column | Meaning |
|---|---|
| accuracy, twin_both, opposite | Original readout accuracy, fraction of pairs both correct, fraction choosing the other candidate |
| sync_from_start | Same weights and examples with immediate delivery for every head from the first tick |
| probe, norm_probe | Fresh affine ridge decoder at this depth on raw query state or the exact LayerNorm output seen by the native linear head |
| frozen_probe, frozen_norm_probe | Corresponding decoder fitted at the nominal horizon and reused unchanged, including feature centering |
| norm_rescued, norm_lost | Counts of native errors corrected and native successes lost by the fresh normalized probe |
| joint_probe | Fresh decoder on query plus all pending query slots, ordered by time to arrival |
| rank, rms | Entropy effective rank of centered covariance across examples and uncentered root mean square |
| class_fraction | Fraction of centered squared variation explained by true answer class means |
| twin_distance | RMS distance between twins divided by RMS vector length |
| joint_* geometry | Same statistics on the concatenation of query and pending values in their original units |
| absolute_lag1, absolute_lag2 | RMS change in that joint vector over one or two ticks |
| relative_lag1, relative_lag2 | Same changes divided by current joint RMS |

Each ridge fit centers inputs and one-hot targets using fit data alone, scales each input block by its RMS vector length after centering, and adds 0.01 × fit count / residual width to the Gram diagonal. Blocks are the residual and, where included, one per slot. The joint probe has more features. A higher score warrants an intervention on the queue. A lower score cannot establish absence of information. External schedules, static routing decisions, clocks and repeated inputs are not included as probe features.

A fresh normalized probe outperforming the frozen normalized probe on held-out examples shows a depth-dependent decoding gap. It does not establish that the network can use that information internally. A small relative update can result from an expanding denominator, so inspect absolute changes too. Small two-step changes with substantial one-step changes suggest alternation. Sparse sampling alone cannot certify an attractor. Low rank is compatible with perfect classification.

### edits.csv

Fork the same state immediately after the nominal horizon. The learned router responds to its new state unless overridden. Externally supplied schedules use the same draws in each branch.

| Edit | Old queue | Newly emitted messages |
|---|---|---|
| clean | Keep | Normal routing |
| erase | Discard | Normal routing |
| drain | Keep until delivered | Immediate |
| clear | Discard | Immediate |
| ramp | Keep until delivered | Force one additional head immediate per tick, in index order |
| noise | Keep | Normal routing after one Gaussian perturbation of the query, SD 0.5 × each example's query RMS |

`gain` is edited accuracy minus clean at the same tick. `flips` counts the fraction of changed predictions. `lost` and `saved` count changes in correctness. `damaged` counts originally correct examples broken immediately by noise. For the noise branch, `recoverable` is the subset of those whose clean counterpart is still correct at this tick, and `recovered` counts successes on that subset. A zero denominator gives no recovery estimate. For binary and matched-drop policies forcing immediate delivery also re-enables suppressed messages.

Use `means.csv` and `edit_means.csv` for simple seed averages, including average counts. Check seed coverage and nominal accuracy in individual rows before drawing comparisons. A model that never learned to choose between the candidates provides little evidence about forgetting the choice.

## CPU pilot

These are new small models, separate from the RTX 4060 runs. The [training script](runs/collapse_cpu/pilot.py) uses the overnight generators, width 64, batch 32, 2,000 steps, learning rate 0.001, seeds 0–2, fixed 8 or random 6–16 training horizons. The learned model is the donor trained alongside its shuffle control. Sync runs separately. The 18 checkpoints share data within each seed. They are not independent replicates. The variable training schedule uses more recurrent compute on average.

Reproduce in a fresh directory from a checkout with the package installed. The recorded environment used PyTorch 2.16.0+cpu with one thread.

    uv run --no-sync python runs/collapse_cpu/pilot.py runs/pilot_weights
    uv run --no-sync python -m whitebears.collapse --run runs/pilot_weights --out runs/pilot_audit --device cpu
    uv run --no-sync python runs/collapse_cpu/transfer.py runs/pilot_weights --seed 0

Only five of 18 checkpoints scored above 90% at loop 8. Thirteen scored between 47% and 53%. These smaller runs cannot rank architectures. The 512-example audit gave the following results for the five that solved the task. The frozen and fresh probes both see the exact input to the native linear head.

| Training | Policy | Seed | Native at 8 | Native at 256 | Frozen at 8, tested at 256 | Fresh at 256 |
|---|---|---:|---:|---:|---:|---:|
| Fixed | Learned | 0 | 98.4% | 24.0% | 21.3% | 72.5% |
| Fixed | Learned | 1 | 100% | 18.0% | 24.0% | 97.5% |
| Fixed | Shuffle | 0 | 98.8% | 23.0% | 20.5% | 77.0% |
| Fixed | Shuffle | 1 | 94.9% | 37.7% | 36.5% | 75.0% |
| Variable | Sync | 0 | 100% | 99.6% | 99.4% | 100% |

[Individual measurements](runs/collapse_cpu/scores.csv) and [interventions](runs/collapse_cpu/edits.csv) include weak runs. For fixed seed 0 with learned routing, immediate delivery from the start drops loop-8 accuracy from 98.4% to 44.3%. Switching to immediate delivery *after* loop 8 and draining the queue moves loop-256 accuracy from 24.0% to 25.6%. Clearing the queue instead gives 23.8%, even though 10.2% of predictions change. This checkpoint depends on early routing. The late intervention barely moves aggregate accuracy.

### Can a decoder generalize across depth?

The table shows the fixed-horizon seed 0 pair selected after seeing the main audit. The CSV also includes seeds 1 and 2, reproducible by changing the seed argument. The [follow-up](runs/collapse_cpu/transfer.py) uses a separate bank of 1,024 fit and 1,024 test examples. Each affine probe operates on the same normalized features as the native head. Each row uses the same number of fit examples, with one observation per example. The mixed decoder gets one quarter of the pairs each from loops 8, 16, 32 and 64, with no depth feature. The recurrent model stays frozen.

| Decoder | Learned at 8 | Learned at 256 | Shuffle at 8 | Shuffle at 256 |
|---|---:|---:|---:|---:|
| Native head | 98.7% | 25.4% | 98.9% | 24.1% |
| Fit at 8 | 98.3% | 27.1% | 96.9% | 20.3% |
| Fit at 64 | 7.8% | 59.1% | 14.8% | 66.4% |
| Fit at 256 | 7.9% | 75.2% | 10.4% | 79.9% |
| Mixed | 85.8% | 50.4% | 88.8% | 56.5% |

[Full transfer matrix](runs/collapse_cpu/transfer.csv) includes 64 pair-preserving label permutations per negative control. At loop 256, the mean permuted-label accuracy for the depth-256 probes was 12.4% and 12.2%, respectively. The late probes outperform a strategy that guesses between the two candidate values. They also transfer poorly back to the original horizon. This is evidence of a change in which decoder works on these two checkpoints. Partial information loss can coexist with that change.

The largest gap also held up on the new bank. For learned seed 1, the native head scored 16.5% at 256. Fitting on loop 8 gave 22.0%, fitting on loop 128 gave 92.9% and fitting on loop 256 gave 96.6%. The last decoder scored only 7.4% back at loop 8. No model weights changed between these tests.
