# White Bears overnight battery

**Correction for all overnight runs.** The planted maximum-length graphs leak the destination. A two-edge rule that ignores departure solves every one of them. Exclude the entire `long_*` family from claims about depth generalization. Use [the paired crossings audit](CROSSINGS.md) on saved checkpoints. Keep the original files in place for resume.

For saved sealed late-cue checkpoints, the [collapse audit](COLLAPSE.md) tests how much information survives after the original readout fails.

From the repository root on Windows, run

    uv run python -m whitebears.overnight --device cuda --keep

This starts an eight-hour session. Repeat the same command to continue. Add `--hours 0` to let the queue finish, or set any positive number of hours per invocation. The full queue contains **335 training jobs across five seeds**, with 639,000 primary optimizer updates plus companion models for schedule controls. It may take several nights. The runner interleaves families and seeds and saves a report after every job. It does not download any datasets or pretrained weights.

* In the morning, open **runs/night/REPORT.md** or share **runs/night/share.zip**. The archive contains the plan, reports, training logs, evaluation curves and failure logs. It excludes weights and checkpoints. Nothing gets uploaded. Error logs can contain local paths.
* `--keep` retains final weights locally, including schedule donors. Omit it from the first run if you only need metrics. Interrupted jobs always checkpoint. Keep this choice unchanged when resuming.
* Windows gets a temporary request to stay awake while running. The screen can turn off. Manual sleep can still suspend the run. Use `--allow-sleep` to opt out.
* The timer is soft. Training checks at step one, then every 50 updates and at the end. Evaluation may run past the deadline. An abrupt stop can lose up to 250 updates. The last checkpoint includes AdamW state, donor weights and the step index used for data generation. Exact CPU resume is tested. GPU kernels can introduce numerical differences.
* Jobs run sequentially in fresh processes. A failed job leaves an error log and the queue continues until four consecutive failures. Rerunning retries unfinished jobs. The runner checks the plan, code fingerprint, hardware name, Python and PyTorch versions. Use a new output directory if they change. Close CSV files in Excel before the next report refresh.

## Other commands

Print the queue, run a miniature end-to-end check in runs/night_smoke, rebuild a report without training, or run just two families in a separate directory.

    uv run python -m whitebears.overnight --plan
    uv run python -m whitebears.overnight --device cuda --smoke
    uv run python -m whitebears.overnight --report-only
    uv run python -m whitebears.overnight --device cuda --only scale routing --seeds 0 1 2 --out runs/subset

The smoke run shrinks dimensions, uses one step and shares duplicate controls. It checks execution paths. It cannot establish convergence or peak memory for the full run.

## What would count as progress?

The [railway](RAILWAY.md) gets two histories with identical tracks. At loop 5 an unused junction B gets opposite settings in the two histories. A later diversion makes B decisive. A model can get the current destination right for 52 loops while forgetting everything it will need at the diversion. **wait_pair** requires both answers to be correct four updates after that diversion. There are 128 pairs per seed. Use these checks in order.

1. Check **hold_train** at loop 12 on held-out undisturbed routes. If this is poor, the model may never have learned the task. **hold_end** at loop 64 and **hold_survival** measure final accuracy and the fraction of initially correct answers that stayed correct at every subsequent loop.
2. Compare **short_pair**, **mid_pair** and **wait_pair** after gaps of 4, 16 and 52. **wait_local** asks the same trained readout for the destination from B immediately before diversion. **wait_given_local** restricts the final pair test to locally correct pairs. A poor local readout alone cannot establish that the information has disappeared.
3. If local accuracy holds up, try **wait_4x** after 16 updates. Recovery suggests slow propagation. **pulse_pair** quadruples just the diversion write where applicable. **rescale_pair** normalizes each residual once before diversion. Improvement without replaying B is evidence that the model can still use old information.
4. **fresh_pair** moves the B report to immediately before diversion. **repeat_pair** adds a second copy there. Compare those with the original and with **erase_pair**, which clears only pending deliveries. Repetition can also hurt if the model treats reports as increments.
5. Use **quartet** from the separate crossings audit to test longer paths. Compare **wild** on independently sampled DAGs without planted detours with **id_agreement** after relabeling junctions. A constant wrong answer can have perfect agreement. Check both scores.

Additional tests cover active and irrelevant changes, multiple changes, detours, departure changes, redundant observations and restoration. Noise, rescaling and queue erasure probe recovery on undisturbed routes. Confidence thresholds of 80%, 95% and 99% give simulated early-exit accuracy and mean loops with a final-step fallback. All loops are still executed.

## Seven experiment families

| Family | What varies | Intended comparison |
|---|---|---|
| scale | Plain synchronous updates, per-junction RMS fixed to 1, 2 or 4, stronger writes proportional to RMS, overwrite on report, 10% residual leak | Does a growing residual make new evidence too small to matter? |
| wiring | Wired baseline, dense junction tokens with direct ID access, four fields per junction on a tape, 4 or 12 latent slots, sequential GRU ingestion into 6 slots. Each with and without RMS control | How much of the task depends on having the graph supplied every loop? |
| routing | Learned per-head delays, synchronous, fixed head offsets, lag, jitter, uniform samples, frozen random samples and three donor controls. Repeat the core four with RMS control | Do delays still help after controlling residual scale? Does the schedule have to belong to the example? |
| access | Open, sealed, a shared embedding added every tick, or stale initial switches replayed every tick | Separate repeated input from accurate ongoing observation. |
| objective | One random read per phase, only the final read, or three independently varied phase lengths with reads at boundaries | Test dependence on predictable deadlines and intermediate supervision. |
| late | [Sealed late cue](LOOP_SHIFT.md), normally trained for 8 loops and evaluated through 64. Includes a learned first-pass schedule reused throughout, learned binary gates, donor drop masks, fixed and random controls, plus a subset trained for 6–16 loops | Can a router exploit the deadline by suppressing output? Does input-dependent timing help after the cue? |
| stress | 20 junctions, 8 terminals, up to 5 training hops, 7 loops per phase, 160-loop evaluation, with and without RMS control | Check which effects survive larger graphs and longer waits. |

For the wired railway, each junction can always read its two physical neighbors. Open supplies current switch embeddings every tick. Sealed supplies initial settings once and sparse reports thereafter. The other wiring variants receive topology only at initialization. They still get IDs and field structure. Their parameter counts, read mechanisms and compute differ. Check basic task learning before attributing differences to memory. For late cue, sealing instead cuts off the query's access to the table when the cue arrives. Messages already in flight can still arrive.

An identical job serves as a control across families. For example, the small synchronous baseline can appear under scale. The r0 tag means no extra RMS constraint from the job configuration. The **unit** policy itself always fixes RMS to one. Random and final railway supervision share generated episodes. Variable lengths can change which episodes are sampled and the total amount of computation.

## Timing controls

**shuffle** trains a separate learned donor on the same batches and reassigns its complete delay histories across examples. **scramble** changes the reassignment at each loop, site and head, preserving the histogram there. **marginal** also permutes time for each site and head, preserving overall counts while disrupting clock alignment. It uses the full trace offline. **matched_drop** converts delays that would miss the deadline into suppressed heads and delivers everything else immediately. Evaluation repeats that known eight-loop boundary. These are experimental controls with extra compute.

For the learned late router, compare replay costs for timing, gates, donor substitution and the opposite cue. Check how many decisions actually changed. Compare **late_train**, **late_end**, **late_tail** and **late_survival** to distinguish a good final frame from a stable answer. Freezing the last training-window schedule and forcing synchronous delivery probe whether the trained model still needs changing routes. These interventions can be out of distribution.

## Reading partial results

**scores.csv** contains individual jobs. **means.csv** includes counts and sample standard deviations. **paired.csv** compares completed matching seeds only, reporting condition minus reference, wins and sample SD. CSV accuracies and gaps are fractions. The report converts them to percentages and percentage points. Missing values include undefined conditional metrics. Training log triples are cross-entropy, minibatch accuracy and pre-clipping gradient norm. The GPU peak is PyTorch's peak allocated memory in the worker.

Treat this as exploration. A winner selected across many conditions needs new seeds. Donor costs count toward wall time. Seed matching does not equalize compute or parameters.

## Small CPU pilot

[Raw pilot scores](runs/night_cpu/pilot.csv) cover only the synchronous and unit-RMS policies, seeds 0–4, 800 steps each on CPU. Some newer diagnostics are absent. The main battery trains these policies for 1,200 steps.

| Mean across seeds | Plain sync | Unit RMS |
|---|---:|---:|
| Held-out accuracy at loop 12 | 99.84% | 100.00% |
| Held-out accuracy at loop 64 | 66.41% | 98.59% |
| Short-gap pair | 86.41% | 97.03% |
| Long-gap local pair | 67.03% | 96.09% |
| Long-gap diversion pair | 16.09% | 86.88% |

Unit RMS won the long-gap diversion comparison on all five seeds. A single rescaling at diversion raised plain sync to 47.03% on average without another report from B. This motivates testing sensitivity to new writes alongside memory loss. The pilot cannot establish that residual growth explains every failure.

To rerun the pilot settings with the extra scale controls, use

    uv run python -m whitebears.overnight --only scale --steps 800 --device cpu --hours 0 --out runs/reproduce
