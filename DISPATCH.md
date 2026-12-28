# Dispatch · does it pay to choose when to send attention?

The hypotheses and decision rules were committed before the pilots. The spatial controls below came later. New code and outputs live separately from the previous batteries. The unit of replication is a training seed.

## Run

From the repository root with the existing CUDA environment, run the complete screen.

    uv run --no-sync python -m whitebears.dispatch --device cuda --bf16 --awake

The default screen trains all thirteen arms on each of five seeds for both tasks. Hybrid and shuffle train together, so there are 120 jobs. The primary comparisons run first. The VM has width 64, four heads, 8,192 training programs, 1,200 updates of 32 programs at 0.001, and 512 evaluation programs per regime. LM uses WikiText-2 raw train and validation from Hugging Face datasets, width 384, six heads, four loops, 2,000 updates of 16 × 128 targets at 0.0003, and up to 64 validation batches. That is 4,096,000 training targets per model. Sync has 5.57M parameters, hybrid 5.73M and untied 10.89M. This budget measures early learning. Evaluation uses float32. Omit --bf16 for float32 training.

Repeat the same command to resume. Add --hours 8 for a soft per-invocation time limit. The runner saves optimizer and model states every 200 steps, before scoring, and on reaching the time budget during training. A hard interruption can lose the current interval. Data preparation and evaluation may run over budget. --every 50 shortens the interval. --awake requests Windows system wakefulness while running. Final weights are removed after atomic score writes unless --keep was supplied at the start. The latter can require many GB. Use a fresh --out for changed profiles, tasks, seeds, arms, training sources, data or precision.

If the original runner stopped on a non-finite value, update the branch and repeat the original command with the original output directory. The runner accepts the original LF or CRLF runner hash only when all other settings and source fingerprints still match. It keeps manifest.json, adds resume.json, skips scored jobs and resumes the interrupted job from the last checkpoint.

At each checkpoint the runner checks the loss and gradient norm of every step since the previous checkpoint. A non-finite measurement or evaluation score marks the job in failed.json and preserves its previous checkpoint. The remaining jobs continue. A failed paired job contributes neither member to scores or contrasts. The report and dispatch.zip list failures separately in failures.csv. Later invocations skip jobs with failed.json. For a diagnostic rerun use a separate --out. Other exceptions still stop the runner.

    uv run --no-sync python -m whitebears.dispatch --profile smoke --device cpu
    uv run --no-sync python -m whitebears.dispatch --profile pilot --device cpu --tasks lm --seeds 0 1 2 3 4 --arms hybrid dispatch dispatch_now shift shift_hold --out runs/spatial_pilot
    uv run --no-sync python -m whitebears.dispatch --tasks vm --device cuda --out runs/dispatch_vm

Smoke runs two steps per job. Pilot matches the tiny CPU sizes. Both default to offline stdlib text and seed 0. For offline screen data use --corpus stdlib or --text PATH for a local binary file split 90/10. The manifest records split lengths and hashes. Each split needs at least one full batch. The stdlib sample depends on the interpreter installation.

Results go under runs/dispatch (or runs/dispatch_smoke and runs/dispatch_pilot). The runner refreshes dispatch.zip after each completed job. It contains report.md, manifest.json, scores.csv, paired.csv, training.csv and VM controls.csv when applicable. The VM primary regime is mixed. Four joint wins means the same four seeds beat both controls. The automatic screen also checks for nonzero hybrid schedule disagreement in each seed. Inspect the size of that disagreement. A tiny positive value can still indicate a weak intervention.

Training seconds, peak CUDA allocation and throughput cover a whole job, repeated on each of its rows. Throughput counts all model-programs or model-target-bytes processed, including the paired donor. Timing excludes checkpoint writes and scoring. Forward milliseconds measure float32 forward and loss on one resident training batch after warmup, excluding donor synthesis, data loading and VM simulation. FLOPs count forward matrix products, including causal attention triangles, excluding elementwise operations and donor creation. All delayed arms still execute dense blocks.

## Hypotheses and decision rules

1. When independent work can hide variable latency and some results may be invalidated, an online scheduler can outperform a reactive one. Check this in an executable VM **before training**. Use an exact expected-value oracle that knows the branch distribution but cannot see an unrevealed branch. Also report a clairvoyant ceiling. If a fixed priority or a simple greedy scheduler matches the online oracle, the setting has little leverage for a neural comparison.
2. Conditional on a real scheduling opportunity, per-example learned message delays improve closed-loop program completion over the same model trained with reassigned delays. A sender may put information aside until dependencies resolve. A fresh query can then decide whether a delivered result is still relevant. Compare immediate attention, sender-only, receiver-only, combined, and controls that destroy timing or content dependence. Keep the VM issue budget identical. Success means both required answers are correct and ready by the deadline. Imitation accuracy alone cannot establish success.
3. The same recurrent core improves held-out bits per byte on causal text at a useful resource cost. Compare untied, tied, damped, random delay, learned delay and retrieval variants at equal training bytes. Report actual parameter counts, estimated forward work, serial stages, throughput and memory. Tying changes parameter count. A dense simulation of delayed delivery does not demonstrate hardware speedup.

The main contrast in each task is learned delivery with retrieval against the same receiver trained with schedules borrowed from other examples. Check that the schedules actually change. Compare against immediate retrieval too. A gain over a weak synchronous baseline alone is insufficient. Require an improvement over both controls on at least four of five matched seeds and a positive mean gain before a larger run. For LM use reduction in held-out bits per byte. For VM use improvement in exact program success. Inspect per-seed effects and cost tradeoffs. This is a screening rule, not a significance test. If neither task clears the bar, stop scaling this implementation. If one does, replicate it on fresh programs or a separate corpus before generalizing.

## Milestones

- Executable two-stream programs, online and clairvoyant planning, invariant tests and a CPU pilot.
- Shared attention core with per-head delay, delivery and retrieval. Test temporal causality, token causality, gradients and counterfactual schedules.
- Train an online neural scheduler, evaluate its own rollouts and compare to the planners.
- Byte-level causal LM with the same core, matched token streams and validation.
- One resumable battery with independent output directory, reports and run commands. Never modify the source files covered by the overnight training fingerprint.

The earlier retention and responsiveness experiments remain available in [COLLAPSE.md](COLLAPSE.md) and [SURPRISE.md](SURPRISE.md).

## Exact schedule pilot

    uv run --no-sync python -m whitebears.dispatch_vm --count 256

A program has two output streams. Each has two alternative two-instruction byte computations. Issuing one operation consumes the shared tick and delivers a result after 1–3 ticks. A late input selects the required branch of each stream at tick 2–4. Speculative computation on the losing alternative becomes obsolete. A cross-stream second stage also needs the other stream's selected first result, so that dependency is resolved at the event. Only results ready by the common deadline (tick 6–8 inclusive for delivery) count. The VM evaluates the byte arithmetic. A policy chooses instructions, never the output bytes.

The online planner maximizes expected exact success by recursion over issue histories, branching into separately optimized continuations at reveal. It can omit voluntary idling since early issue has no holding cost, no resource remains occupied after issue, and the result may always be ignored. The clairvoyant bound knows the event in advance but still waits for physical dependencies. The reactive baseline idles until reveal, then runs greedy. Greedy prioritizes remaining chain latency times branch probability. FIFO scans by fixed instruction number.

Expected exact success (%) over program seeds 610000–610255. Every positive-probability event is evaluated with its exact weight. Random uses one fixed action RNG stream per program.

| Regime | Random | FIFO | Reactive | Greedy | Online | Clairvoyant |
|---|---:|---:|---:|---:|---:|---:|
| Mixed | 54.6 | 53.3 | 25.5 | 77.9 | 89.6 | 94.9 |
| Blind | 56.5 | 52.8 | 25.9 | 77.6 | 85.2 | 95.1 |
| Predictable | 52.3 | 53.9 | 25.0 | 94.1 | 94.9 | 94.9 |
| Serial | 48.0 | 48.6 | 16.5 | 72.6 | 81.0 | 85.8 |
| Parallel | 58.3 | 56.1 | 30.7 | 82.9 | 93.5 | 99.5 |

Blind removes useful branch hints. Predictable gives perfect hints. Serial forces both cross-stream edges, parallel removes both. Mixed draws each edge with probability 0.4 and has 75% reliable hints. The 11.7 point mixed gap over greedy justifies running the neural comparison. Predictable has almost no headroom over greedy.

## Core

[dispatch_core.py](src/whitebears/dispatch_core.py) shares the mechanism across tasks. A head emits its attention result at tick t. A straight-through categorical router chooses immediate delivery or a delay of one or two updates. Sender-only delivery sums collisions and consumes a message once. An empty slot contributes exactly zero. The retrieval arms retain separate messages through emission age two. Upon delivery a fresh query scores the eligible messages by key and age against a null entry. A delayed item has fewer chances to be read. Messages still pending at the horizon are unused.

| Arm | Core |
|---|---|
| untied | Different block each step |
| sync | Tied, immediate |
| damp | Tied, per-site learned interpolation |
| random | Independent uniform delays with destructive delivery |
| delay | Learned delay with destructive delivery |
| receiver | All messages immediately available for retrieval |
| hybrid | Learned delay plus retrieval |
| shuffle | Hybrid receiver, intact schedules borrowed from the preceding independent batch row, cyclically |
| dispatch | Exploratory hybrid with learned destination, suppression and state holding |
| dispatch_now | Dispatch trained with delayed actions masked |
| shift | Immediate fixed neighbor with learned retrieval |
| shift_hold | Shift with learned holding |
| direct | Raw attention result delivered once to the neighbor, equal parameters to sync |

Dispatch chooses one of self, neighbor or suppression per head. The neighbor is the other instruction of the same branch in the VM, or the next byte in text (no wrap). The hold gate preserves a residual for one tick while the mailbox continues advancing. This version computes all candidates densely even if suppressed or held. No hardware savings are assumed. The VM's issue port is the genuinely sparse resource.

## Neural VM pilot

The [neural policy](src/whitebears/dispatch_policy.py) sees public instruction features at each tick, including odds, remaining time, current readiness and the greedy priority heuristic. The observation includes live branch flags only once the event occurs. The training bank contains trajectories from the online planner, breaking ties by greedy priority. Forced actions carry no imitation loss. Validation feeds back the policy's own actions and scores exact outputs. Short episodes are padded to eight ticks, with no extra issue slots. Route statistics include padding and describe the neural computation. VM success only counts execution through the real deadline.

[CPU results](runs/dispatch_cpu/vm.csv) and [same-program controls](runs/dispatch_cpu/controls.csv) use 256 held-out programs per regime, one realized branch draw per program. Seed 0, width 48, four heads, delay up to two, 400 AdamW steps at 0.001 and batch size 32 on 2,048 training programs. The hybrid donor is trained alongside shuffle. Donor trajectories are computed from separate batch rows. Receiver weights, observation projections and readouts start matched.

Mixed success was 79.3% for greedy, 89.1% for the online teacher, 83.6% for sync, 84.0% for hybrid and 84.4% each for shuffle and receiver. Borrowing changed 34.3% of hybrid decisions with no net change in success. This is one seed. The policy learned to schedule better than greedy on this sample, with no evidence yet that learning delivery time helped.

## Byte LM pilot

[Model and evaluation](src/whitebears/dispatch_lm.py) and [CPU results](runs/dispatch_cpu/lm.csv). UTF-8 bytes from this Python 3.12 installation's standard-library docstrings, partitioned by source file. Seed 0, width 64, four heads, four loops between an independent prelude and coda, context 64, batch 8, 300 AdamW steps at 0.001. Each model saw the same 153,600 target bytes sampled with replacement across batches. Evaluation scored 8,192 held-out targets. The shuffle control borrows from other batch lanes during training and independent training windows during validation, avoiding dependencies on future validation bytes.

| Arm | Bits per byte ↓ |
|---|---:|
| untied | 3.7570 |
| sync | 3.7786 |
| damp | 3.7636 |
| random | 3.7654 |
| delay | 3.7696 |
| receiver | 3.7756 |
| hybrid | 3.7783 |
| shuffle | 3.7688 |
| dispatch | 3.4760 |

The primary contrast is flat to slightly unfavorable. The exploratory dispatch model sent 72.5% of choices to the next position. Its loss rose to 3.7400 with borrowed decisions. For this arm forcing route zero (the historical immediate_bpb column) changes destination, suppression and timing together. Hard holds remain live. A fixed previous-byte connection might explain the whole improvement. Test that directly before attributing any gain to timing. This tiny, single-seed pilot motivated the extra controls below. It does not count towards the five-seed screen.

## Exploratory spatial controls

The first pilot suggested a cheaper explanation. All three additional arms use the same retrieval window. **shift** always delivers immediately to the neighbor. **shift_hold** adds a learned hard hold. **dispatch_now** has exactly the dispatch parameterization and initialization with delayed choices masked out during both training and evaluation. It learns destination, suppression and holding. The new undelay scores replay dispatch destinations and suppression with all latencies set to zero, letting residuals, holds and payloads respond. This intervention can reveal sensitivity. The retrained dispatch_now comparison measures whether timing helps after adaptation.

For text, the neighbor receives the previous position's attention result, which can include the entire earlier prefix. For the VM the analogous fixed edge connects the two stages of a branch in both directions. There is no wrap at a text boundary. These are follow-ups to an exploratory result. The primary comparison and its decision rule stay unchanged.

### Spatial pilot results

[Per-seed scores](runs/dispatch_cpu/spatial.csv), same small docstring setup as above. The exploratory sweep includes seed 0, which motivated these controls. Lower bits per byte is better.

| Arm | Seed 0 | 1 | 2 | 3 | 4 | Mean |
|---|---:|---:|---:|---:|---:|---:|
| hybrid | 3.7783 | 3.7690 | 3.7484 | 3.7350 | 3.7224 | 3.7506 |
| dispatch | 3.4760 | 3.6855 | 3.4070 | 3.4034 | 3.3291 | 3.4602 |
| dispatch_now | 3.4775 | 3.4292 | 3.3824 | 3.3999 | 3.3162 | 3.4010 |
| shift_hold | 3.3889 | 3.3418 | 3.3453 | 3.3694 | 3.3093 | 3.3510 |
| shift | 3.3027 | 3.3060 | 3.3029 | 3.2805 | 3.2940 | 3.2972 |

Clearing delay at evaluation raised dispatch loss to 3.5044 on average. Training with delay disabled improved the mean and won four seeds, with a large effect on seed 1. The fixed immediate neighbor won all five against learned dispatch. A model can rely on a mechanism it would have done better without. This is a short optimization run on a single small corpus. Fixed shift still has a learned receiver. This motivates one more comparison against direct delivery without retrieval.

## Direct delivery

The direct arm moves the attention result from position i to i+1 immediately before the output projection in each recurrent block. Position zero receives a zero vector. In the VM the two stages of a branch exchange results. This is a single shift with no receiver, routing weights or history buffer. The prelude and coda remain unshifted. Sync and direct have identical initial parameters and estimated matrix FLOPs. The extra data movement still costs time.

    uv run --no-sync python -m whitebears.dispatch --profile pilot --device cpu --tasks lm --arms direct sync --seeds 0 1 2 3 4 --out runs/direct_pilot

[Direct comparison](runs/dispatch_cpu/direct.csv) and [run manifest](runs/dispatch_cpu/direct_manifest.json). The same pilot corpus, seeds and training budget gave **3.2876** bits per byte for direct and **3.7495** for sync. Direct won five of five, a mean reduction of **0.4619** at 186,752 parameters each. The receiver-equipped shift averaged 3.2972. These results point to local wiring as the first mechanism to test on longer, independent text. They establish neither a hardware speedup nor an advantage for learned timing. CPU timings include contention from concurrent tests and should be excluded from speed comparisons.
