# Dispatch · does it pay to choose when to send attention?

Research plan, frozen before looking at the new pilots. New code and outputs live separately from the previous batteries. The unit of replication is a training seed.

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
