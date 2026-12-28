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
