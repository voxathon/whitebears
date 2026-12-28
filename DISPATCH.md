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
