# Paired railway crossings

The original long-path generator uses all but three junctions for one backbone. With the initial switch settings, exactly one terminal is reached by following two selected edges from *some* junction. That terminal is the answer. A model could ignore the requested departure and still score 100%. The regression test reproduces this on all 1,280 original maximum-length graphs for seeds 0 through 4. It says nothing about whether any particular model exploited the shortcut.

## Reuse an existing run

From the same checkout that ran overnight with `--keep`, run

    uv run python -m whitebears.crossings --device cuda

The scorer reads completed railway jobs in runs/night. It writes runs/crossings/means.csv and scores.csv, plus per-checkpoint caches. The two CSVs are enough for analysis. It never writes to the source run. Repeat after additional jobs finish. For other directories use `--run runs/mynight --out runs/myaudit`. The default is 32 independent graphs per size. Use `--graphs 128` for a larger bank. The original share.zip excludes weights.

## Test

Every layer has two junctions and an independent random choice between connecting straight across and crossing over. Both departures reach distinct terminals in exactly h hops. Junction IDs, terminal labels and port assignments are randomized. An independent pointer walk checks both answers. The model must answer both queries using the same recurrent state.

Each base graph has h siblings. Each sibling reverses the permutation at one layer by flipping both switches there. The wiring, departure pair, terminal set and selected in-degree counts all stay fixed. Both destinations must swap. Siblings start from scratch with the altered initial settings. This evaluates static route composition, distinct from the overnight test of live updates.

Externally supplied schedules are shared across all siblings. Donor schedules come from other graphs. A learned router remains free to respond to the switches. Every training seed sees the same fixed graph bank. The independent units are base graphs and training seeds, never individual flips.

| Checkpoint | Same node count | Expanded graph for wired models only |
|---|---|---|
| Small | 10 nodes, 5 hops | 14 nodes, 7 hops |
| Stress | 20 nodes, 10 hops | 34 nodes, 17 hops |

Two disjoint equal-length routes require twice as many nodes as hops. Learned ID and position embeddings restrict the dense models to their original sizes. Compare architectures at the same size. An additional departure pair on the same graph gives a short control at the training hop limit (3 or 5). Only downstream flips enter this control. Compare the two lengths at the same loop and node count. The new topology is a distribution shift. Poor short-control performance makes attribution to depth ambiguous.

## Scores

All CSV scores are fractions. The scorer reads at the full graph's hop count, the training horizon, twice the horizon and the last evaluation loop. Keep these times separate to distinguish reaching the answer from keeping it.

* **single** averages the two original departure accuracies. **both** requires both correct on the original.
* **quartet** requires both original answers and both answers after a flip. Average over individual downstream flips within each graph, then over graphs. Any deterministic departure-blind answer fails both and quartet. A predictor insensitive to switches fails quartet.
* **first** and **last** restrict quartet to the crossing closest to departure or to the terminals.
* **all_swaps** requires every downstream flip and the original to pass. It gets stricter as the path grows.

Passing supports sensitivity to every tested crossing on this family. A parallel parity computation can also solve these graphs. This test cannot identify the model's algorithm or establish that it performs one serial hop per loop. It changes no training data and cannot remove shortcuts already learned.

Run the regression and checkpoint tests with

    uv run python -m pytest -q src/whitebears/test_crossings.py
