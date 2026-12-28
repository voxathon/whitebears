# Does learned timing help a model wait for its instructions?

In [REUSE.md](REUSE.md), the first five `learned` checkpoints still held both candidates after a wait. Their own output heads got 0% of quartets right at every wait checked beyond the trained one. But none of them had ever practiced waiting: their cue always came at loop 4, including in the variable-deadline jobs, which only varied when the answer was due.

Here the cue time is random during training.

    uv run --no-sync pytest src/whitebears/test_patience.py
    uv run --no-sync python -m whitebears.patience --device cuda --seeds 0
    uv run --no-sync python -m whitebears.patience --device cuda

The third command reuses seed 0 and trains the other four. Finished networks are never retrained, but an interrupted one starts over. Results go to **runs/patience/patience.zip**. Weights stay in the run folder and are ignored by git.

**Status:** compiled and linted. Neither the code nor its tests had been run when this was written.

## The task

The query reads the table for four loops. Then the table is sealed, and the query waits between 0 and 12 further loops, drawn afresh for each batch. Then it hears which of its two candidates to report and has four updates to answer. Testing goes up to a wait of 252, about 20 times longer than anything in training.

Network size, batch and learning rate match the overnight late-cue jobs. Training is 5,000 steps instead of 3,000 because the task is harder.

## The three policies

| Policy | When messages arrive |
|---|---|
| learned | Each head's delay is chosen by a router that sees the current state |
| shuffle | Delays are borrowed from the learned network working on a different example |
| sync | Always immediately |

All three get identical batches and waits. Shuffle's donor waits exactly as long and hears its own cue at the same moment. It always comes from a different context, so its delays cannot carry the answer. The donor's cue is independent of the recipient's, in training and in testing.

**Learned against shuffle is the main comparison.** Both have delays with the same statistics. Only learned has delays that fit its own example. If they tie, any benefit over sync comes from having varied delays and not from choosing them.

Check `moved` first. It is the fraction of delays that borrowing changed. If it is near zero, the router uses the same schedule for every example, shuffle is almost the same as learned, and the comparison says nothing.

## Scores

Each context appears four times: candidates in either order, with either cue. A quartet counts only if all four are right.

* **head_4** is the main score: the network's own block and own head, four updates after the cue. `head_1` to `head_16` give it less or more time.
* `picked` is how often the head names either candidate. High `picked` with low `head_4` means the network remembers its options and ignores the cue.
* `probe_trained` and `probe_random` use a fresh affine probe after the trained block or after an untrained one. The trained block has kept a useful skill only to the extent that it beats the random one.
* `held` is how often a fresh probe finds both candidates just before the cue.
* `rescale` rows reset each residual to its average size at wait 0 before the cue arrives. `rms_ratio` is how far it had grown.

The printed tables use only seeds with at least 90% accuracy at every tested wait up to 12. That is a selection, so compare the solved counts too. `scores.csv` has every seed. The last table shows learned minus shuffle for each seed. With five seeds, trust a gap that has the same sign in all of them more than a large average.

If few seeds solve the training range, raise `--steps` and use a fresh `--out`. To check that random cue times are what matters, repeat with `--train-wait 0 --out runs/patience_fixed`.
