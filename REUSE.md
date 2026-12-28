# Can the block still use what it is holding?

[COLLAPSE.md](COLLAPSE.md) shows that a fresh probe can still read the answer long after the model's own head has lost it. That is about our probe. This asks whether the frozen recurrent block can do anything with the same information.

    uv run --no-sync python -m whitebears.reuse --device cuda

It reads finished sealed late-cue checkpoints from `runs/night` and trains nothing except small affine probes. Results go to **runs/reuse/reuse.zip**. Each checkpoint is cached, so an interrupted run picks up where it stopped. Add `--limit 2 --out runs/reuse_try` for a quick look first.

Run the tests before trusting any numbers.

    uv run --no-sync pytest src/whitebears/test_reuse.py

**Status:** written from a description of an earlier run whose code was lost. The code has been compiled and linted, but neither it nor its tests have been run.

## Two tests

Every example has two candidate values that differ only in their lowest bit, such as 4 and 5. The table is sealed after loop 4 as usual.

* **late** withholds the trained cue. The model waits with both candidates in its state, then hears which one to pick. A wait of 0 is the timing it was trained on, and a wait of 252 puts the cue at loop 256.
* **flip** gives the cue on time and lets the model answer by loop 8. After the wait it gets one of two unfamiliar instructions. The first means "keep the answer" and the second means "flip its lowest bit".

The flip instructions are opposite vectors orthogonal to the difference between the trained cues, and exactly as far apart. Reusing the trained cues would let a model pass half the test by selecting the other candidate again. Nothing taught the model what these vectors mean. The probe learns the meaning, and the block has to combine the instruction with the stored answer.

## Why four cases

Each context appears in four versions: candidates in either order, with either instruction. The correct answers form an XOR. Before the block runs, the state is the old state plus the instruction, and no affine reader can get all four cases of such a sum right. So `probe_quartet` must be 0 at `updates` = 0. Anything above that comes from computation done after the instruction arrived.

The probe sees the state before the instruction and the change since then, each scaled separately. A small response is therefore not hidden by a large residual.

## Conditions

| Edit | What happens just before the instruction |
|---|---|
| plain | Nothing |
| rescale | Each residual is set to the average RMS at wait 0, keeping its direction |
| loud | The instruction is multiplied by the average RMS growth, and the residual is left alone |

The first LayerNorm sees nearly the same thing under rescale and loud. The difference is that loud leaves the block's own updates small next to the residual. If loud works, the model only had trouble hearing. If only rescale works, its replies were too small as well.

Each edit also runs with a **random** block, which is an untrained one swapped in after the instruction. A random nonlinear layer can create useful XOR features for a probe by accident. Only the margin of trained over random says anything about what training contributed.

Pending messages are kept in every condition and are not rescaled.

## Reading the results

* `nominal` is native accuracy with the cue on time. Ignore checkpoints that never learned the task. The printed summary uses those at 90% or more.
* `held` is what a fresh probe decodes just before the instruction. For late it needs both candidates.
* `probe_quartet` is the main score. `native_quartet` is the model's own head, for late with the trained block only.
* `rms_ratio` is how much the residual has grown since wait 0.

Look at wait 0 first. If flip fails there with the trained block, a failure at 252 says nothing about waiting. High `held` with a low `probe_quartet` means the information is present and the block is not using it in a way that an affine probe can read.

Three words are drawn per checkpoint. `scores.csv` keeps them separate. `means.csv` averages words within a seed, then seeds, and includes the weak checkpoints. Treat seeds as the replicates.

The donor controls (shuffle, scramble, marginal, matched_drop) are skipped. Their schedules come from a second network that would need its own delayed cue.
