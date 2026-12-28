# Stream: a machine that keeps running between bytes

**Question:** a small tied transformer reads text one byte at a time and keeps its whole working state from byte to byte, including attention results that are still on their way. What happens when it gets far more time to run than training gave it? And does learning *when* those results arrive help?

**Status** — The original [five-seed CPU pilot](runs/stream_cpu/README.md) used no extra pauses and no random resets. The [matched training comparison](runs/stream_rest_cpu/README.md) below uses the revised code with resets and the age curve. Both use real docstring text. The full CUDA screen is separate.

## Run it

    uv run --no-sync pytest src/whitebears/test_stream.py src/whitebears/test_stream_lm.py src/whitebears/test_stream_audit.py src/whitebears/test_stream_train.py src/whitebears/test_stream_tools.py
    uv run --no-sync python -m whitebears.stream --device cuda --bf16 --seeds 0 --arms shuffle sync --out runs/stream_s0

The second command trains three models on WikiText-2: learned timing, its shuffle control, and sync. Results go to **report.md** and **stream.zip** in the output folder. It prints progress every 100 steps and saves a checkpoint each time, so running the same command again resumes it.

To give the machine practice at waiting, add `--rest 64` and use a new folder:

    uv run --no-sync python -m whitebears.stream --device cuda --bf16 --seeds 0 --arms shuffle sync --rest 64 --out runs/stream_rest_s0

With no `--seeds` or `--arms` it runs all six arms on five seeds.

## The machine

There are 8 slots of width 384. Slot 0 receives each byte, and the prediction for the next byte is read from slot 0. Each byte gets 2 ticks. A tick is one pass of the same block: the slots attend to each other, then an MLP, then each slot is scaled back to unit RMS. That last step stops the state from growing the way it did in the late-cue models.

Each of the 4 attention heads can deliver its result immediately or 1, 2 or 4 ticks later. A delay of 4 lands two bytes in the future. Results in flight are part of the state, and they carry over between training windows, between bytes, and through silence.

| Arm | Delays |
|---|---|
| sync | All immediate |
| lag | All delayed 2 ticks, so everything lands one byte later |
| fixed | Heads always get 0, 1, 2 and 4 |
| learned | Each slot decides which head gets which of 0, 1, 2 and 4, at every tick |
| shuffle | Learned's decisions, borrowed from a different text lane |
| free | Each head picks its own delay, with repeats allowed |

**Learned against shuffle is the main comparison.** Both use exactly the same delays, in the same amounts. Only learned picks them for its own text. Free has no shuffle control, so compare it against sync and fixed only.

Learned and fixed always keep one head at delay 4. So 62.5% of their messages cross a byte boundary by design, whatever the router learns.

## Training and evaluation changes

* **Resets.** Training cuts WikiText into 64 lanes of about 170 KB each, and 2,000 steps never reach the end of one. So the machine was never reset, and the trained model only ever saw machines tens of thousands of bytes old. All tests then ran on a 64-byte-old machine that the model last saw at step 2. Now each lane restarts at random, every 4,096 bytes on average (`--lifetime`, 0 for the old behavior). Tests now start from a machine that has read 2,048 bytes.
* **Practice at silence (optional).** With `--rest N`, every training window starts with 0 to N silent ticks before the next byte arrives. The model learns to predict that byte after the pause, with gradients through the silence. Shuffle borrows learned's silent decisions too. The screen defaults to 0. This changes both the tick budget and the loss. The machine repeats a target it also saw at the end of the previous chunk, except at a lane start.
* **Age curve.** Each validation lane is read from a newborn machine to the end, about 12 KB, scoring every byte by machine age.

## What it measures

**Text BPB** is bits per byte on 512 held-out bytes. Lower is better.

**Silence** is the main lifetime test. The machine reads 2,048 bytes, then gets up to 2,048 ticks with no input, which is up to 1,024 times the normal pause. At each doubling it records:

* `next_bpb`: how well it predicts the byte it is waiting for
* `resume_bpb`: how well it predicts the byte after that once the waited-for byte arrives. **This is the key number.**
* `prior_cost_bpb`: how much worse resumption gets if it is handed another lane's machine. Positive means its own history still matters.
* `motion`, `spread`, `rank`, `queue_rms`: whether the state is still moving, has collapsed or has emptied

**Interruptions.** Starting from the same 2,048-byte machine on the same text, the next 32 bytes are scored after erasing the results in flight, swapping in another lane's, clearing them every byte, forcing every head to be immediate, borrowing another lane's delays, or restarting the whole machine. `cost_bpb` is how much each one hurts.

**Generation** produces 256 bytes greedily and by sampling, and checks for loops.

## Reading the report

Check text BPB first. If learned is clearly worse than sync on plain text, there is no timing benefit to explain.

* **Shuffle BPB minus learned BPB.** Positive is good for learned timing. On one seed, treat a gap of a few thousandths of a bit as noise.
* **BPB after silence.** If `resume_bpb` rises steeply, extra running time damages the machine. A flat curve can also mean the model recovers from the new byte alone. Check whether swapping histories still costs BPB. Compare where the arms start to diverge.
* **Age curve.** High BPB at small ages is a newborn machine without context. Each age bin uses different text, so an increase can also reflect harder examples.

Treat seeds as the replicates. Compare one seed only with matched arms on the same seed.

## Other tools

    uv run --no-sync python -m whitebears.stream_fork --run runs/stream_s0 --device cuda --ticks 512
    uv run --no-sync python -m whitebears.stream_sample --run runs/stream_s0 --prompt "The " --pause 100 --bytes 300

`stream_fork` runs a longer silence on validation windows outside the main silence and text comparison (the age curve reads the whole lane), comparing live, erased-once, borrowed and immediate versions. It also checks whether the machines across lanes have collapsed into a couple of shared states. `stream_sample` writes text from a prompt after an optional silent pause. It can save the machine mid-generation and resume it exactly later.
