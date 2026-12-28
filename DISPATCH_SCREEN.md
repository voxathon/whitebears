# Dispatch screen at job 32

[Snapshot 262a11e](https://github.com/voxathon/whitebears/tree/262a11e161d22f6c67bdc8c0df3ab55c29eed3a1/runs/dispatch) contains the complete five-seed primary screen and partial secondary results. These measurements predate any resumed runs. The 32 completed jobs reproduce the 142 rows in scores.csv. The job that stopped the runner, lm-0-dispatch, is a separate exploratory arm. There is no final score for it.

## Screen decision

Hybrid beat both independently trained controls on the same seed in 2/5 cases on each task. It needed at least 4/5 and a positive mean gain over each control. Stop scaling this version of the sender under the [original rule](DISPATCH.md). The rule concerns the incremental value of choosing when a message becomes readable with this receiver. These are short training runs with one evaluation set per task.

| Five-seed mean | Mixed VM success ↑ | WikiText bits per byte ↓ |
|---|---:|---:|
| Trained hybrid | 87.148% | 2.400672 |
| Trained shuffle | 86.719% | 2.400088 |
| Trained immediate receiver | 87.344% | 2.390536 |
| Same hybrid, borrowed routes at evaluation | 86.992% | 2.405383 |
| Same hybrid, forced immediate at evaluation | 85.430% | 2.400705 |

The last two rows hold the hybrid weights fixed. For the VM, borrow rotates whole route histories across programs. For text, the source is disjoint training windows. The separate shuffle model trains with borrowed schedules throughout. The receiver trains from initialization with every message immediately eligible.

## Different routes to the same decision

**Mixed VM.** Rotating schedules changes 35.70% of hybrid choices, including padded ticks. The net losses in completed programs on seeds 0–4 are +1, −1, +4, +1 and −1. Forcing immediate delivery costs 16, 0, 7, 2 and 19. That is a net loss of 4 versus 44 across five passes over the same 512 programs. These counts cannot identify how many individual programs switched outcomes. The trained hybrid is sensitive to removing delays. Its aggregate performance is much less sensitive to which program supplied the schedule.

**Text.** Hybrid chooses immediate delivery 96.61% of the time. Clearing delays changes mean BPB by +0.000033. Borrowing hurts on all five seeds, but seed 1 accounts for roughly 90% of the total penalty. On that seed borrowing costs 0.02117 BPB while forcing immediate delivery costs only 0.000022. A penalty from someone else's delays can coexist with little advantage over zero delay.

## Design implication

The VM limits external instruction issue to one per tick. The internal mailbox has no equivalent port constraint. It retains messages by emission age. Choosing delay two for an item with a two-tick lifetime hides it at ages zero and one without extending its expiry. The immediate receiver can access a superset of the same items for a fixed message history. Learned masks can still help by filtering competition or carrying a signal, but postponement buys no additional storage or issue capacity.

A separate question remains open. Direct shifts the attention result to the next byte, while hybrid controls availability across recurrent updates at the same position. The snapshot has direct at 2.2860 BPB on seed 0 and zero matched LM sync scores. It cannot resolve that comparison. The missing job 33 trace also cannot establish the cause of the non-finite training measurement.
