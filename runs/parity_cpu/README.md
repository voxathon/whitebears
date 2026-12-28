# Does another silent update buy a better prediction?

Run the paired screen from the repository root. It covers three tasks, three delay policies, two training budgets and five seeds. Repeat to skip completed JSON files. A partial job restarts from step one. Use a fresh output directory after changing code.

```powershell
uv run --no-sync python -m whitebears.parity_sweep --device cuda
```

For just the original four-bit observation run

```powershell
uv run --no-sync python -m whitebears.stream_parity --device cpu --task fixed --arm fixed --n 24 --k 4 --width 32 --batch 128 --steps 1200 --pause 7 --seed 0
```

The [pilot data](scores.json) cover 14 exploratory CPU fits. The full screen uses 1,200 steps, batch 128 and width 32 throughout. Pilot sizes varied as recorded in each config. The original output paths are scratch locations. We added the document uniform and rolling window baselines afterward by replaying the evaluation generator.

## What the machine sees

Each prompt enters slot zero through a linear projection of all n signed bits. Stream performs one tick. A shared readout uses the first two logits. Subsequent silent ticks receive no new input, clock or deadline. Only the last prompt gets a random training pause uniform from zero through the specified maximum. Earlier responses are scored immediately, then their true bit is supplied in one tick. Training averages cross-entropy over responses. Each sequence starts fresh. This is a parallel input adapter on the existing recurrent block, with no need to learn serial bit parsing.

- **Fixed** draws one secret k-subset per seed for the whole run. Each independent prompt has a deterministic XOR label. Evaluation draws independently with replacement, so small input spaces can repeat training vectors.
- **Document** redraws the subset per sequence. Independent uniform prompts carry no information about the subset. Each answered example eliminates inconsistent hypotheses. The uniform rule predictor averages over all subsets without using earlier examples.
- **Rolling** starts with n fair bits. Every generated bit replaces the oldest bit in the next window. With probability 0.05 redraw the rule uniformly, potentially picking the same one. With probability 0.125 generate an independent fair bit instead of the rule output. Score the conditional likelihood of every generated bit under teacher forcing. The model sees overlapping windows and the previous answer. This gives it redundant access to the newest bit. No hidden masks or change flags are exposed.

The causal oracle maintains one weight per rule, predicts with the weighted mixture, multiplies by the likelihood of the observed bit, normalizes and mixes in the uniform refresh prior. For rolling, a uniform prior alone misses correlations between rule and current window. The window-only oracle propagates the joint distribution over all windows and rules, summing over both possible oldest bits each step. It conditions only on the current window and position. Exact window enumeration runs through n=10, rule enumeration through 8,192 possibilities.

## Findings

Fixed refers both to a task with constant support and an arm with head delays 0, 1, 2 and 4. The two choices are independent. All tick counts below are additional updates after the observation.

| Pilot | First read | Seven ticks | 64 ticks |
|---|---:|---:|---:|
| k4fixed, seed 0 | 86.11% | 92.80% | 32.37% |
| rep1, seed 1 | 49.29% | 50.71% | 50.71% |
| rep2, seed 2 | 50.00% | 50.02% | 50.02% |
| rep0, seed 0 trained without pauses | 100% | unsampled | 49.68% |

Seed 0 repaired 310 and broke 36 of 4,096 answers by tick seven. At two ticks it fell to 84.03%. This is a transient gain within a selected run. The immediate-only fit solved the same examples with less computation. The learned and synchronous k4 arms stayed near chance. Three-bit parity saturated at the first read with pause training (p7 and n64). Without pauses p0 fell from perfect to 27.2% after two extra ticks. All three five-bit fits stayed near chance.

| Final response, bits per prediction | Current prompt and position | Stream at 0 | Stream at 7 | Full history oracle |
|---|---:|---:|---:|---:|
| Document, 6 bits, k=2, position 7 | 0.9402 | 0.9423 | 0.947 | 0.1047 |
| Rolling, 6 bits, k=2, position 12 | 0.9009 | 0.7896 | 0.8944 | 0.6091 |

Both sequence pilots used learned delays and seed 0 with 2,048 evaluation sequences. Lower is better. The rolling model captures about 38% of the available reduction in log loss on the first read and 2% after seven updates. Swapping all earlier state while keeping the final prompt costs 0.2602 bits on rolling. Swapped histories can contradict the window, so use the exact window comparison for evidence of useful history. These measurements do not isolate an advantage of learned scheduling. The pause and immediate training regimes match examples and optimizer steps, with different compute costs.
