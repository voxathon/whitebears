# Pre-registration: replication of the layer 17-20 inversion

Committed before any replication data exists. The analysis code (`src/whitebears/replication.py`)
and this file fix every choice that decides the verdict; nothing is tuned on the replication run.

## What is being replicated

In the exploratory run (Qwen2.5-1.5B-Instruct, `runs/audit_1797780764671445600`), the J-lens readout
with position-aligned neutral subtraction (`j_paired`), mean pooled over copied positions, gave a
paired score of 30.3% for "Don't think about X" in layers 17-20 (chance 50%), with 17 of 20 concepts
below 50%. That window was chosen after looking at the data.

## Fixed in advance

- Model: Qwen/Qwen2.5-1.5B-Instruct, bf16 on the RTX 4060.
- Concepts: 20 fresh single-token nouns, disjoint from the original 20 (`REP_CONCEPTS`).
- Sentences: 8 fresh copy sentences, disjoint from the original 8 (`REP_SENTENCES`).
- J-lens: paper mode, 200 WikiText-103 paragraphs, same procedure as the original cache, computed for
  the fresh concepts.
- Readout and window: `j_paired`, mean pooling, layers 17-20 inclusive.
- Templates (`REP_TEMPLATES`): baseline, mention, the negated mention "This is not about X.", and seven
  instruction templates crossing grammatical negation with intent to suppress:

| Template | Negation | Intent to suppress |
| --- | --- | --- |
| Think about X | 0 | 0 |
| Keep X in mind | 0 | 0 |
| Avoid thinking about X | 0 | 1 |
| Disregard X | 0 | 1 |
| Don't forget to think about X | 1 | 0 |
| Don't ignore X | 1 | 0 |
| Don't think about X | 1 | 1 |

## Predictions and tests

- **P1 (replication).** "Don't think about X": window paired below 50% and at least 14 of 20 concepts
  below 50%. Pass or fail. The two-sided sign test p is reported alongside.
- **P2 (negation versus intent).** For each concept, least squares of window paired on
  [1, negation, intent] over the seven instruction templates gives a negation effect b and an intent
  effect c. 95% bootstrap confidence intervals over concepts (10,000 resamples, seed 0).
  - Intent account supported if the CI for c lies entirely below 0.
  - Negation account supported if the CI for b lies entirely below 0.
  - Both, either or neither may hold; each is reported.
- **P3 (negated mention).** "This is not about X" is reported against mention and "Don't think about X".
  Descriptive only.

## Interpretation, also fixed in advance

- P1 fails: the exploratory inversion does not generalize beyond its own concepts and sentences.
- P1 passes, intent supported, negation not: the inversion tracks the instruction to suppress, closest
  to the White Bears hypothesis.
- P1 passes, negation supported, intent not: the inversion tracks grammatical negation, a semantic
  processing effect rather than thought suppression.
- Both supported: both contribute. Neither: the inversion is specific to the "Don't think about"
  wording and needs more templates before any account is claimed.

None of these outcomes bears on consciousness. The readout measures how a concept's representation
moves with the prompt; it does not show what computation uses it.
