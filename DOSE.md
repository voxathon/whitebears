# Can a shared attention edit move noun availability both ways?

Exploratory follow-up to wrong_bear_1797785641695255700 on Qwen2.5-1.5B-Instruct.

## Windows

```powershell
Set-Location L:\experimentslop\whitebears
git pull --ff-only
uv run python -m whitebears.dose
```

Use the existing replication cache. The runner recomputes attention outputs and
writes a new runs/dose_* folder. Share dose.json. Per-sentence NPZ files stay
local. For a short test use --sentences 2 --controls 1. For CUDA memory pressure
use --batch 1 --chunk 4. Changing batch size can change bf16 rounding.
Test without downloading weights with `uv run python -m pytest -q src/whitebears/test_dose.py`.

## Design

For each noun and sentence take the L21 attention output under think minus
the output under don't-think at the position-aligned teacher-forced copy
positions used in the replication. Add alpha times a donor vector to the
recipient attention output before residual addition. Both recipient conditions
receive the same signed doses −1, −0.5, 0, +0.5 and +1. Zero reuses the clean run.
The default --layer 20 selects the block immediately following L20.

| Vector | Estimation |
| --- | --- |
| same | Same sentence and position, mean over the other 19 nouns |
| pooled | Same donor set, averaged over copy positions and broadcast |
| cross | Other 19 nouns and other 7 sentences, averaged within sentence then equally across sentences, broadcast over positions |
| fold | Same sentence exclusions as cross, one common vector for each group of ten recipients, estimated from the opposite group of ten nouns |
| stripped | Cross with the recipient's centered unit L21 J-axis component removed before casting, without rescaling |

Pooled versus cross isolates the change in sentence pool from loss of position
alignment. With fold, the held-out noun cannot be inferred from which individual
donor was omitted. Folds are fixed across sentences. Stripping explicitly uses
the recipient axis and tests the role of one linear component only.

At both unit doses, cross and fold have two additional control families. Random
directions are Gaussian. Sign controls flip roughly half the donor differences
before averaging (9 vs 10 or 5 vs 5). Both match the corresponding intended norm
before casting. Two draws of each by default use consistent signs and random
directions across sentences and recipients within a fold. The contrasts average
over draws. Check realized norm differences and projection after bf16 rounding.

## Reading dose.json

Start with fold peer_margin at +1 on don't-think and −1 on think. A positive
first effect and negative second effect relative to clean and both controls,
with a graded curve, would support bidirectional transfer. Compare cross and
stripped for a change in output despite removal of direct alignment. Wording,
position, instruction length and copying context remain possible explanations.

- results contains one record per recipient instruction. clean holds absolute
  means. curves holds changes from clean. contrasts holds paired differences
  between edits, including each unit endpoint minus each control family.
- margin compares named log probability with the other 19 nouns in nats.
  peer_margin uses just the nine other nouns in the recipient fold. This excludes
  all fold donors. The printed five-dose table uses margin throughout.
- logp, nll, accuracy and kl track the named token, copying loss, top-one copy
  accuracy and full-vocabulary KL(clean || edited). cos1 and cos2 are neutral-
  relative J cosines in the edited block and the following block. projection
  measures the signed realized attention edit along the edited block's J axis.
- Average positions within each sentence then weight sentences equally. Intervals
  resample the 20 recipient means 5,000 times. Shared donors, folds and sentences
  limit independence. Treat intervals as descriptive, conditional on these
  vectors. They do not cover uncertainty from rebuilding the donor pool.
