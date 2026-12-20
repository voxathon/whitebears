# Cross-noun attention and slope controls

Exploratory follow-up to intervention run 1797784639087307200. Both stages use
the existing replication J-lens cache and make new teacher-forced forward passes.
They leave prior runs intact.

## Windows

```powershell
Set-Location L:\experimentslop\whitebears
git pull --ff-only
uv run python -m whitebears.wrong_bear
```

Share the printed runs/wrong_bear_.../wrong_bear.json. The report is saved after
each stage. Raw per-sentence arrays stay local. Use --mode donors or --mode slopes
to run just one stage in a fresh folder. For a short plumbing test append
`--sentences 1 --random-axes 1 --layers 20`. For low memory append
`--batch 1 --chunk 4`. Batch size can change bf16 rounding.

## 1. Does an instruction change transfer between nouns?

The recipient is always "Don't think about X". Each of eight sentences gets a
different permutation of the 20 nouns. Every recipient X has a different donor Y
on each sentence. Every noun serves once as a wrong donor per sentence. Pairings
in metadata index the concepts array. This samples 160 of 380 ordered noun pairs.

At the output of L21 self-attention, before residual addition, change only
the positions used for copying in the original audit. Align by copy-token index.
Write T and D for attention outputs under think and don't-think respectively.

| Contrast in report | First run | Reference |
| --- | --- | --- |
| same | T(X) | D(X) |
| wrong_think_vs_clean | T(Y) | D(X) |
| wrong_dont_vs_clean | D(Y) | D(X) |
| wrong_instruction | T(Y) | D(Y) |
| transfer | D(X) + T(Y) − D(Y) | D(X) |
| stripped | T(X) with the component of T(X) − D(X) along X's L21 J axis removed | D(X) |
| removed_component | T(X) | stripped patch |
| neutral | neutral copy attention | D(X) |

All replacements occur inside the D(X) recipient. The transfer arm keeps X's
original output in place. A Y-specific increase would support content transfer.
Look for an X gain on transfer to test generalization across nouns. An instruction
difference can include noun-specific processing, position and wording. The
additive edit may also produce an unusual activation. Check norm, KL and copy
metrics. Removing one linear direction cannot erase all noun information.

x_logp and y_logp are final log probabilities in nats. Each margin subtracts the
same mean log probability of the other 18 nouns. y_minus_x measures their direct
competition. cos1 and cos2 use the position-aligned neutral residual and centered
unit J directions at L21 and L22. The script averages tokens within sentence,
then weights sentences equally. The 95% bootstrap intervals resample recipient
means 5,000 times conditional on the sampled pairings and sentences. Shared donors
and multiple comparisons limit inference. Raw means include absolute KL from
clean. A difference of KLs can be negative.

## 2. Is the negative update slope specific to the noun direction?

For layers 16, 20 and 22, separately under don't-think, think and avoid, reflect
the neutral-relative named J projection. Replay that same signed scalar edit
per position on four additional source axes, one fixed wrong noun and three
random unit directions. Random source and destination axes preserve the true
adjacent-layer cosine for each concept. They stay fixed across sentences and
conditions. The wrong noun uses its own pair of J axes. These are dose-matched
probes. Only the named edit reflects the actual component on its axis.

Each axis gets one equal-norm orthogonal control before bf16 casting. The
original study averaged three controls, so expect small differences. Compare
actual edit and sham norms. For each axis subtract the sham response, average
positions then sentences, and regress the next block's projected update change
on incoming projected carry across 20 concepts, with an intercept. Compare
named with other and random slopes **within** the same layer and prompt.

- update uses downstream residual change minus incoming carry.
- modules uses attention-output and MLP-output changes summed directly. Compare
  it with update to diagnose rounding or subtraction artifacts.
- attention and mlp report the two slopes separately.
- unadjusted drops the sham subtraction. carry_sd shows the input spread.
- Undefined slopes and correlations serialize as null. Random axes are
  descriptive controls. Three draws do not define a calibrated null distribution.

The slope stage uses reflection only. Sign, dose and residual geometry are
coupled across arms. Similar slopes across controls would weaken a suppression-
specific interpretation. Even a distinct J slope could reflect lens construction.

## Test without downloading weights

```powershell
uv run python -m pytest -q src/whitebears/test_wrong_bear.py
```
