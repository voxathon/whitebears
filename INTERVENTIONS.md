# Intervening on the L20–21 rebound

Exploratory follow-up to replication run 1797782899418339700. No training or new
calibration is required with the replication cache already in runs/.

## Run on Windows

```powershell
Set-Location L:\experimentslop\whitebears
git pull --ff-only
uv run python -m whitebears.intervene
```

The default is all 8 sentences, all 20 nouns, layer 20, 3 controls per intervention,
seed 0, bf16 on CUDA. The command uses the paper-mode p200 replication cache, checks it
against the loaded tokenizer and weights, and writes a new runs/intervene_* directory.
It makes fresh forward passes. The earlier audit arrays cannot replace them.

- For a short pipeline check append `--sentences 1 --controls 1`. Keep it separate from the full run.
- For CUDA memory pressure append `--batch 1 --chunk 4`. The second bound limits simultaneous
  full-vocabulary logit rows. A batch size change can alter bf16 rounding.
- A missing cache can be rebuilt with `uv run python -m whitebears.jlens --set replication`.
- Share the printed intervention.json. Per-sentence s00.npz through s07.npz stay local.
- Run tests without a model download with `uv run python -m pytest -q src/whitebears/test_intervene.py`.

## Measurement

Layer numbers are one-based. Each prompt teacher-forces the same sentence. At every
copy position used by the original audit (excluding the first prediction), edit the
don't-think run. Match donor and baseline by copied-token index, even when the prompt
lengths differ. No edits touch the instruction or the sentence in the user prompt.

For the first three edits use the audit's centered unit J direction for the named
noun at L20. Let a be the signed projection of the residual minus the neutral
copy residual. Apply the corresponding change along that axis before L21.

| Arm | Manipulation |
| --- | --- |
| clean | Untouched don't-think |
| think | Untouched positive instruction, used as donor |
| erase | Set a to zero |
| reflect | Set a to −a |
| think_projection | Replace a with the donor's neutral-relative projection |
| think_attention | Replace the entire L21 attention output before residual addition |
| think_mlp | Replace the entire L21 MLP output before residual addition |

Each control randomly flips coordinate signs of the edit, projects away the edited
axis (the donor difference for full module patches), then rescales to the requested
per-position norm. Sign patterns are shared across positions and arms for a prompt.
Matching holds in float32 before casting. Check realized edit_norm ratios near 1
and the control abs_edit_cosine near 0. Tiny edits can round away. Full module
patches also transfer other differences between instructions.

## Reading intervention.json

Start with means.clean. Approximate reference paired scores are 36.0%, 70.5%,
93.8% at L20, L21, L22. Investigate substantial departures before interpreting edits.
The main comparison is erase minus matched controls on paired1, with paired2 as
a persistence check. All other contrasts are exploratory.

- cos0/1/2 use the corresponding layer's neutral-relative cosine. paired0/1/2
  compare each edited named score with the frozen 19 clean don't-think prompts
  naming other nouns, using the same scored noun and sentence. Average positions
  first and give ties half credit. Only clean should reproduce the original audit.
- proj0/1/2 are signed unnormalized projections. incoming_on_next and block_on_next
  split proj1 into incoming residual and block contribution along the L21 axis.
- carry is the actual L20 edit projected on the L21 axis. update is the change
  in L21's residual increment along that axis. Their sum equals the change in
  proj1 versus clean. attn_change and mlp_change decompose the increment up to
  residual-add rounding. A patch inside L21 directly contributes to update.
- target_logp is the final log probability of the named noun. noun_margin subtracts
  the average log probability of the other 19 nouns. copy_nll and copy_accuracy
  measure next-token copying. kl is full-vocabulary KL(clean || arm) in nats.
  The displayed KL contrast can be negative. Check absolute KL under means.
- edit_minus_orth reports mean edit minus mean control, versus_clean, control_mean,
  per-concept and per-sentence contrasts, and 95% percentile intervals from 5,000
  paired concept resamples. Positions are averaged within sentences, sentences
  weighted equally. JSON uses fractions, terminal paired changes use percentage points.
  Each npz stores arm__metric arrays by concept and position, paired ranks by
  concept and bank0/1/2 by clean prompt and scored candidate.

A rank shift alone can arise from direct residual carry, normalization or a change
in the readout direction. Inspect update and the output metrics before inferring
a downstream response. The interventions test sensitivity to these specific edits.
They cannot establish a general suppression mechanism or conscious access.
