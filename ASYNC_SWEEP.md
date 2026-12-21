# Phase I — Single-layer delay sensitivity

From the repository root on the 4060, run

```powershell
git pull --ff-only
uv run python -m whitebears.async_sweep
```

Use the existing Qwen2.5-1.5B-Instruct paper-mode replication cache. No weight
updates. Share the printed runs/async_sweep_.../async_sweep.json when complete.

- Default language sample uses up to 1,024 next-token targets from the WikiText-2
  raw test split, taking paragraphs of at least 150 characters in dataset order.
  The earlier lens calibration used WikiText-103 train. This small sample screens
  for damage. It is not a benchmark of general ability.
- For offline use pass --text followed by a local UTF-8 prose file. Keep that
  choice fixed for comparisons. Only the token hash and count enter the report.
- Quick check with `--layers 21 --sentences 1 --tokens 128 --no-refine`.
- For memory pressure start a fresh run with `--batch 1 --chunk 8`.
- The JSON is replaced atomically after every arm. To resume a default run,
  use the following PowerShell commands. Repeat any nondefault flags except
  --text, since token IDs are cached locally. A resume recomputes clean and
  skips finished edits after checking metadata and the clean don't-think ranks.

```powershell
$run = Get-ChildItem runs -Directory -Filter 'async_sweep_*' |
    Where-Object { Test-Path (Join-Path $_.FullName 'async_sweep.json') } |
    Sort-Object Name -Descending | Select-Object -First 1
if (!$run) { throw 'No saved sweep found' }
uv run python -m whitebears.async_sweep --resume $run.FullName
```

## Intervention

For each decoder block separately, after attention output projection and
before residual addition, deliver (1 - mix) A[t] + mix A[t-1]. Set A[-1] to
zero. Shift across the entire input including the prompt. Each independent
sequence and each 128-input language block starts empty. No wraparound,
no state across examples, no KV-cache decoding. Full-sequence teacher forcing
implements the timing intervention, with no inference speed claims.

- clean is the untouched run, equivalent to mix zero.
- L21_1 delays block 21 by one token. L21_off zeros its attention output.
  The residual path and MLP remain live. All layers are numbered from one.
- All 28 blocks get both arms. Then test mixes 0.25, 0.5 and 0.75 on L21 if
  included, the layer with the largest absolute change in text NLL and the
  layer with the largest absolute change in the noun margin gap under delay.
  Duplicate choices run once. Selection is exploratory. --layers restricts
  both stages and --no-refine stops after delay and ablation.

## Outputs

The terminal shows text NLL change, KL(clean || arm) on text, teacher-forced
copy accuracy averaged across prompts, the absolute think minus don't-think
noun margin gap and its change, and don't-think paired scores at L20–22.
NLL, KL, log probability and margin use natural logs. Positive dNLL means
worse prediction. Compare each delay with both clean and the same-layer off arm.

The JSON stores absolute scores. Each condition includes copy NLL, KL,
accuracy, named noun log probability, named noun margin over the other 19
nouns, margin by noun and sentence, and the full layerwise paired trajectory.
The copy protocol excludes the first prediction as in the original audit.
Averages give equal weight to each sentence after averaging its positions.
The lens uses frozen original directions and recomputes a position-aligned
neutral baseline under each edit. Paired ranks compare the named score against
other prompts in the same arm, with half credit for ties. An altered readout
can reflect lens misalignment. Inspect final margins and copy quality too.

Local NPZ files store text columns NLL, KL and accuracy. Keys ending in _out
have axes noun, copy position, metric (same three columns followed by all noun
log probabilities). Keys ending in _lens store noun, layer, scored candidate
after mean pooling. These arrays and tokens.json are gitignored.

This measures sensitivity of an unadapted model. It cannot establish performance
after retraining, effects of multi-layer conversion or access to changing cues.

Run CPU tests with `uv run python -m pytest -q src/whitebears/test_async_sweep.py`.
