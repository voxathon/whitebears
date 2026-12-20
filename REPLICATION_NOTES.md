# Replication analysis addendum

The original [registration](PREREG.md) and its thresholds remain frozen at da85f86.
This addendum records a sign-test correction and a supplementary analysis motivated by a
synthetic counterexample. Report the registered results separately.

## Running

For new data, run the following from the repository root on the RTX 4060.

```sh
uv run python -m whitebears.jlens --set replication
uv run python -m whitebears.audit --set replication
uv run python -m whitebears.replication runs/audit_rep_<id>
```

For an existing replication audit with the original sentence arrays, only the last command is
needed. The original exploratory eight-sentence set lacks the required instructions.

The audit checks the model, concepts, paper mode, 200 prompts and 128-token calibration
limit before loading the model. New caches record corpus, precision, device, GPU and revision.
The verdict checks the recorded metadata, including the actual model source requested by the
audit. Metadata cannot authenticate weights. A custom source path, missing legacy fields,
or mismatched setup produces replication_exploratory.json with reasons in verdict.protocol.
A matching run produces replication_verdict.json. Check the path printed by the CLI since an
older verdict file can remain alongside an exploratory report.

## Reading the report

- P1 keeps the registered mean and 14-of-20 rule. Only the auxiliary two-sided sign test
  discards ties within 1e-12 of 0.5. With no non-ties the p-value is null. Failure means this
  sample missed the criterion. It cannot establish absence in all new samples.
- P2 keeps the registered additive fit and flags. A dip confined to "Don't think about X"
  from 50% to 30% yields two coefficients of -8 percentage points even when every other
  instruction is exactly at chance. The flags alone cannot attribute a mechanism.
- The supplementary verdict.held_out uses the two wordings in each of cells 00, 10 and 01.
  Within each concept, negation = 10 minus 00, intent = 01 minus 00, predicted 11 = 10 + 01
  minus 00. The interaction equals observed 11 minus predicted 11. Predictions are unbounded
  additive estimates. All four quantities include per-concept values and 95% intervals from
  10,000 paired concept bootstrap resamples with seed 0. JSON uses fractions throughout.
- A negative interaction means a deeper dip than the other six instructions predict.
  The lone wording in cell 11 leaves wording and interaction confounded. The intervals
  condition on the chosen sentences and templates. P3 remains descriptive.
