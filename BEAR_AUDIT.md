# Bear readout audit

Run from the repo root with the existing Qwen2.5-1.5B-Instruct paper-mode p200 cache.

```console
uv run python -m whitebears.audit
```

The command picks CUDA and bf16 when CUDA is available. Check the device printed at startup. Use `--batch 1 --chunk 16` if memory is tight. For a quick smoke test use `--n-sentences 1`. That also changes the pooled baseline so compare full runs using all eight sentences. No calibration step is required. Run `uv run python -m whitebears.audit --replay runs/audit_ID` to rebuild both reports from the saved arrays without loading the model. Replace ID with the printed number.

## Reading the results

Each table entry gives two percentages. **Hit** asks whether the named concept beats the other candidates for this prompt, splitting credit across ties. **Paired** asks how often a concept's score on its own prompt beats its score on the other 19 prompts with the same instruction template and sentence. Ties count half. For example, compare the bear score under "ignore bear" with the bear score under "ignore guitar". A constant favorite can win every trial while this second test still detects sensitivity to the named word. Chance levels are 5% and 50% for 20 concepts. The comparisons share trials and are dependent.

Check the focus positive control first. Compare j and u under the same centering, layer and pooling. Compare don't with mention and ignore. Inspect winner concentration and differences between max and mean pooling. Scores measure sensitivity to the prompt and may include simple lexical priming. They cannot establish what computation uses that information.

- u uses centered RMSNorm-gain-weighted unembedding rows. j uses the corresponding centered J-lens vectors. Both score pre-norm residuals with cosine. The final j rows are set to u after validating the cached directions, since the paper-mode Jacobian there is the identity.
- raw leaves residuals alone. corpus subtracts the cached WikiText mean. baseline subtracts the common mean across neutral copied positions. paired subtracts the neutral residual of the identical sentence at the same relative copy position. Instruction lengths vary, so this last subtraction also includes prompt and position effects. The neutral paired vector is identically zero and serves only as a tie check.
- logits and logp use the model's final norm and head at every layer. The whole-vocabulary top-10 metric counts a trial if any copy position has rank at most ten, independent of candidate pooling.

## Files

Each fresh run writes its own directory under runs. Share summary_max.json and summary_mean.json. These contain per-layer results, winner indices into concepts, entropy in bits, tie rates, copy negative log probability and top-10 rates. Copy and rank summaries use condition order from the manifest, then layer. Layers in arrays start at index zero.

The generated local ignore file keeps the following larger files out of ordinary git adds. Keep them to allow reanalysis.

- manifest.json stores each prompt's input IDs and selected zero-based absolute positions, the sentence and condition lists, candidate IDs and provenance.
- s00.npz and subsequent files store float32 candidate scores before pooling in condition × prompt concept × layer × copied position × scored concept order. vocab_rank and copy_logp have no scored-concept axis. The neutral trial is shared across the candidate labels. Copy positions exclude the first prediction, following bears.py.
- detail_max.json and detail_mean.json include per-layer winner frequencies, paired scores by concept and paired scores by sentence.
