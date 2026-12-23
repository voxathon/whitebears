# Does the frozen teacher retain timing information?

Run from the repository root with an existing block_head run and its state cache.

```powershell
uv run python -m whitebears.teacher_horizon runs/block_head_1797942796852652300 --prefixes 8 --draws 128 --batch 16
```

Increase `--prefixes` to 256, or omit it for all original validation examples. The sampler first reconstructs the entire seed-42 prefix set, so extending a run preserves every earlier example. Use the full set for a direct comparison with horizon.py. Override a moved cache with `--cache PATH`. The model is loaded once from its recorded revision if available. This requires inference, no training or head checkpoints. The intended backbones are Qwen2.5 and SmolLM2 with ordinary linear output heads.

The default folder is `teacher_d128_s42` inside the run. Each completed prefix is saved atomically. Repeating the command skips completed prefixes and rebuilds results.json, teacher.svg and text.svg for the requested prefix count. A smaller count summarizes the first N without deleting any samples. To change batch size, device, temperature or precision use a new `--out PATH`. Try batch 8 if needed. Do not run concurrent writers in one folder.

## Reading the numbers

For each prefix, draw two independent groups of ancestral continuations from the full temperature-scaled softmax. With 128 draws this is 64 per group. Use fixed token horizons, including after EOS, with no chat wrapper, stopping, top-k or top-p filtering. Average conditional probability vectors across trajectories at each offset. Offset 1 is sampled to generate trajectories but excluded from scoring.

- **teacher** scores the first group's estimated marginal against the second group's soft target, then averages with the groups exchanged. This avoids rewarding chance matches from scoring a sample on itself. Finite sampling still biases log scores. Check stability across draw counts.
- **text** scores the pooled marginal against the original validation tokens for comparison with the trained heads. Teacher-generated histories and corpus continuations may differ.
- **perm** is mean NLL after uniformly permuting offsets within a band minus correctly ordered NLL, computed exactly. **rev** reverses offsets. **mix** replaces all predictions with their probability average within that band. Positive deltas favor the true ordering. Logs use a probability floor of 1e-30.
- **L2** is the average dot product between the two groups' probability vectors after subtracting each group's mean vector across the band. This estimates mean squared deviation from a stationary marginal without the positive noise floor of a single sample. It can be negative from sampling noise.

For offsets 17–64, near-zero permutation penalties and near-zero L2 are consistent with weak temporal specialization. A large teacher penalty alongside a small trained-head penalty warrants checking the text result before attributing the difference to training. The population teacher marginal conditions on the full prefix. A head receiving only one final hidden state has less information available. A few prefixes can be dominated by repetitive passages. Overlapping validation windows are dependent.

Matrix rows are predicted offsets and columns are scored offsets. Each SVG shows raw NLL and column-centered advantage. The numeric matrices and band scores are in results.json, with individual contributions and segment indices in the prefix NPZ files.
