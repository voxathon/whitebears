# One-pass stochastic block head

Run on a state cache made by block_head. The default cache is runs/qwen_states.pt.

```cmd
uv run python -m whitebears.trajectory --decode --judge
```

Training and evaluation of the heads only need the local cache. The optional `--decode` loads the original tokenizer to write examples, and `--judge` loads the frozen causal LM after training to score the blocks. Omit both for a cache-only run. If memory is tight, reduce `--chunk` for the vocabulary projection and `--draws` for the judge. The experiment takes fixed-length blocks, including tokens after any EOS.

## Shared latent experiment

To compare both new heads with the original stochastic head in Windows CMD, use the cache from block_head.

```cmd
uv run python -m whitebears.trajectory --arms global hierarchical cvae --decode --judge
```

To skip refitting the original, omit `cvae`. The default without `--arms` remains deterministic plus cvae. Each arm gets the same sampled windows, supervised positions and decoder initialization. The new arms have additional trainable prior and posterior parameters. They change both the latent layout and the prior, so this experiment cannot isolate those two effects.

| Arm | Random inputs at H=64 | Prior |
| --- | --- | --- |
| cvae | 63 independent 16-dimensional draws | Fixed standard normal |
| global | One 128-dimensional draw | Diagonal Gaussian conditioned on prefix state |
| hierarchical | One 64-dimensional draw plus eight 8-dimensional draws | Global conditioned on prefix, local conditioned on prefix, group and global draw |

The shared draw shifts and modulates learned position queries. Hierarchical local draws are produced together and added to contiguous groups of queries before bidirectional decoder attention. At H=64 the groups cover seven sets of eight positions and one of seven. For fewer than eight learned positions, the number of groups shrinks. The old `--latent` option only sets the local baseline width.

The training posterior uses one bidirectional layer over future states with prefix and position information. For global it pools over all learned positions. Hierarchical adds group pooling. KL is the sum over latent coordinates per block, divided by H−1 for the training loss. The hierarchical local KL is conditional on the sampled posterior global code. Both units are in the posterior results.

At inference `head.generate(prefix, weight)` takes a batch of final prefix states and the frozen output matrix on the same device. It returns [batch, H] greedy IDs with one decoder traversal, retaining the original +1 prediction. Only the prior runs. Evaluation chunks the vocabulary projection to reduce peak memory. The frozen LM judge is optional offline analysis, never an acceptance filter.

The original stochastic baseline still uses the keys prior, posterior and shuffled. The new arms prefix those keys with their names. In results.json, coordination reports mean shuffled minus intact judge NLL, paired wins and the adjacent repetition rate after shuffling. A positive delta can simply mean the shuffled sequences broke up repeated tokens. Read samples.json before interpreting it as grammatical structure.

For horizons with more than eight learned tokens, group_repeat reports adjacent matches within and across the eight groups, excluding the original +1 position. The same partition is applied to every arm, including controls with no group structure.

### Shared latent CPU pilot

Using the reflowed SmolLM2-135M setup described below, I ran 300 updates per arm at width 64 and scored four draws for each of eight held-out prefixes. Results are exploratory. The marginal NLL column scores held-out prose. The two repetition columns apply the same group boundaries to all three heads.

| Prior | Marginal NLL | Draw disagreement | Repeat inside | Repeat across |
| --- | ---: | ---: | ---: | ---: |
| Original cvae | 7.1556 | 83.83% | 15.63% | 15.18% |
| Global | 6.7829 | 15.48% | 83.35% | 83.04% |
| Hierarchical | 6.9565 | 53.97% | 85.68% | 50.89% |

In the hierarchical samples, 1,508 of 1,760 within-group neighbors matched and 114 of 224 boundary neighbors matched. Shuffling across draws dropped aggregate adjacent repeats from 81.75% to 53.58%. The frozen judge can prefer repeated words even when they form no meaningful phrase.

| Prior | Frozen LM NLL | Shuffled NLL | Intact wins |
| --- | ---: | ---: | ---: |
| Original cvae | 4.6023 | 4.5804 | 4/8 |
| Global | 1.4899 | 1.5919 | 5/8 |
| Hierarchical | 2.3059 | 3.1245 | 8/8 |

The frozen LM scored the reference at 2.5604. One global draw was “ to” followed by 63 commas. Greedy repetition makes the judge score misleading here. Replaying all three checkpoints through the one-call generator reproduced every saved token. The first eight prefixes from an eight-example validation draw differ from the first eight drawn with a 64-example setting, so compare only within this table.

## Original local baseline

### What the model gets

For a prefix ending at t, the original frozen output projection of h[t] supplies offset +1. A small bidirectional transformer takes the same h[t], learned position vectors and one Gaussian vector at each of the other 63 positions. It predicts h[t+1] through h[t+63] simultaneously. The original unembedding maps those states to distributions for offsets +2 through +64. Greedy readout isolates variation due to noise. The sampled block never reenters the head. No gold continuation, reference hidden states or tokens from earlier generated positions enter the prior path. There is no verification step.

The deterministic arm uses zero noise. It shares the decoder design, initialization, sampled offsets and training windows with the conditional VAE. The VAE also has a training-only encoder. For each future position that encoder sees the corresponding target hidden state and predicts the mean and log variance of a diagonal Gaussian. The decoder is trained on samples from that posterior. The objective adds three losses.

- Full-vocabulary token cross-entropy on uniformly sampled positions, four per training prefix by default.
- Hidden-state MSE divided by mean squared target magnitude, weighted by `--mse`.
- Posterior KL to the standard normal, summed across latent dimensions and averaged over positions. Its weight ramps up to `--beta` over the first quarter of training.

## Interpretation

Read `results.json` and, if enabled, `samples.json` in the printed directory. The run saves both head checkpoints and greedy blocks. These files can contain private data and are ignored by Git.

- **prior** is the deployable stochastic path. **posterior** is an oracle reconstruction diagnostic that reads future states. Never compare its score as if it were a deployable model.
- **nll** averages probabilities over draws at each offset before taking the log. This is a marginal score, not a joint likelihood. **mean_draw_nll** averages after taking the log. **hit** counts greedy matches across all draws. All exclude +1.
- **disagreement** compares consecutive draws cyclically under fixed conditioning. **adjacent_repeat** compares adjacent learned tokens within a draw. **dominant_share** counts the most common greedy token across all learned positions.
- **judge** measures teacher-forced NLL under the original LM on offsets +2 onward, including the actual prefix and the candidate's first token. The shuffled control independently permutes draw indices at each offset within a prefix. This preserves each offset's token histogram exactly. A lower original score than shuffled suggests useful interactions, but repetition can itself be highly predictable. Inspect examples.

## CPU pilot

SmolLM2-135M, FP32, seed 42. Used the two Gutenberg books in BLOCK_HEAD.md, reflowing each paragraph with space-joined whitespace-separated words and joining nonempty paragraphs with two newlines. Cached 16,384 training and 4,096 validation tokens in segments of 512. Used width 64, depth 2, 300 steps per arm, batch 8, four supervised offsets per prefix and four draws for 64 held-out examples. All other settings followed the defaults. The scoring pass below used the first eight of those examples only.

| Path | Marginal NLL | Top-1 hit | Adjacent repeat | Dominant share |
| --- | ---: | ---: | ---: | ---: |
| Deterministic | 7.0311 | 0.97% | 83.32% | 42.01% |
| Prior | 7.2313 | 2.10% | 16.06% | 20.26% |
| Posterior (oracle) | 5.8324 | 10.39% | 14.16% | 18.48% |

Prior disagreement reached 83.04%. The frozen LM scored the intact prior blocks at 4.1854 nats, shuffled at 4.1556, reference at 2.7589 and the highly repetitive deterministic blocks at 1.2478. Changing the noise clearly changes the words. There was no convincing fluency benefit from keeping the positions together. This small pilot tests the implementation and failure modes. It does not establish the limits of a trained block generator.
