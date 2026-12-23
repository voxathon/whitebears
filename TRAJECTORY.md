# One-pass stochastic block head

Run on a state cache made by block_head. The default cache is runs/qwen_states.pt.

```powershell
uv run python -m whitebears.trajectory --decode --judge
```

Training and evaluation of the heads only need the local cache. The optional `--decode` loads the original tokenizer to write examples, and `--judge` loads the frozen causal LM after training to score the blocks. Omit both for a cache-only run. If memory is tight, reduce `--chunk` for the vocabulary projection and `--draws` for the judge. The experiment takes fixed-length blocks, including tokens after any EOS.

## What the model gets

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
