# Centered one-pass block experiment

From the repo root in CMD, using the existing `runs/qwen_states.pt` from block_head, run the full comparison with

```cmd
uv run python -m whitebears.temporal --decode --judge
```

For a shorter comparison of the mean/residual split and the two versions of the combined loss, use

```cmd
uv run python -m whitebears.temporal --arms center both anchored --decode --judge
```

Omit both flags for cache-only training and validation. The optional tokenizer and judge load after training. The judge runs four scoring passes per arm if all shuffles change the samples. Reduce `--examples` to shorten evaluation or `--chunk` to limit the vocabulary projection allocation. The old hierarchical baseline remains available via `python -m whitebears.trajectory --arms hierarchical`.

## What changes

The input is the frozen LM state at the end of a prefix. Its original projection supplies token +1. A hierarchical latent draw drives one bidirectional decoder over 63 position queries. One linear readout of pooled features predicts the block mean. Another readout predicts per-position residuals, whose temporal mean is subtracted exactly. The sum goes through the frozen vocabulary projection for tokens +2 through +64. Call `head.generate(prefix, weight)` for one parallel proposal. No future states, verifier or resampling loop enter that path. This experiment does not update a production KV cache or benchmark throughput.

All arms train on the same sampled windows, CE positions and posterior noise. The validation windows use seed 42 for compatibility with trajectory. The posterior has access to the teacher future during training and reconstruction diagnostics only. The prior uses a separate generator for its training draws.

| Arm | Added training signal |
| --- | --- |
| center | Posterior token CE, annealed KL, and the average of mean and residual reconstruction errors, each normalized by its own target energy |
| velocity | center plus normalized MSE of adjacent state differences, including direction, on the posterior path |
| variation | center plus a second, prior-only draw during training. Match sorted RMS jump sizes over rows and positions at each lag of 1, 2, 4, 8 and 16 |
| both | velocity and variation together |
| anchored | both plus CE on the prior draw at the same sampled positions, weighted by 0.25 |

The coefficients are `--velocity`, `--variation` and `--anchor`. Jump lengths can match under a complete reversal, and the pooled distribution ignores which prefix each jump belongs to. The prior CE term can reward a generic answer shared across draws. Check the tradeoff in generated text, repetition and validation NLL.

## Reading the results

Each fresh run saves results.json, checkpoints and blocks.pt. A local .gitignore covers the tensors and optional samples.json. Use the prior rows for generation. The reported validation NLL averages probabilities across draws per offset before taking the log. The frozen judge instead scores each proposed continuation under its own preceding tokens. Both NLLs exclude +1. Jump ratios replay the prior draws for diagnostics and divide their mean jump sizes by those of the cached reference.

With `--judge`, greedy_lengths counts the consecutive greedy matches from +1 until the first mismatch for every draw. It includes the frozen first token and excludes any correction or bonus token. A mean of 1.0 usually means the learned head contributed nothing. Check the individual lengths for any +1 disagreements from numerical differences. This measures greedy agreement only. Sampling with a stochastic verifier would require a separate acceptance measurement.

The three shuffles exchange individual positions, whole latent groups, or suffixes at group boundaries that preserve every per-offset bigram multiset. Deltas are shuffled minus intact judge NLL, averaged over changed prefixes only. A positive delta can survive even when every draft loses at +2.

## CPU pilot

SmolLM2-135M, 16,384 training tokens from Alice in Wonderland and 4,096 validation tokens from Through the Looking-Glass, 512-token segments. Seed 42, 300 steps, width 64, depth 2, batch 8, four CE positions, eight validation prefixes and four draws per prefix. The original hierarchical row uses the previous run on the same cache. Greedy lengths were measured by generating the frozen model's greedy continuation until every proposal diverged. The anchored arm was also checked with the parallel verifier.

| Arm | Prior validation NLL | Top-1 | Adjacent repeats | Mean greedy length / 64 |
| --- | ---: | ---: | ---: | ---: |
| hierarchical | 6.957 | 1.64% | 81.75% | 1.1250 |
| center | 6.813 | 3.47% | 74.45% | 1.1875 |
| velocity | 6.815 | 3.42% | 77.72% | 1.1875 |
| variation | 22.393 | 0.05% | 8.67% | 1.0000 |
| both | 27.165 | 0.00% | 9.73% | 1.0000 |
| anchored | 7.121 | 1.88% | 50.30% | 1.0625 |

The reference repeated 1.61% of adjacent learned positions. The combined loss reached 1.063 times the teacher's average one-step jump size. It also gave a frozen judge NLL of 13.039 versus 2.560 for reference text. Its bigram-preserving shuffle made the score worse by 0.138 nats on average, with intact winning 7/8. This is a counterexample to treating a shuffle win as evidence of usable text. The anchored arm brought judge NLL to 4.382. Its bigram-preserving delta was +0.043 nats with 5/8 wins. No proposal matched three consecutive greedy tokens. This small single-seed run cannot establish an ordering on Qwen.
