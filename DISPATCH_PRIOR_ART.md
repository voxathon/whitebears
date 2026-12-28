# Dispatch prior art and a test without weight sharing

## Which tensor moves?

Let A be the raw causal attention result and S the zero-padded one-token right shift. In the [Dispatch core](src/whitebears/dispatch_core.py), direct computes the attention residual at position t as

    h[t] + W_out(A[t-1])

The first position gets a zero update from attention. The output projection is shared across positions and has no bias, so S commutes with it, including at the left boundary. The residual itself remains at t. An unshifted prelude and coda surround four applications of this update and a positionwise feedforward network.

**The operator is already in [Knupp et al., Async Attention, §3.2, Eq. 4](https://arxiv.org/html/2612.13771v1#S3.SS2).** Section 3.1 explicitly allows static or dynamic displacements across token and layer indices. The main experiment shifts layers 10, 20, 30 and 40 in a 50-layer MoE during continued training. The authors study inference overlap and the accuracy cost of conversion. Our tiny models learn from scratch on bytes. The pilot tests early learning, with no parallel decoding implementation. The paper's proposed shift space alone does not establish that a learned timing policy is useful.

| Related work | Overlap and distinction |
|---|---|
| [Parallel Loop Transformer](https://arxiv.org/abs/2510.24824) and [LoopCoder-v2](https://arxiv.org/html/2606.18023v1) | Pass a previous token's loop state into another loop. Direct shifts one sublayer's contribution while the same-token residual connects successive loops. Parallel loop execution does not follow from this change. |
| [Ekbote et al., How to Loop Your Transformer, Appendix G](https://arxiv.org/html/2610.40325v1#A7) | Under their shifted loop interface, mixing a shifted state and the current embedding without controlling their scales can degrade quality. Separate normalization and controlled mixing recover much of the gap. This is a useful warning about changing which path carries the current token. |
| [BlinkDL, minGPT-tuned](https://github.com/BlinkDL/minGPT-tuned) and [RWKV token shift](https://github.com/BlinkDL/RWKV-LM#token-shift-time-shift-mixing) | Shift a subset of channels before forming projections. The author reports particular benefit for character models. This supplies a local mixing control, with a different operation from shifting the entire attention result. |
| [Byte Latent Transformer, §3.2.1](https://arxiv.org/html/2412.09871v1) | Incorporates preceding bytes using hashed byte n-grams of lengths 3–8. A short-range advantage in byte modeling could explain the pilot without any need for dynamic scheduling. |
| [Attention Residuals](https://arxiv.org/abs/2603.15031) and [ARLoop](https://arxiv.org/abs/2611.05234) | Attention over earlier layer outputs, including a finite history in a looped model, precedes Dispatch. Hybrid adds a per-head sender decision about when a result first becomes readable. |
| [Runtime Task Scheduling using Imitation Learning](https://arxiv.org/abs/2007.09361) | Learning to schedule from an oracle predates the VM. Our VM deliberately separates an online teacher with hidden future branches from a clairvoyant upper bound. |

## Does weight sharing explain the pilot?

This is a post hoc control prompted by the literature comparison. The original untied baseline lacked its own shifted counterpart. The [supplement](src/whitebears/dispatch_untied.py) applies the same operation to four independent layers. A [test](src/whitebears/test_dispatch_untied.py) copies identical weights into all four layers and checks exact agreement with direct and invariance to future input changes.

The two columns within each row use the same initialization, steps, batches, parameter count and data. The rows have different parameter counts. All runs use four middle blocks, width 64, four heads, context 64, 300 AdamW steps, 153,600 training targets and 8,192 validation targets. The original CPU pilot used Python standard-library docstrings partitioned by source file. The supplement checks the two original corpus hashes. Five training seeds share one validation sample.

| Middle layers | Parameters | Synchronous BPB | Shifted BPB | Mean reduction | Shift wins |
|---|---:|---:|---:|---:|---:|
| [Tied](runs/dispatch_cpu/direct.csv) | 186,752 | 3.7495 | 3.2876 | 0.4619 | 5/5 |
| [Untied](runs/dispatch_cpu/untied.csv) | 336,512 | 3.7277 | 3.1541 | 0.5736 | 5/5 |

The gain survives removing weight sharing. It is numerically larger without tying on every matched seed. Parameter counts differ across rows, so the 0.1117 BPB difference in improvements cannot be attributed solely to tying. This pilot does not measure collapse, long-loop behavior or the value of dynamic delivery.

To reproduce the extra rows from the repository root on the [same corpus](runs/dispatch_cpu/direct_manifest.json), run the following command.

    uv run --no-sync python -m whitebears.dispatch_untied

## Next discriminating test

A shifted attention head can read its own position and deliver a contextual representation to the next position. This creates an easy route to the preceding byte even if the model struggles to learn relative offsets from its learned absolute position embeddings. That explanation predicts a gain for simpler previous-byte access too.

On independent text compare sync and direct with and without an explicit previous-byte input, for example the same parameter-free half-channel shift before the prelude in both arms. Match initial weights, training examples and evaluation targets. Track the shift benefit across training. A disappearing advantage with this extra local input favors the local-access explanation. A durable advantage warrants varying positional encoding, measuring gains on subword tokens and testing longer-range retrieval separately. Keep the dynamic hybrid versus shuffle and receiver comparison separate.
