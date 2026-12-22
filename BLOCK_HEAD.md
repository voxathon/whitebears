# One-pass block heads

Does communication between future positions help a frozen causal model predict the next 64 tokens in parallel? Run the experiment from the repo root.

```sh
uv run python -m whitebears.block_head --cache runs/qwen_states.pt
uv run python -m whitebears.block_head --cache runs/qwen_states.pt --arms diagonal full --seeds 43 44
uv run python -m pytest -q src/whitebears/test_block_head.py
```

The default is Qwen2.5-1.5B-Instruct on WikiText-2 train and validation. To use your own prose, pass `--text train.txt --valid heldout.txt` on the first run with a new cache name. Omitting `--valid` reserves the last tenth of the text before tokenization. An existing cache supplies the model, projection, tokens, segment length and states. Treat it as private and keep it out of Git. Delete it or use a different path to change the data or backbone. Use a bias-free linear readout with no logit postprocessing, as in Qwen2.5 and SmolLM2.

## Experiment

Each example uses only the last normalized hidden state of the prefix. A short prefix can occur near a segment boundary. No window crosses a segment and no draft gets future tokens as input. The frozen output matrix scores every arm. Offset 1 copies the original state exactly. The other 63 offsets each get a learned query, a projected prefix and a learned residual path from the prefix. The model emits all positions at once. There is no refinement loop, LoRA, joint sampler or verifier.

| Arm | Interaction between future queries |
| --- | --- |
| independent | Separate bottleneck MLP per offset, shared input and output maps. Bottleneck width roughly matches the transformer parameter count. |
| diagonal | Each query attends only to itself. Attention reduces to a value transform, so query and key parameters cannot affect attention weights. |
| causal | Each query sees itself and earlier queries. No sampled tokens are fed back. |
| full | All queries see each other. |

Compare diagonal and full first. The three transformer arms start from identical parameters for each seed, with matching prefixes and sampled loss positions. Independent uses a different parameterization. Training selects a uniform subset of offsets **after** computing the whole block, then applies full-vocabulary cross-entropy in chunks. Lower `--batch` or `--sample` to reduce training cost. To supervise every offset on each step use `--sample 63` with the default horizon.

Each run writes model checkpoints and `results.json` under a new directory in `runs/`. The arrays are ordered +1 through +64. Mean NLL (nats per token, lower is better) and top-1 accuracy exclude +1. The exact greedy prefix count includes +1 and compares against the actual text. It cannot estimate speculative acceptance. Prefix gain measures the NLL increase after rotating the validation prefix states by one example with targets fixed. A positive gain means the real context helps. Every run uses the same evaluation RNG seed 42. Evaluation windows can overlap.

Baselines repeat the original next-token distribution at every offset, or use training-token frequencies with 0.05 added to every vocabulary count. These measurements concern prediction of individual future tokens. They cannot establish coherent joint generation or decode speed.

The JSON also records the most frequent greedy token ID and its share of all predictions at offsets 2 onward. `constant_blocks` counts prefixes for which every learned offset picked the same top token. These fields help detect collapse on repetitive data.

## CPU pilot

The [recorded measurements](block_head_pilot.json) use [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) in FP32, Torch 2.16.0+cpu and Transformers 4.57.6. The training and evaluation texts are the Project Gutenberg editions of [Alice's Adventures in Wonderland](https://www.gutenberg.org/cache/epub/11/pg11.txt) and [Through the Looking-Glass](https://www.gutenberg.org/cache/epub/12/pg12.txt), respectively. This split holds out the second book from the heads. Both books could occur in backbone pretraining.

To reproduce the text preprocessing, save the linked files as 11.txt and 12.txt and run this Python snippet in their directory. It preserves the original line wrapping.

```python
from pathlib import Path
for book in (11, 12):
    raw = Path(f"{book}.txt").read_text(encoding="utf-8-sig")
    body = raw.split("\nCHAPTER I.\n")[1].split("*** END OF")[0]
    Path(f"book{book}").write_text(body, encoding="utf-8")
```

```sh
uv run python -m whitebears.block_head --device cpu --model HuggingFaceTB/SmolLM2-135M --text book11 --valid book12 --width 64 --steps 300 --batch 8 --examples 128 --seeds 42 43 --arms diagonal full causal independent
```

The pilot used 32,768 train and 8,192 validation tokens, in disjoint 512-token segments. The 128 evaluation prefixes were sampled with replacement. Each arm received only 9,600 supervised future positions per seed (300 steps × 8 examples × 4 offsets). The model and token hashes in the JSON identify the material used. The run used a local model copy, and the JSON replaces local paths with identifiers. Mode statistics were computed by replaying saved checkpoints.

| Arm | NLL seed 42 | NLL seed 43 | Top-1 | Prefix gain 2–4 | 5–16 | 17–64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| independent | 6.8004 | 6.7647 | 6.19% | 0.4220 | 0.0188 | 0.0219 |
| diagonal | 6.7946 | 6.8000 | 5.72% | 0.3676 | 0.0228 | 0.0223 |
| causal | 6.7917 | 6.8056 | 5.87% | 0.3646 | 0.0213 | 0.0222 |
| full | 6.7959 | 6.8133 | 5.74% | 0.3650 | 0.0218 | 0.0227 |

Accuracy and prefix gains are averaged over both seeds. The unigram baseline scored 6.5477 nats and 7.27% accuracy. Repeating the next-token distribution scored 12.7383 nats and 1.60% accuracy.

Full attention lost narrowly to diagonal in both runs. The clearest finding is that both learned little usable context beyond the first few positions. The full head chose newline for 92.1% of learned predictions in seed 42 and the token “ the” for 45.7% in seed 43. It picked a single repeated token across all 63 learned positions on 77 and 51 of 128 examples respectively. This is collapse of greedy predictions. The underlying distributions can still vary.

With so few training targets, a single final state and overlapping evaluation windows, these results give little evidence about a well-trained block head. The next comparison should check that a shorter horizon can beat unigram on more varied, reflowed prose before paying for a longer run. Keep the held-out split, fixed evaluation prefixes and shuffled-prefix control.
