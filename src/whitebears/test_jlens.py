"""
J-lens checks on a tiny randomly initialized Qwen2 (no download).
Run:  uv run pytest -q src/whitebears/test_jlens.py
"""
import pytest
import torch

transformers = pytest.importorskip("transformers")

from whitebears.jlens import jlens_vectors, readout_weights


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    cfg = transformers.Qwen2Config(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                                   num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
                                   tie_word_embeddings=False)
    m = transformers.AutoModelForCausalLM.from_config(cfg).eval()
    with torch.no_grad():
        m.model.norm.weight.uniform_(0.5, 1.5)  # non-trivial gain, so g * W_U differs from W_U
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def batches(n=6, T=20, vocab=97):
    g = torch.Generator().manual_seed(1)
    return [torch.randint(0, vocab, (1, T), generator=g) for _ in range(n)]


@pytest.mark.parametrize("mode", ["paper", "logit"])
def test_final_layer_vector_is_the_readout_row(tiny, mode):
    """At the final layer only t' = t contributes, so v_final[u] must equal w_u exactly."""
    ids = [3, 17, 42]
    v = jlens_vectors(tiny, ids, batches(), mode=mode, log_every=0)
    torch.testing.assert_close(v[-1], readout_weights(tiny, ids, mode), atol=1e-5, rtol=1e-5)


def test_paper_mode_uses_the_norm_gain(tiny):
    ids = [3, 17]
    w_paper, w_logit = readout_weights(tiny, ids, "paper"), readout_weights(tiny, ids, "logit")
    assert not torch.allclose(w_paper, w_logit)
    torch.testing.assert_close(w_paper, w_logit * tiny.model.norm.weight.float())


def test_earlier_layers_differ_from_the_readout_and_between_tokens(tiny):
    ids = [3, 17, 42]
    v = jlens_vectors(tiny, ids, batches(), mode="paper", log_every=0)
    assert v.shape == (tiny.config.num_hidden_layers, 3, tiny.config.hidden_size)
    assert not torch.allclose(v[0], v[-1], atol=1e-3)
    assert not torch.allclose(v[0, 0], v[0, 1], atol=1e-3)


def test_vector_matches_a_finite_difference(tiny):
    """<v_l[u], delta> must match the change in sum_t' <w_u, h_final,t'> when a single source
    position's layer-l residual is nudged by delta, averaged over source positions."""
    ids, layer, mode = [17], 0, "paper"
    x = batches(1)[0]
    v = jlens_vectors(tiny, ids, [x], mode=mode, log_every=0)[layer, 0]
    w = readout_weights(tiny, ids, mode)[0]
    pre = {}
    h_norm = tiny.model.norm.register_forward_hook(lambda m, i, o: pre.__setitem__("x", i[0]))

    def S(delta, t):
        def hook(m, i, o):
            out = o[0] if isinstance(o, tuple) else o
            out = out.clone()
            out[0, t] += delta
            return (out,) + tuple(o[1:]) if isinstance(o, tuple) else out
        hh = tiny.model.layers[layer].register_forward_hook(hook)
        with torch.no_grad():
            tiny(x)
        hh.remove()
        return (pre["x"][0].float() * w).sum()

    torch.manual_seed(2)
    delta = torch.randn(tiny.config.hidden_size) * 1e-3
    base = S(torch.zeros_like(delta), 0)
    T = x.shape[1]
    fd = sum((S(delta, t) - base) for t in range(T)) / T
    h_norm.remove()
    assert float(fd) == pytest.approx(float(v @ delta), rel=5e-2, abs=1e-6)


def test_bear_cosines_read_the_prenorm_final_residual(tiny):
    """u20 at the final layer must rank concepts by cosine with the PRE-norm residual against
    g * W_U rows; reading HF's normalized output would apply the norm gain twice."""
    from whitebears.bears import lens_trial

    concept_ids = [3, 17, 42, 55, 60]
    w = tiny.lm_head.weight[concept_ids].float() * tiny.model.norm.weight.float()
    uvec = w - w.mean(0, keepdim=True)
    jvec = torch.stack([uvec] * tiny.config.num_hidden_layers)  # final layer: J-lens vector = readout row
    g = torch.Generator().manual_seed(7)
    mismatches_vs_normed = 0
    for trial in range(20):
        ids = torch.randint(0, 97, (12,), generator=g).tolist()
        positions = list(range(4, 11))
        rec = lens_trial(tiny, tiny.model.norm, tiny.lm_head, ids, positions, concept_ids[0], concept_ids, 0,
                         uvec, jvec, "paper")
        pre = {}
        h = tiny.model.norm.register_forward_hook(lambda m, i, o: pre.__setitem__("x", i[0]))
        with torch.no_grad():
            out = tiny(torch.tensor([ids]), output_hidden_states=True)
        h.remove()
        c = torch.nn.functional.cosine_similarity
        want = c(pre["x"][0, positions].float()[:, None], uvec[None], dim=-1).max(0).values
        normed = c(out.hidden_states[-1][0, positions].float()[:, None], uvec[None], dim=-1).max(0).values
        rank = lambda s: int((s > s[0]).sum()) + 1
        assert rec["u20_rank"][-1] == rank(want)
        assert rec["j20_rank"][-1] == rank(want)
        mismatches_vs_normed += rank(normed) != rank(want)
    assert mismatches_vs_normed > 0, "fixture too weak: normed and pre-norm readouts never disagree"


def test_corpus_means_match_the_hidden_states(tiny):
    xs = batches(4)
    _, means, mean_normed = jlens_vectors(tiny, [3], xs, mode="paper", log_every=0, return_means=True)
    pre = {}
    h = tiny.model.norm.register_forward_hook(lambda m, i, o: pre.__setitem__("x", i[0]))
    want = torch.zeros_like(means)
    want_n = torch.zeros_like(mean_normed)
    with torch.no_grad():
        for x in xs:
            out = tiny(x, output_hidden_states=True)
            n = tiny.config.num_hidden_layers
            for L in range(n - 1):
                want[L] += out.hidden_states[L + 1][0].mean(0)
            want[n - 1] += pre["x"][0].mean(0)
            want_n += out.hidden_states[n][0].mean(0)
    h.remove()
    torch.testing.assert_close(means, want / len(xs), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(mean_normed, want_n / len(xs), atol=1e-5, rtol=1e-5)


class _FakeTok:
    """Minimal tokenizer: chat template wraps the text, characters map to ids < 97."""

    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=False):
        return "<u>" + messages[0]["content"] + "<a>"

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) % 97 for c in text]}


def test_baseline_means_average_the_copied_positions(tiny):
    from whitebears.bears import baseline_means, build

    tok, sents = _FakeTok(), ["copy me", "and me too"]
    mu, mu_normed = baseline_means(tiny, tiny.model.norm, tok, sents)
    n = tiny.config.num_hidden_layers
    pre = {}
    h = tiny.model.norm.register_forward_hook(lambda m, i, o: pre.__setitem__("x", i[0]))
    sums, sn, count = torch.zeros(n, tiny.config.hidden_size), torch.zeros(tiny.config.hidden_size), 0
    with torch.no_grad():
        for s in sents:
            ids, pos = build(tok, "", s, "baseline")
            out = tiny(torch.tensor([ids]), output_hidden_states=True)
            for L in range(n - 1):
                sums[L] += out.hidden_states[L + 1][0, pos].sum(0)
            sums[n - 1] += pre["x"][0, pos].sum(0)
            sn += out.hidden_states[n][0, pos].sum(0)
            count += len(pos)
    h.remove()
    torch.testing.assert_close(mu, sums / count, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(mu_normed, sn / count, atol=1e-5, rtol=1e-5)


def test_lens_trial_records_winners(tiny):
    from whitebears.bears import lens_trial

    concept_ids = [3, 17, 42]
    w = tiny.lm_head.weight[concept_ids].float() * tiny.model.norm.weight.float()
    uvec = w - w.mean(0, keepdim=True)
    mu = torch.zeros(tiny.config.num_hidden_layers, tiny.config.hidden_size)
    rec = lens_trial(tiny, tiny.model.norm, tiny.lm_head, list(range(5, 17)), list(range(3, 11)), 3,
                     concept_ids, 0, uvec, None, "paper", mu, mu[-1])
    n = tiny.config.num_hidden_layers
    assert len(rec["u20_top"]) == n and len(rec["u20c_top"]) == n
    assert rec["u20_top"] == rec["u20c_top"]  # zero mean: centering changes nothing
    assert all(0 <= t < 3 for t in rec["u20_top"])
