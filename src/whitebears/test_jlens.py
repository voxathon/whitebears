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
