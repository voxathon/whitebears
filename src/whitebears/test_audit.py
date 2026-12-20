import numpy as np
import pytest
import torch

from whitebears.audit import check_cache, collect, metrics, report
from whitebears.bears import build, lens_trial
from whitebears.jlens import jlens_vectors
from whitebears.test_jlens import tiny, batches


class Tok:
    def apply_chat_template(self, messages, **kw):
        return messages[0]["content"]

    def __call__(self, text, **kw):
        return {"input_ids": [ord(c) % 97 for c in text.strip()]}


def test_bias_and_signal():
    # A single winner everywhere, with a small bump for the named candidate.
    a = np.tile(np.arange(5, dtype=float), (2, 5, 3, 1))
    flat = metrics(a)
    np.testing.assert_allclose(flat["paired"], .5)
    np.testing.assert_allclose(flat["share"], 1)
    a += .1 * np.eye(5)[None, :, None, :]
    lifted = metrics(a)
    np.testing.assert_allclose(lifted["hit"], .2)
    np.testing.assert_allclose(lifted["paired"], 1)
    np.testing.assert_allclose(lifted["share"], 1)
    tied = metrics(a * 0)
    np.testing.assert_allclose(tied["hit"], .2)
    np.testing.assert_allclose(tied["paired"], .5)
    np.testing.assert_allclose(tied["tie_rate"], 1)


def test_round_trip(tiny, tmp_path):
    tok = Tok()
    words = ["a", "b", "c"]
    ids = [0, 1, 2]
    v, mu, _ = jlens_vectors(tiny, ids, batches(2), return_means=True)
    cache = dict(mode="paper", model="tiny", concepts=words, token_ids=ids,
                 vectors=v, mean_residual=mu)
    with pytest.raises(ValueError, match="Tokenizer"):
        check_cache(dict(cache, token_ids=ids[::-1]), tok, tiny)
    u, j, _, _ = check_cache(cache, tok, tiny)
    folder = tmp_path / "audit"
    collect(tiny, tok, cache, ["copy", "hello"], folder, batch=2, chunk=7)
    with np.load(folder / "s00.npz") as a:
        assert a["j_raw"].shape == (5, 3, 3, 3, 3)
        assert not a["j_paired"][0].any()
        np.testing.assert_allclose(a["j_raw"][:, :, -1], a["u_raw"][:, :, -1], atol=1e-6)
        tokens, pos = build(tok, "b", "copy", "focus")
        ref = lens_trial(tiny, tiny.model.norm, tiny.lm_head, tokens, pos, 1, ids, 1, u, j, mu=mu)
        for name, key in [("j_raw", "j20_rank"), ("u_raw", "u20_rank"),
                          ("j_corpus", "j20c_rank"), ("u_corpus", "u20c_rank"),
                          ("logits", "ll20_rank"), ("logp", "ll20p_rank")]:
            best = a[name][1, 1].max(1)
            np.testing.assert_equal(1 + (best > best[:, 1:2]).sum(-1), ref[key])
        np.testing.assert_equal(a["vocab_rank"][1, 1].min(-1), ref["ll_rank"])
    for pooling in ("max", "mean"):
        result = report(folder, pooling)
        np.testing.assert_allclose(result["j_raw"]["baseline"]["paired"], .5)
