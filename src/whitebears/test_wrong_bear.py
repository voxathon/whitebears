import json

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from whitebears.wrong_bear import (axis_pairs, donors, dot, fit, outcomes, patches,
                                    summarize_donors, CONTRASTS)
from whitebears.test_jlens import tiny, batches
from whitebears.jlens import jlens_vectors
from whitebears.test_audit import Tok


def test_balanced():
    perm = np.stack(donors(20, 8, 123))
    assert (perm != np.arange(20)).all()
    assert (np.sort(perm) == np.arange(20)).all()
    assert all(len(set(col)) == 8 for col in perm.T)
    np.testing.assert_array_equal(perm, donors(20, 8, 123))
    with pytest.raises(ValueError):
        donors(3, 3, 0)


def test_patches():
    x, pos, y, neg, neutral = torch.randn(5, 4, 8, 32)
    axis = F.normalize(torch.randn(4, 1, 32), dim=-1)
    out = patches(x, pos, y, neg, neutral, axis)
    torch.testing.assert_close(x+out["same_think"], pos)
    torch.testing.assert_close(x+out["wrong_think"], y)
    torch.testing.assert_close(x+out["wrong_dont"], neg)
    torch.testing.assert_close(x+out["neutral"], neutral)
    torch.testing.assert_close(out["add_wrong_difference"], y-neg)
    torch.testing.assert_close(dot(out["stripped_think"], axis), torch.zeros(4, 8, 1), atol=1e-6, rtol=0)


def test_angle_and_slope():
    j = F.normalize(torch.randn(3, 20, 128), dim=-1)
    pairs = list(axis_pairs(j, 2, 3, 517))
    assert len(pairs) == 5
    for label, u, v in pairs[2:]:
        torch.testing.assert_close(dot(u, v), dot(j[1], j[2]))
        torch.testing.assert_close(u.norm(dim=-1), torch.ones(20))
        torch.testing.assert_close(v.norm(dim=-1), torch.ones(20))
    x = np.arange(-5, 6, dtype=float)
    assert fit(x, -.29*x+1)["slope"] == pytest.approx(-.29)
    assert fit(x*0, x)["slope"] is None


def test_outcomes_use_common_reference(tiny):
    h = torch.randn(2, 3, 32)
    data = dict(final=h, answer=torch.zeros(2, 3, dtype=torch.long))
    idx = torch.tensor([0, 1])
    vocab = torch.tensor([5, 9, 13, 14])
    out = outcomes(tiny, data, data, vocab, idx, 1-idx, 2)
    logits = tiny.lm_head(h).float()
    torch.testing.assert_close(out["x_margin"][0], logits[0,:,5]-logits[0,:,13:15].mean(-1))
    torch.testing.assert_close(out["y_margin"][1], logits[1,:,5]-logits[1,:,13:15].mean(-1))
    torch.testing.assert_close(out["kl"], torch.zeros(2, 3))


def test_paired_difference():
    data = {arm+"__x_logp": np.zeros((8, 20)) for pair in CONTRASTS.values() for arm in pair}
    data["wrong_think__x_logp"][:] = 0.4
    data["wrong_dont__x_logp"][:] = 0.1
    result = summarize_donors(data, 0)
    assert result["contrasts"]["wrong_instruction"]["x_logp"]["ci"] == pytest.approx([0.3, 0.3])


def test_cli_offline(tiny, tmp_path, monkeypatch):
    import transformers
    from whitebears.wrong_bear import main
    from whitebears.replication import MODEL, REP_CONCEPTS

    class TinyTokenizer(Tok):
        def __call__(self, text, **kwargs):
            if text.strip() in REP_CONCEPTS:
                return {"input_ids": [REP_CONCEPTS.index(text.strip())]}
            return super().__call__(text, **kwargs)

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **kw: TinyTokenizer())
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", lambda *a, **kw: tiny)
    ids = list(range(len(REP_CONCEPTS)))
    v, mu, _ = jlens_vectors(tiny, ids, batches(2), return_means=True)
    cache = tmp_path / "cache.pt"
    torch.save(dict(vectors=v, mean_residual=mu, mode="paper", model=MODEL, prompts=200,
                    seq_len=128, concepts=REP_CONCEPTS, token_ids=ids), cache)
    main(["--cpu", "--layer", "1", "--layers", "1", "--sentences", "1", "--random-axes", "1",
          "--batch", "7", "--cache", str(cache), "--out", str(tmp_path)])
    folder, = tmp_path.glob("wrong_bear_*")
    result = json.loads((folder / "wrong_bear.json").read_text())
    assert set(result["donors"]["contrasts"]) == set(CONTRASTS)
    assert result["donors"]["means"]["clean__kl"] == 0
    assert set(result["slopes"]) == {"L1__dont_think", "L1__think", "L1__avoid"}
    for table in result["slopes"].values():
        assert set(table) == {"named", "other", "random0"}
        for metrics in table.values():
            assert metrics["edit_norm"] == pytest.approx(metrics["sham_norm"], abs=1e-6)
            np.testing.assert_allclose(metrics["by_concept"]["modules"],
                                       metrics["by_concept"]["update"], atol=1e-6)
    with np.load(folder / "donors_00.npz") as data:
        assert data["same_think__x_logp"].shape[0] == 20
