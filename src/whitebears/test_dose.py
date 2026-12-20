import json

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from whitebears.dose import directions, groups, dot, outputs
from whitebears.test_jlens import tiny, batches
from whitebears.test_audit import Tok
from whitebears.jlens import jlens_vectors


def test_no_leakage_and_equal_sentence_weights():
    bank = [torch.randn(20, p, 32) for p in [3, 5, 7]]
    fold = torch.tensor(groups(20, 0))
    axes = F.normalize(torch.randn(20, 32), dim=-1)
    def compute():
        return directions(bank, 1, fold, axes, 123, 2)
    first = compute()
    torch.testing.assert_close(first["same"][0], bank[1][1:].mean(0))
    expected = (bank[0][1:].mean((0, 1))+bank[2][1:].mean((0, 1)))/2
    torch.testing.assert_close(first["cross"][0], expected.expand(5, 32))
    for b in bank:
        b[0] = float("nan")
    second = compute()
    for k in first:
        torch.testing.assert_close(first[k][0], second[k][0])
    bank[1].fill_(float("nan"))
    third = compute()
    for k in first:
        if k not in ("same", "pooled"):
            torch.testing.assert_close(first[k][0], third[k][0])


def test_folds_controls_and_strip():
    fold = torch.tensor(groups(20, 2))
    bank = [torch.randn(20, p, 32) for p in [4, 6]]
    axes = F.normalize(torch.randn(20, 32), dim=-1)
    vectors = directions(bank, 0, fold, axes, 31, 2)
    for k, v in vectors.items():
        if k.startswith("fold"):
            for i in (0, 1):
                block = v[fold == i]
                torch.testing.assert_close(block, block[:1].expand_as(block))
        if "_" in k:
            torch.testing.assert_close(v.norm(dim=-1), vectors[k.split("_")[0]].norm(dim=-1))
    torch.testing.assert_close(dot(vectors["stripped"], axes[:, None]), torch.zeros(20, 4, 1))
    excluded = fold == fold[0]
    bank[1][excluded] = float("nan")
    again = directions(bank, 0, fold, axes, 31, 2)
    for k in vectors:
        if k.startswith("fold"):
            torch.testing.assert_close(again[k][excluded], vectors[k][excluded])


def test_peer_margin_excludes_donors(tiny):
    h = torch.randn(2, 3, 32)
    run = dict(final=h, answer=torch.zeros(2, 3, dtype=torch.long), attention=h, next=h, later=h)
    vocab = torch.tensor([1, 3, 7, 11, 15, 20])
    fold = torch.tensor([0, 1, 0, 1, 1, 0])
    out = outputs(tiny, run, run, run, torch.randn(2, 2, 1, 32), vocab, torch.tensor([2, 3]), fold, 2)
    logits = tiny.lm_head(h).float()
    torch.testing.assert_close(out["peer_margin"][0], logits[0,:,7]-logits[0,:,[1,20]].mean(1))
    torch.testing.assert_close(out["peer_margin"][1], logits[1,:,11]-logits[1,:,[3,15]].mean(1))
    assert out["kl"].count_nonzero() == 0


def test_cli_offline(tiny, tmp_path, monkeypatch):
    import transformers
    from whitebears.dose import main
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
    main(["--cpu", "--layer", "1", "--sentences", "2", "--controls", "1",
          "--chunk", "128", "--batch", "7", "--cache", str(cache), "--out", str(tmp_path)])
    folder, = tmp_path.glob("dose_*")
    result = json.loads((folder / "dose.json").read_text())
    assert set(result["results"]) == {"dont_think", "think"}
    for condition, table in result["results"].items():
        assert table["clean"]["kl"] == 0
        assert set(table["curves"]["cross"]) == {"-1", "-0.5", "+0.5", "+1"}
        assert abs(table["contrasts"]["cross_minus_sign/+1"]["norm"]["mean"]) < 1e-6
        assert "fold_minus_random/-1" in table["contrasts"]
        with np.load(folder / "s00.npz") as z:
            assert abs(z[condition+"/stripped/+1/projection"]).max() < 1e-6
            np.testing.assert_allclose(z[condition+"/cross/+1/projection"],
                                       -z[condition+"/cross/-1/projection"], atol=1e-6)


def test_zero_control_cannot_silently_mismatch():
    from whitebears.dose import matched
    with pytest.raises(ValueError, match="Degenerate"):
        matched(torch.zeros(1, 3), torch.ones(1, 3))
