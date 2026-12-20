import json

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from whitebears.audit import check_cache, metrics, states
from whitebears.intervene import (EDITS, fixed_rank, orthogonal, projection_delta, sentence_run,
                                   show, summarize, trace)
from whitebears.jlens import jlens_vectors
from whitebears.test_audit import Tok
from whitebears.test_jlens import tiny, batches


def test_projection():
    x, base, think, unit, noise = torch.randn(5, 4, 6, 32)
    unit = F.normalize(unit, dim=-1)
    proj = lambda a: ((a-base)*unit).sum(-1)
    for edit, expected in zip(EDITS[:3], (torch.zeros_like(proj(x)), -proj(x), proj(think))):
        d = projection_delta(x, base, think, unit, edit)
        torch.testing.assert_close(proj(x+d), expected)
        control = orthogonal(d, unit, noise)
        torch.testing.assert_close(proj(x+control), proj(x))
        torch.testing.assert_close(d.norm(dim=-1), control.norm(dim=-1))


def test_fixed_rank_excludes_self_even_when_edited():
    bank = np.array([[2., 3., 1.], [2., 5., 2.], [4., 4., 3.]])
    np.testing.assert_allclose(fixed_rank(bank.diagonal(), bank),
                               metrics(bank[None, :, None])["paired_by_concept"][0])
    np.testing.assert_allclose(fixed_rank(np.array([5., 1., 2.]), bank), [1., 0., .75])


@pytest.mark.parametrize("site", ["attention", "mlp", "residual"])
@torch.inference_mode()
def test_patch_is_local_and_hooks_are_removed(tiny, site):
    rows = [([2, 3, 5, 7, 8], [2, 3]), ([1, 3, 4, 5, 6, 9], [3, 4])]
    module = {"residual": tiny.model.layers[0], "attention": tiny.model.layers[1].self_attn,
              "mlp": tiny.model.layers[1].mlp}[site]
    clean = trace(tiny, rows, 1)
    delta = torch.randn_like(clean[site]) * .01
    before = len(module._forward_hooks)
    run = trace(tiny, rows, 1, site, delta)
    torch.testing.assert_close(run[site], clean[site]+delta)
    if site != "residual":
        torch.testing.assert_close(run["residual"], clean["residual"])
    if site == "mlp":
        torch.testing.assert_close(run["attention"], clean["attention"])
    with pytest.raises(ValueError, match="shape"):
        trace(tiny, rows, 1, site, delta[:1])
    assert len(module._forward_hooks) == before
    torch.testing.assert_close(trace(tiny, rows, 1)["final"], clean["final"])


@torch.inference_mode()
def test_trace_matches_audit_and_preserves_earlier_tokens(tiny):
    rows = [([1, 4, 7, 9, 3], [1, 2, 3])]
    clean = trace(tiny, rows, 1)
    x, answers = states(tiny, rows)
    for i, name in enumerate(("residual", "next", "later")):
        torch.testing.assert_close(clean[name], x[:, i])
    torch.testing.assert_close(clean["answer"], answers)
    delta = torch.zeros_like(clean["residual"])
    delta[:, -1] = 0.1
    edited = trace(tiny, rows, 1, "residual", delta)
    torch.testing.assert_close(edited["final"][:, :-1], clean["final"][:, :-1])
    assert not torch.allclose(edited["final"][:, -1], clean["final"][:, -1])


def test_every_arm_end_to_end(tiny):
    names, ids = ["a", "b", "c"], [0, 1, 2]
    v, mu, _ = jlens_vectors(tiny, ids, batches(2), return_means=True)
    cache = dict(concepts=names, token_ids=ids, vectors=v, mean_residual=mu, mode="paper")
    _, j, _, _ = check_cache(cache, Tok(), tiny)
    rows = [sentence_run(tiny, Tok(), cache, j, s, 1, 2, 3, 2, 1) for s in ("abcd", "abcde")]
    for r in rows:
        assert abs(r["erase__proj0"]).max() < 1e-6
        np.testing.assert_allclose(r["reflect__proj0"], -r["clean__proj0"], atol=1e-6)
        np.testing.assert_allclose(r["think_projection__proj0"], r["think__proj0"], atol=1e-6)
        np.testing.assert_allclose(r["clean__kl"], 0)
        for edit in EDITS:
            a = lambda key: r[edit+"__"+key]
            np.testing.assert_allclose(a("carry")+a("update"), a("proj1")-r["clean__proj1"], atol=1e-6)
            np.testing.assert_allclose(a("attn_change")+a("mlp_change"), a("update"), atol=1e-6)
            np.testing.assert_allclose(a("edit_norm"), r[edit+"_orth0__edit_norm"], atol=1e-6)
        for i in range(3):
            b = r[f"bank{i}"]
            np.testing.assert_allclose(r[f"clean__paired{i}"], metrics(b[None,:,None])["paired_by_concept"][0])
    summary = summarize(rows, 2, 0)
    show(summary, 1)
    json.dumps(summary, allow_nan=False)
    assert len(summary["edit_minus_orth"]["reflect"]["update"]["by_concept"]) == 3


def test_bf16_orthogonal_rounding():
    # A dense edit much smaller than the residual, with heterogeneous coordinate scales.
    g = torch.Generator().manual_seed(712)
    sample = lambda: torch.randn(128, 1536, generator=g)
    x = sample().bfloat16().float()
    axis = F.normalize(sample(), dim=-1)
    d = axis * 0.12
    signs = sample().sign()
    ctrl = orthogonal(d, axis, signs)
    actual = (x+d).bfloat16().float() - x
    sham = (x+ctrl).bfloat16().float() - x
    ratio = actual.norm(dim=-1).mean() / sham.norm(dim=-1).mean()
    assert 0.97 < ratio < 1.03
    assert (sham * axis).sum(-1).abs().mean() < 0.005


def test_bf16_real_hooks(tiny):
    from copy import deepcopy
    model = deepcopy(tiny).bfloat16()
    rows = [([1, 3, 4, 8, 9], [1, 2, 3])]
    clean = trace(model, rows, 1)
    d = torch.full_like(clean["residual"], .001)
    for site in ("residual", "attention", "mlp"):
        run = trace(model, rows, 1, site, d)
        torch.testing.assert_close(run["actual"], run[site]-clean[site])
        assert run["final"].dtype == torch.bfloat16


def test_cli_offline(tiny, tmp_path, monkeypatch):
    import transformers
    from whitebears.intervene import main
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
    main(["--cpu", "--layer", "1", "--sentences", "1", "--controls", "1",
          "--cache", str(cache), "--out", str(tmp_path)])
    folder, = tmp_path.glob("intervene_*")
    result = json.loads((folder / "intervention.json").read_text())
    assert result["metadata"]["layer"] == 1
    assert "noun_margin" in result["edit_minus_orth"]["erase"]
    with np.load(folder / "s00.npz") as arrays:
        assert arrays["bank1"].shape == (20, 20)
