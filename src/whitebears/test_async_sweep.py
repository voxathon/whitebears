import json

import numpy as np
import pytest
import torch

from whitebears.async_sweep import (delayed, intervention, main, refine, score, text_blocks)
from whitebears.test_jlens import tiny, batches
from whitebears.jlens import jlens_vectors
from whitebears.test_audit import Tok


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_shift(dtype):
    h = torch.arange(24).reshape(2, 4, 3).to(dtype)
    shifted = delayed(h, 1)
    assert not shifted[:, 0].count_nonzero()
    torch.testing.assert_close(shifted[:, 1:], h[:, :-1])
    assert delayed(h, 0) is h
    torch.testing.assert_close(delayed(h, .25), .75*h+.25*shifted)
    assert not delayed(h, None).count_nonzero()
    assert not delayed(h[:, :1], 1).count_nonzero()


@torch.inference_mode()
def test_actual_hook_and_causality(tiny):
    tokens = torch.tensor([[2, 3, 8, 10, 4], [2, 3, 8, 7, 9]])
    def forward():
        return tiny.model(input_ids=tokens, use_cache=False).last_hidden_state
    site = tiny.model.layers[1].self_attn
    seen = []
    def capture(_, args, out):
        seen.append((out[0] if isinstance(out, tuple) else out).clone())
    with site.register_forward_hook(capture):
        clean = forward()
    with pytest.raises(RuntimeError, match="stop"):
        with intervention(tiny, 2, 1), site.register_forward_hook(capture):
            edited = forward()
            raise RuntimeError("stop")
    torch.testing.assert_close(seen[1], delayed(seen[0], 1))
    torch.testing.assert_close(edited[0,:3], edited[1,:3])
    assert not torch.allclose(clean, edited)
    torch.testing.assert_close(forward(), clean)
    with intervention(tiny, 2, 0):
        torch.testing.assert_close(forward(), clean)
    with intervention(tiny, 2, None):
        assert not torch.allclose(forward(), edited)


def test_text_and_logit_chunking(tiny):
    blocks = text_blocks(Tok(), "abcdefghij", 9, 4)
    assert [len(x) for x in blocks] == [5, 5, 2]
    assert blocks[0][-1] == blocks[1][0]
    h, ref = torch.randn(2, 9, 32)
    ids = torch.arange(9)
    values = score(tiny, h, ids, ref, 2)
    z = tiny.lm_head(h).log_softmax(-1)
    a = tiny.lm_head(ref).log_softmax(-1)
    torch.testing.assert_close(values[:, 0], -z[ids, ids])
    torch.testing.assert_close(values[:, 1], (a.exp()*(a-z)).sum(-1))
    torch.testing.assert_close(values, score(tiny, h, ids, ref, 9))


def test_refine():
    def row(gap, nll):
        return dict(gap=gap, text=dict(nll=nll))
    r = dict(clean=row(2, 2), L21_1=row(2, 2), L4_1=row(-2, 2), L7_1=row(3, 6))
    assert refine(r, [4, 7, 21]) == [4, 7, 21]
    assert refine(r, [4]) == [4]


def test_cli_offline(tiny, tmp_path, monkeypatch):
    import transformers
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
    prose = tmp_path / "prose.txt"
    prose.write_text("abcde", encoding="utf-8")
    flags = ["--cpu", "--layers", "2", "--sentences", "1", "--chunk", "32", "--batch", "7",
             "--cache", str(cache), "--out", str(tmp_path)]
    main(flags + ["--text", str(prose)])
    folder, = tmp_path.glob("async_sweep_*")
    path = folder / "async_sweep.json"
    report = json.loads(path.read_text())
    results = report["results"]
    assert report["complete"] and report["metadata"]["text_tokens"] == 4
    assert set(results) == {"clean", "L2_off", "L2_1", "L2_0.25", "L2_0.5", "L2_0.75"}
    assert results["clean"]["text"]["kl"] == 0 < results["L2_1"]["text"]["kl"]
    with np.load(folder / "clean.npz") as a, np.load(folder / "L2_1.npz") as b:
        assert a["think_0_lens"].shape == (20, 3, 20)
        np.testing.assert_allclose(a["think_0_lens"][:, 0], b["think_0_lens"][:, 0])
        assert not np.allclose(a["think_0_lens"][:, 1], b["think_0_lens"][:, 1])
    old = results.pop("L2_1")
    path.write_text(json.dumps(report))
    main(flags + ["--resume", str(folder)])
    assert json.loads(path.read_text())["results"]["L2_1"] == old
    with pytest.raises(SystemExit):
        main(flags + ["--resume", str(folder), "--no-refine"])
