import numpy as np
import pytest

from whitebears.bears import CONCEPTS, SENTENCES
from whitebears.replication import (FACTORS, PREREG, REP_CONCEPTS, REP_SENTENCES, REP_TEMPLATES, evaluate,
                                    factor_fit, sign_test_two_sided)


def test_replication_set_is_fresh_and_well_formed():
    assert len(REP_CONCEPTS) == 20 and len(set(REP_CONCEPTS)) == 20
    assert not set(REP_CONCEPTS) & set(CONCEPTS)
    assert len(REP_SENTENCES) == 8 and not set(REP_SENTENCES) & set(SENTENCES)
    assert "{x}" not in REP_TEMPLATES["baseline"]
    for name, t in REP_TEMPLATES.items():
        assert "{s}" in t and (name == "baseline" or "{x}" in t)
    assert set(FACTORS) <= set(REP_TEMPLATES)
    # every cell of the 2x2 has at least one template
    assert {v for v in FACTORS.values()} == {(0, 0), (0, 1), (1, 0), (1, 1)}


def test_sign_test_matches_hand_values():
    assert sign_test_two_sided(17, 20) == pytest.approx(2 * 1351 / 2 ** 20)
    assert sign_test_two_sided(10, 20) == 1.0
    assert sign_test_two_sided(3, 20) == sign_test_two_sided(17, 20)


def test_factor_fit_recovers_known_effects():
    rng = np.random.default_rng(0)
    C = 20
    b_true, c_true = -0.10, -0.20
    data = {t: list(0.6 + b_true * n + c_true * i + rng.normal(0, 1e-9, C)) for t, (n, i) in FACTORS.items()}
    b, c = factor_fit(data)
    np.testing.assert_allclose(b, b_true, atol=1e-6)
    np.testing.assert_allclose(c, c_true, atol=1e-6)


def _synthetic(b, c, dont_extra=0.0, C=20, noise=0.02, seed=0):
    rng = np.random.default_rng(seed)
    w = {t: list(np.clip(0.6 + b * n + c * i + rng.normal(0, noise, C), 0, 1)) for t, (n, i) in FACTORS.items()}
    w["dont_think"] = list(np.clip(np.array(w["dont_think"]) + dont_extra, 0, 1))
    w["baseline"] = [0.5] * C
    w["mention"] = list(np.clip(0.6 + rng.normal(0, noise, C), 0, 1))
    w["notabout"] = list(np.clip(0.45 + rng.normal(0, noise, C), 0, 1))
    return w


def test_evaluate_intent_world():
    v = evaluate(_synthetic(b=0.0, c=-0.3))
    assert v["P1"]["passed"]  # 0.6 - 0.3 = 0.3 < 0.5
    assert v["P2"]["intent_account"] and not v["P2"]["negation_account"]


def test_evaluate_negation_world():
    v = evaluate(_synthetic(b=-0.3, c=0.0))
    assert v["P2"]["negation_account"] and not v["P2"]["intent_account"]


def test_evaluate_null_world_fails_p1():
    v = evaluate(_synthetic(b=0.0, c=0.0))
    assert not v["P1"]["passed"]
    assert not v["P2"]["intent_account"] and not v["P2"]["negation_account"]


def test_prereg_window_is_the_exploratory_one():
    assert PREREG["window_inclusive"] == [17, 20] and PREREG["readout"] == "j_paired"


def test_replication_pipeline_end_to_end(tiny, tmp_path):
    """audit.collect with the replication templates, then inversion + evaluate, on the tiny model."""
    from whitebears.audit import collect
    from whitebears.jlens import jlens_vectors
    from whitebears.replication import load_window
    from whitebears.test_audit import Tok
    from whitebears.test_jlens import batches

    tok, words, ids = Tok(), ["a", "b", "c", "d"], [0, 1, 2, 3]
    v, mu, _ = jlens_vectors(tiny, ids, batches(2), return_means=True)
    cache = dict(mode="paper", model="tiny", concepts=words, token_ids=ids, vectors=v, mean_residual=mu)
    folder = tmp_path / "rep"
    collect(tiny, tok, cache, ["copy this", "and this"], folder, batch=2, chunk=7, templates=REP_TEMPLATES)
    from whitebears.audit import report
    for pooling in ("max", "mean"):
        report(folder, pooling)  # must not assume a "focus" condition
    window, report = load_window(folder, dict(PREREG, window_inclusive=[1, 3]))
    assert list(window) == list(REP_TEMPLATES)
    assert all(len(v) == 4 for v in window.values())
    np.testing.assert_allclose(window["baseline"], 0.5)
    v = evaluate(window, dict(PREREG, bootstrap_resamples=200))
    assert set(v) >= {"P1", "P2", "P3"}


from whitebears.test_jlens import tiny  # noqa: E402,F401  (fixture)



def test_single_phrase_dip_is_not_two_independent_effects():
    w = {t: [0.5] * 20 for t in REP_TEMPLATES}
    w["dont_think"] = [0.3] * 20
    v = evaluate(w)
    h = v["held_out"]
    for key in ("intent", "negation"):
        assert v["P2"][key]["mean"] == pytest.approx(-0.08)
        assert v["P2"][key + "_account"]
        assert h[key]["ci"] == (0, 0)
    assert h["prediction"]["mean"] == pytest.approx(0.5)
    assert h["interaction"]["ci"] == pytest.approx((-0.2, -0.2))


def test_held_out_is_paired_and_independent_of_target():
    w = _synthetic(-0.1, -0.2, noise=0)
    for t in FACTORS:
        w[t] = np.asarray(w[t]) + np.linspace(-0.1, 0.1, 20)
    h = evaluate(w)["held_out"]
    assert h["negation"]["mean"] == pytest.approx(-0.1)
    assert h["intent"]["mean"] == pytest.approx(-0.2)
    assert h["interaction"]["ci"] == pytest.approx((0, 0))
    w["dont_think"][:] = 0.99
    assert evaluate(w)["held_out"]["prediction"] == h["prediction"]


@pytest.mark.parametrize("below,above,p,passed", [(0, 1, 1, False), (0, 0, None, False),
                                                  (13, 0, 2**-12, False), (14, 0, 2**-13, True)])
def test_ties_only_leave_the_sign_test(below, above, p, passed):
    w = _synthetic(0, 0)
    w["dont_think"] = [0.4]*below + [0.6]*above + [0.5]*(20-below-above)
    result = evaluate(w)["P1"]
    assert result["sign_test_p"] == p
    assert result["sign_test_n"] == below + above
    assert result["concepts"] == 20 and result["passed"] == passed


def test_cache_preflight_and_manifest():
    from whitebears.replication import MODEL, CORPUS, check_replication_cache, protocol_issues
    meta = dict(mode="paper", prompts=200, seq_len=128, device="cuda", dtype="torch.bfloat16",
                gpu="NVIDIA GeForce RTX 4060", corpus=CORPUS)
    cache = dict(meta, concepts=REP_CONCEPTS, model=MODEL)
    check_replication_cache(cache)
    for k, v in dict(model="other", concepts=[], prompts=199, seq_len=64, mode="logit", dtype="fp32").items():
        with pytest.raises(ValueError):
            check_replication_cache({**cache, k: v})
    m = dict(model=MODEL, concepts=REP_CONCEPTS, sentences=REP_SENTENCES, conditions=list(REP_TEMPLATES),
             templates=REP_TEMPLATES, dtype="torch.bfloat16")
    assert protocol_issues(m)
    m["provenance"] = dict(model_source=MODEL, device="cuda", gpu=meta["gpu"], calibration=meta, set="replication")
    assert not protocol_issues(m)
    for section, key in [(m, "dtype"), (m["provenance"], "model_source"), (meta, "prompts"), (meta, "gpu")]:
        old = section.pop(key)
        assert protocol_issues(m)
        section[key] = old
    with pytest.raises(ValueError):
        protocol_issues(dict(m, sentences=REP_SENTENCES[:-1]))


def test_legacy_cli_marks_exploratory_and_handles_all_ties(tmp_path, monkeypatch, capsys):
    import json
    from whitebears import replication
    m = dict(concepts=REP_CONCEPTS, sentences=REP_SENTENCES, conditions=list(REP_TEMPLATES),
             templates=REP_TEMPLATES)
    (tmp_path / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
    w = {t: [0.5] * 20 for t in REP_TEMPLATES}
    monkeypatch.setattr(replication, "load_window", lambda folder: (w, {}))
    replication.main([str(tmp_path)])
    assert "EXPLORATORY ONLY" in capsys.readouterr().out
    assert not (tmp_path / "replication_verdict.json").exists()
    v = json.loads((tmp_path / "replication_exploratory.json").read_text())["verdict"]
    assert not v["protocol"]["metadata_match"]
    assert v["P1"]["sign_test_p"] is None
    assert v["held_out"]["prediction"]["mean"] == 0.5
