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
