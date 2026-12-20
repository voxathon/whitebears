import json
import numpy as np
import pytest

from whitebears.inversion import analyze, scores


def test_axes_and_ties():
    # First candidate wins the minimum every time. Each candidate's own
    # prompt nevertheless gives it its lowest score across prompts.
    a = np.tile([0., 2., 4.], (3, 1)) - np.eye(3)
    paired, bottom, top = scores(a).T
    np.testing.assert_equal(paired, [0, 0, 0])
    np.testing.assert_equal(bottom, [1, 0, 0])
    np.testing.assert_equal(top, [0, 0, 1])
    np.testing.assert_allclose(scores(np.zeros((3, 3))).mean(0), [.5, 1/3, 1/3])
    np.testing.assert_equal(scores(-np.eye(3))[:, 1], [1, 1, 1])
    with pytest.raises(ValueError):
        scores(a * np.nan)


def test_variable_lengths_and_omissions(tmp_path):
    manifest = dict(model="test", layers=2, concepts=list("abc"), sentences=["short", "long"],
                    conditions=["baseline", "dont"], prompts=[])
    for i, length in enumerate((2, 4)):
        row = [list(range(length + 1)), list(range(length))]
        manifest["prompts"].append({c: [row] * 3 for c in manifest["conditions"]})
        a = np.zeros((2, 3, 2, length, 3))
        a[1, :, 0] = (2*i - 1) * np.eye(3)[:, None, :]
        a[1, :, 1] = np.eye(3)[:, None, :]
        np.savez(tmp_path / f"s{i:02}.npz", j_paired=a)
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    result, path = analyze(tmp_path, 1, 1)
    assert json.loads(path.read_text()) == result
    d = result["results"]["mean"]["j_paired"]["dont"]
    assert d["window"] == [.5, .5, .5]
    assert d["omit_sentence"] == [[1, 0, 1], [0, 1, 0]]
    assert d["omit_concept"] == [[.5, .5, .5]] * 3
    assert d["layers"][1] == [1, 0, 1]
    for side in ("start", "end"):
        pos = result["positions"][side]
        assert [p["n"] for p in pos] == [2, 2, 1, 1]
        assert pos[-1]["window"][1] == [1, 0, 1]
    with pytest.raises(ValueError):
        analyze(tmp_path, 0, 2)
    bad = dict(manifest, results={"j_paired": {"baseline": {"paired": [0, 0]}}})
    (tmp_path / "summary_max.json").write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="disagrees"):
        analyze(tmp_path, 1, 1)
