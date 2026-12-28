import csv
import math
from zipfile import ZipFile

import pytest
import torch

from . import dispatch as d
from . import dispatch_lm as lm
from . import overnight as io
from .dispatch_core import ARMS


def test_screen_and_pair_order():
    args = d.arguments(["--device", "cpu"])
    jobs = d.plan(args)
    assert len(jobs) == 120 and set(d.ORDER) == set(ARMS)
    assert all(arm in ("shuffle", "receiver") for _, _, arm in list(jobs.values())[:20])
    assert len(d.plan(d.arguments(["--profile", "smoke", "--arms", "hybrid"]))) == 2
    with pytest.raises(SystemExit):
        d.arguments(["--seeds", "1", "1"])


@pytest.mark.parametrize("arm", ["shuffle", "random"])
def test_interrupt_resume(tmp_path, arm):
    a = d.arguments(
        [
            "--profile",
            "smoke",
            "--device",
            "cpu",
            "--tasks",
            "lm",
            "--arms",
            arm,
            "--keep",
            "--every",
            "1",
            "--out",
            str(tmp_path),
        ]
    )
    key, spec = next(iter(d.plan(a).items()))
    data = lm.Bytes((bytes(range(256)), bytes(range(128))), "cpu", 16, 4)

    def run(folder, deadline):
        return d.run(a, folder, spec, data, {}, deadline)

    def load(folder):
        return torch.load(tmp_path / folder / "state.pt", weights_only=True)

    assert not run(key, 0)
    assert load(key)["step"] == 1 and not (tmp_path / key / "done.json").exists()
    assert run(key, math.inf)
    assert run("reference", math.inf)
    ref, test = load("reference"), load(key)
    assert test["step"] == ref["step"] == 2
    assert test["curve"] == ref["curve"]
    for field in ("models", "opts"):
        torch.testing.assert_close(test[field], ref[field], rtol=0, atol=0)


def test_end_to_end(tmp_path):
    path = tmp_path / "corpus"
    path.write_bytes(bytes(range(256)) * 8)
    root = tmp_path / "out"
    args = [
        "--profile",
        "smoke",
        "--device",
        "cpu",
        "--arms",
        "shuffle",
        "receiver",
        "--text",
        str(path),
        "--out",
        str(root),
    ]
    d.main(args)
    with ZipFile(root / "dispatch.zip") as z:
        assert z.testzip() is None
        assert set(z.namelist()) == {
            "report.md",
            "manifest.json",
            "scores.csv",
            "controls.csv",
            "paired.csv",
            "training.csv",
        }
    rows = list(csv.DictReader((root / "scores.csv").read_text().splitlines()))
    assert len(rows) == 18
    assert not list(root.glob("*/state.pt"))
    assert len(io.read(root / "controls.json")) == 5
    saved = (root / "scores.csv").read_bytes()
    (root / "scores.csv").unlink()
    d.main(args)
    assert (root / "scores.csv").read_bytes() == saved
    path.write_bytes(bytes(range(255)) * 8)
    with pytest.raises(ValueError, match="changed"):
        d.main(args)


@pytest.mark.parametrize("old", sorted(d.LEGACY_RUNNERS))
def test_recover_old_run(tmp_path, monkeypatch, old):
    path = tmp_path / "text"
    path.write_bytes(bytes(range(256)) * 8)
    root = tmp_path / "out"
    root.mkdir()
    args = [
        "--profile",
        "smoke",
        "--device",
        "cpu",
        "--tasks",
        "lm",
        "--arms",
        "direct",
        "dispatch",
        "sync",
        "--text",
        str(path),
        "--out",
        str(root),
        "--every",
        "1",
    ]
    a = d.arguments(args)
    config, data, banks = d.prepare(a)
    config["code"]["dispatch"] = old
    io.save_json(root / "manifest.json", config)
    # A scored predecessor and an interrupted job which will fail on resume.
    jobs = d.plan(a)
    key = "lm-0-dispatch"
    first = "lm-0-direct"
    assert d.run(a, first, jobs[first], data, banks, math.inf)
    assert not d.run(a, key, jobs[key], data, banks, 0)
    checkpoint = root / key / "state.pt"
    saved = checkpoint.read_bytes()
    calls = []
    step = d.train.step

    def inject(models, *args):
        calls.extend(models)
        stats = step(models, *args)
        if "dispatch" in models:
            stats[0, 1] = math.inf
        return stats

    monkeypatch.setattr(d.train, "step", inject)
    d.main(args)
    assert calls == ["dispatch", "sync", "sync"]
    assert io.read(root / "manifest.json") == config
    assert checkpoint.read_bytes() == saved
    assert not (root / key / "done.json").exists()
    assert (root / "lm-0-sync" / "done.json").exists()
    with ZipFile(root / "dispatch.zip") as z:
        assert b"gradient norm at step 2" in z.read("failures.csv")
        assert b"lm-0-dispatch" in z.read("report.md")
        assert b"lm-0-dispatch" not in z.read("scores.csv")
        assert "resume.json" in z.namelist()
    d.main(args)
    assert len(calls) == 3
    config["code"]["dispatch_core"] = "changed"
    io.save_json(root / "manifest.json", config)
    with pytest.raises(ValueError, match="changed"):
        d.main(args)


def test_between_checkpoints_and_evaluation(tmp_path, monkeypatch):
    path = tmp_path / "text"
    path.write_bytes(bytes(range(256)) * 8)
    root = tmp_path / "out"
    args = [
        "--profile",
        "smoke",
        "--device",
        "cpu",
        "--tasks",
        "lm",
        "--arms",
        "shuffle",
        "sync",
        "--text",
        str(path),
        "--out",
        str(root),
    ]
    step = d.train.step

    def inject(models, *args):
        stats = step(models, *args)
        if "shuffle" in models and args[3] == 8000001:
            stats[1, 0] = math.nan
        return stats

    monkeypatch.setattr(d.train, "step", inject)
    monkeypatch.setattr(lm, "evaluate", lambda *args: {"bpb": math.nan})
    d.main(args)
    failures = (root / "failures.csv").read_text()
    assert "shuffle had non-finite loss at step 1" in failures
    assert "sync had non-finite bpb" in failures
    assert not list(root.glob("*/done.json"))
    assert not (root / "lm-0-shuffle" / "state.pt").exists()
