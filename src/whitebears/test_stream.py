import csv
from zipfile import ZipFile

import pytest
import torch

from . import overnight as io
from . import stream as s


def options(tmp_path):
    text = tmp_path / "local.txt"
    text.write_bytes(bytes(range(256)) * 8)
    return [
        "--device",
        "cpu",
        "--profile",
        "smoke",
        "--out",
        str(tmp_path / "run"),
        "--text",
        str(text),
    ]


def test_one_command(tmp_path):
    args = options(tmp_path)
    root = tmp_path / "run"
    s.main(args)
    with ZipFile(root / "stream.zip") as z:
        assert z.testzip() is None
        report = z.read("report.md").decode()
        assert "Shuffle BPB minus learned BPB" in report
        assert "Cost of swapping histories" in report
        assert "Resume BPB after reading" in report
        assert set(z.namelist()) == {
            "manifest.json",
            "report.md",
            "scores.csv",
            "generation.csv",
            "forks.csv",
            "dynamics.csv",
            "ages.csv",
            "training.csv",
            "paired.csv",
        }
    assert len(list(root.glob("*/state.pt"))) == 5
    scores = (root / "scores.csv").read_bytes()
    assert len(list(csv.DictReader(scores.decode().splitlines()))) == 6
    s.main(args)
    assert scores == (root / "scores.csv").read_bytes()
    with pytest.raises(ValueError, match="Changed run"):
        s.main([*args, "--ticks", "3"])


def test_resume_failure_isolation(tmp_path, monkeypatch):
    args = [*options(tmp_path), "--arms", "sync", "fixed"]
    root = tmp_path / "run"
    a = s.arguments(args)
    root.mkdir()
    data, valid = s.setup(a, s.corpus(a.text))
    jobs = s.jobs(a)
    key = "0-sync"
    assert not s.run(a, key, jobs[key], data, valid, 0)
    path = root / key / "state.pt"
    before = path.read_bytes()
    original = s.Trainer.update

    def fail(self):
        stats = original(self)
        if "sync" in self.models and self.step == 2:
            stats[0, 1] = torch.inf
        return stats

    monkeypatch.setattr(s.Trainer, "update", fail)
    s.main(args)
    assert path.read_bytes() == before
    assert "step 2" in io.read(root / key / "failed.json")["reason"]
    assert (root / "0-fixed" / "done.json").exists()
    assert "sync" not in (root / "scores.csv").read_text()
    with ZipFile(root / "stream.zip") as z:
        assert "failures.csv" in z.namelist()
