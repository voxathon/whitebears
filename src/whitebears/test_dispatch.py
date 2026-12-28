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
