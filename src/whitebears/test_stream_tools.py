import torch

from . import stream, stream_sample
from .stream_fork import experiment, fresh
from .stream_lm import StreamLM


def test_unseen_windows_and_forks():
    cfg = stream.PROFILES["smoke"][1]
    x = torch.arange(6 * 40).view(6, 40)
    data = fresh(x, cfg, 2)
    assert data.shape == (12, 8)
    assert (data % 40 >= 19).all()
    assert data.unique().numel() == data.numel()
    rows = experiment(StreamLM("learned", 16, 3), data, 5)
    assert len(rows) == 16
    assert all(r["cover_radius"] <= r["separation"] for r in rows)


def test_sample_resume(tmp_path):
    src = tmp_path / "text"
    src.write_bytes(bytes(range(256)) * 8)
    root = tmp_path / "stream"
    stream.main(
        [
            "--profile",
            "smoke",
            "--device",
            "cpu",
            "--arms",
            "shuffle",
            "--text",
            str(src),
            "--out",
            str(root),
        ]
    )
    opts = ["--run", str(root)]
    prompt = ["--prompt", "abc", "--pause", "3"]
    stream_sample.main(
        opts + prompt + ["--bytes", "20", "--raw", str(tmp_path / "whole")]
    )
    stream_sample.main(
        opts
        + prompt
        + [
            "--bytes",
            "7",
            "--raw",
            str(tmp_path / "first"),
            "--save",
            str(tmp_path / "mid.pt"),
        ]
    )
    stream_sample.main(
        opts
        + [
            "--load",
            str(tmp_path / "mid.pt"),
            "--bytes",
            "13",
            "--raw",
            str(tmp_path / "last"),
        ]
    )
    assert (tmp_path / "whole").read_bytes() == (tmp_path / "first").read_bytes() + (
        tmp_path / "last"
    ).read_bytes()
