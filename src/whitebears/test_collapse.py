import csv
import io
import zipfile
from dataclasses import asdict, replace

import pytest
import torch

from . import collapse as c
from . import loop_shift as ls
from . import overnight as n
from . import switchboard as sw


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    prior = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(prior)


def job(name):
    return n.Job(
        "late",
        1,
        name,
        "cpu",
        task="late",
        loss="final",
        loops=6,
        width=16,
        symbols=4,
        heads=4,
        depth=13,
    )


@pytest.mark.parametrize(
    "name",
    sorted(
        {j.policy for j in n.design(1, "cpu") if j.task == "late"} | {"clock", "inject"}
    ),
)
@torch.inference_mode()
def test_replay(name):
    cfg = job(name)
    if name in ("clock", "inject"):
        models = {name: ls.Looped(cfg, "late", name).eval()}
    else:
        models = {k: m.eval() for k, m in sw.build(cfg, name).items()}
    model = models[name]
    batch = ls.sample("late", 16, 4, 1, sw.gen(512, "cpu"), "cpu")
    forced = c.schedule(cfg, models, batch, cfg.depth, 77)
    ref = model(batch, cfg.depth, forced=forced, observe=True)
    drain = ref.routes.clone()
    drain[cfg.loops :] = 0
    for op in ("drain", "clear"):
        run = model(
            batch,
            cfg.depth,
            forced=drain,
            cut=cfg.loops,
            intervention="erase" if op == "clear" else "capture",
            observe=True,
        )
        for t, h, queue, idx in c.rollout(model, batch, cfg.depth, forced, fork=True):
            if idx is None or h is None:
                continue
            torch.testing.assert_close(h[:16], ref.trace["states"][t][:, -1])
            assert torch.equal(idx[:16], ref.routes[t - 1, :, -1:])
            if t > cfg.loops:
                torch.testing.assert_close(
                    h.chunk(len(c.EDITS))[c.EDITS.index(op)],
                    run.trace["states"][t][:, -1],
                )
            if t == cfg.loops:
                capture = model(
                    batch, cfg.depth, forced=forced, cut=t, intervention="capture"
                )
                for actual, expected in zip(
                    queue, capture.record["queue"], strict=True
                ):
                    torch.testing.assert_close(actual, expected[:, -1].flatten(1))


def test_probe_queue_and_geometry():
    y = torch.arange(4).repeat(16)
    h = torch.ones(len(y), 8)
    q = torch.nn.functional.one_hot(y, 4).float()
    assert sw.accuracy(c.ridge([h], y, 4)([h]), y) == 0.25
    fit = c.ridge([h, q], y, 4)
    assert sw.accuracy(fit([h, q.roll(1, 0)]), y.roll(1)) == 1
    assert c.geometry([h], y, 4)["rank"] == 0
    m = c.geometry([h, q], y, 4)
    assert m["rank"] == pytest.approx(3)
    assert m["class_fraction"] == pytest.approx(1)
    assert m["twin_distance"] > 0


def test_sync_noop_and_noise_denominators():
    cfg = job("sync")
    rows, edits = c.evaluate(cfg, sw.build(cfg, "sync"), 64, 32, 17, 6254)
    assert rows[-1]["loop"] == 17
    for row in rows:
        assert row["probe"] == row["joint_probe"]
        assert row["sync_from_start"] == row["accuracy"]
        assert (
            row["norm_probe"]
            == row["accuracy"] + (row["norm_rescued"] - row["norm_lost"]) / 32
        )
        if row["loop"] == cfg.loops:
            assert row["norm_probe"] == row["frozen_norm_probe"]
        assert row["joint_rank"] == pytest.approx(row["rank"])
    for r in edits:
        if r["edit"] == "noise":
            assert (
                0
                <= r["recovered"]
                <= r["recoverable"]
                <= r["damaged"]
                <= r["cut_correct"]
                <= 32
            )
        else:
            assert r["flips"] == r["lost"] == r["saved"] == r["gain"] == 0


def test_cli(tmp_path, monkeypatch):
    root = tmp_path / "night"
    out = tmp_path / "results"
    j = job("shuffle")
    d = root / j.tag
    d.mkdir(parents=True)
    jobs = [j, replace(j, seed=10), replace(j, task="rail")]
    n.save_json(
        root / "plan.json",
        {"code": "pilot", "keep": True, "jobs": list(map(asdict, jobs))},
    )
    n.save_json(d / "done.json", {})
    torch.save(
        {k: m.state_dict() for k, m in sw.build(j, j.policy).items()}, d / "weights.pt"
    )
    args = [
        "--run",
        str(root),
        "--out",
        str(out),
        "--device",
        "cpu",
        "--fit",
        "32",
        "--test",
        "16",
        "--depth",
        "20",
    ]
    orig = (d / "weights.pt").read_bytes()
    c.main(args)
    manifest = n.read(out / "manifest.json")
    assert list(manifest["checkpoints"]) == [j.tag]
    with zipfile.ZipFile(out / "collapse.zip") as z:
        rows = list(csv.DictReader(io.StringIO(z.read("scores.csv").decode())))
        assert int(rows[-1]["loop"]) == 20
        assert all(f.endswith((".csv", ".json")) for f in z.namelist())
    monkeypatch.setattr(c, "evaluate", lambda *a: pytest.fail("cache miss"))
    c.main(args)
    assert (d / "weights.pt").read_bytes() == orig
    with pytest.raises(SystemExit):
        c.main(args + ["--out", str(root / "bad")])


def test_legacy_pair(tmp_path):
    cfg = ls.config(
        [
            "--tasks",
            "late",
            "--arms",
            "shuffle",
            "--save",
            "--seal",
            "--width",
            "16",
            "--device",
            "cpu",
        ]
    )
    n.save_json(tmp_path / "config.json", vars(cfg))
    _, jobs = c.sources(tmp_path)
    assert {j.policy for j, _, _ in jobs} == {"learned", "shuffle"}
    for j, d, files in jobs:
        assert d.name == "late_s0_shuffle"
        blobs = {}
        for name in files:
            f = io.BytesIO()
            torch.save(ls.Looped(cfg, "late", name).state_dict(), f)
            blobs[name] = f.getvalue()
        models = c.load_models(j, blobs)
        assert c.evaluate(j, models, 32, 16, 12, 5)[0][-1]["loop"] == 12


@pytest.mark.parametrize(
    "name", sorted(sw.DONOR | sw.RANDOM | {"learned", "binary", "static"})
)
@torch.inference_mode()
def test_audit_matches_overnight_on_its_own_bank(name):
    cfg = replace(job(name), eval_batch=32)
    models = {k: m.eval() for k, m in sw.build(cfg, name).items()}
    ref, _ = sw.assess_late(cfg, models)
    rows, edits = c.evaluate(
        cfg, models, 64, cfg.eval_batch, cfg.depth, 3000000000 + cfg.seed - 10
    )
    base = next(r for r in rows if r["loop"] == cfg.loops)
    assert base["accuracy"] == ref["late_train"]
    assert rows[-1]["accuracy"] == ref["late_end"]
    assert rows[-1]["rank"] == pytest.approx(ref["late_rank"], rel=1e-4)
    drain = next(r for r in edits if r["loop"] == cfg.depth and r["edit"] == "drain")
    assert drain["accuracy"] == ref["sync_end"]
    if name in sw.DONOR | sw.RANDOM:
        assert rows[-1]["sync_from_start"] == ref["clean_end"]
