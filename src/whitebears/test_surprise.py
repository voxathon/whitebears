"""Reproduce the native trajectory and test counterfactual branch isolation."""

import csv
import zipfile
from dataclasses import asdict, replace

import pytest
import torch

from . import collapse as audit
from . import loop_shift as ls
from . import overnight as night
from . import surprise as su
from . import switchboard as sw


@pytest.fixture(scope="module", autouse=True)
def threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def example(policy):
    legacy = policy in ("clock", "inject")
    j = night.Job(
        "legacy" if legacy else "late",
        0,
        policy,
        "cpu",
        task="late",
        loops=8,
        width=16,
        symbols=8,
    )
    models = {policy: ls.Looped(j, "late", policy)} if legacy else sw.build(j, policy)
    return j, {k: m.eval() for k, m in models.items()}


@pytest.mark.parametrize(
    "policy",
    sorted(
        {j.policy for j in night.design(1, "cpu") if j.task == "late"}
        | {"clock", "inject"}
    ),
)
@torch.inference_mode()
def test_replay_and_forks(policy):
    j, models = example(policy)
    model = models[policy]
    world = su.World(j, models, 32, 20, 470)
    snapshots = world.histories([8, 16], 4)
    batch = world.batch
    forced = audit.schedule(j, models, batch, 20, 471)
    original = model(
        batch, 20, forced=forced, observe=True, cut=16, intervention="capture"
    )
    for t in (8, 16):
        torch.testing.assert_close(
            snapshots[t]["xor"].h, original.trace["states"][t][:, -1]
        )
    for q, ref in zip(snapshots[16]["xor"].q, original.record["queue"], strict=True):
        torch.testing.assert_close(q, ref[:, -1])
    # Both choices must recover the ordinary single-command forward pass,
    # including pre-cue deliveries. Use identical external schedule draws.
    y, r = world.challenge(world.first, "choose", 4, 1.0, 1.0, 4, model.block)
    for bit in (0, 1):
        ref = model(
            replace(batch, cue=torch.full_like(batch.cue, bit)), 8, forced=forced
        )
        h = r["live", 4][0].view(2, 32, -1)[bit]
        torch.testing.assert_close(model.read(model.norm(h)), ref.logits)
    assert torch.equal(y[0], ls.exchange(y[1]))
    for task in ("choose", "xor"):
        state = snapshots[16][task]
        y, trial = world.challenge(state, task, 16, 1.0, 1.0, 4, model.block)
        # Identical blocks and schedule must reproduce the random-control branch.
        for name in ("", "radius_", "louder_"):
            for a, b in zip(
                trial[name + "random", 4], trial[name + "replay", 4], strict=True
            ):
                torch.testing.assert_close(a, b)
        if policy == "sync":
            for mode in ("empty", "sync", "replay"):
                torch.testing.assert_close(trial[mode, 4][0], trial["live", 4][0])
        if task == "xor":
            assert torch.equal(y[0], 1 - y[1])
            assert torch.equal(y[0], ls.exchange(y[1]))
            assert y.size(1) > 0


@torch.inference_mode()
def test_sealed_and_no_future_cue():
    j, models = example("learned")
    world = su.World(j, models, 64, 20, 444)
    a = world.histories([8, 16], 4)
    # The waiting branch cannot depend on a withheld cue, the target, or table rereads.
    world.batch.cue.bitwise_xor_(1)
    world.batch.table.zero_()
    world.batch.target.fill_(3)
    b = world.histories([8, 16], 4)
    assert torch.equal(a[16]["choose"].h, b[16]["choose"].h)
    assert not torch.equal(a[16]["xor"].h, b[16]["xor"].h)


def test_quartet_additive_impossibility_and_positive_control():
    # A single affine head cannot reverse a pair's ordering with command alone.
    a = torch.arange(-5, 6).float()
    u, v, c = torch.cartesian_prod(a, a, a).T
    pred = torch.stack([u, v, u + c, v + c]).T
    labels = torch.tensor([[0, 1], [1, 0]]).repeat(1, len(u))
    assert not su.quartet(
        (pred.reshape(-1, 2, 2).transpose(0, 1) > 0).long(), labels
    ).any()
    assert su.quartet(labels, labels).all()
    feats = (2 * labels.flatten()[:, None] - 1).float()
    probe = su.fit_reader(feats, labels, 2)
    assert su.quartet(probe([feats]).argmax(1), labels).all()


def test_end_to_end(tmp_path, monkeypatch):
    j, models = example("shuffle")
    root = tmp_path / "run"
    folder = root / j.tag
    folder.mkdir(parents=True)
    out = tmp_path / "audit"
    night.save_json(
        root / "plan.json",
        {"code": "test", "keep": True, "jobs": [asdict(j), asdict(replace(j, seed=4))]},
    )
    night.save_json(folder / "done.json", {})
    path = folder / "weights.pt"
    torch.save({k: m.state_dict() for k, m in models.items()}, path)
    original = path.read_bytes()
    args = [
        "--device",
        "cpu",
        "--run",
        str(root),
        "--out",
        str(out),
        "--ages",
        "16",
        "32",
        "--fit",
        "64",
        "--test",
        "64",
    ]
    su.main(args)
    with zipfile.ZipFile(out / "surprise.zip") as z:
        assert sorted(z.namelist()) == [
            "manifest.json",
            "means.csv",
            "scores.csv",
            "state_means.csv",
            "states.csv",
        ]
        rows = list(csv.DictReader(z.read("scores.csv").decode().splitlines()))
        for r in rows:
            if r["steps"] == "0":
                assert float(r["raw_quartet"]) == 0
            if r["task"] == "xor":
                assert r["native_acc"] == ""
                assert (
                    0
                    <= int(r["raw_solved_missed"])
                    <= int(r["both_missed"])
                    <= int(r["test_pairs"])
                )
        states = list(csv.DictReader(z.read("states.csv").decode().splitlines()))
        assert [int(r["age"]) for r in states] == [4, 8, 16, 32]
        assert states[-1]["cos_secants"]
    monkeypatch.setattr(su, "evaluate", lambda *a: pytest.fail("cache miss"))
    su.main(args)
    assert path.read_bytes() == original
    with pytest.raises(SystemExit):
        su.main(args + ["--out", str(root / "bad")])
