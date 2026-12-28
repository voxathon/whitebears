import csv
import json
import zipfile
from dataclasses import asdict

import numpy as np
import pytest
import torch

from whitebears import overnight as night
from whitebears import railway as rail
from whitebears import revision as rev
from whitebears import switchboard as sw


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(prev)


def test_magnitude_and_direction():
    a = torch.randn(4, 8, 16)
    b = torch.randn(4, 8, 16) * 4
    old = rail.State(a, [a], None, None)
    young = rail.State(b, [b], None, None)
    mask = torch.rand(4, 8) > 0.5
    edits = rev.interventions(old, young, {"site": mask}, True)
    for mode, rad, vec in (("radius", b, a), ("direction", a, b), ("both", b, b)):
        state = edits[mode + "_site"]
        torch.testing.assert_close(state.h[~mask], a[~mask])
        x = state.h[mask]
        torch.testing.assert_close(rev.rms(x), rev.rms(rad[mask]))
        torch.testing.assert_close(x / rev.rms(x), vec[mask] / rev.rms(vec[mask]))
        assert state.queue is old.queue
    assert edits["queue"].queue is young.queue
    assert edits["queue"].h is old.h
    assert not edits["erase"].queue[0].any()


@pytest.mark.parametrize(
    "view,policy", [("sealed", "learned"), ("open", "sync"), ("sealed", "unit")]
)
@torch.inference_mode()
def test_replay(view, policy):
    cfg = night.Job("scale", 0, policy, "cpu", view=view)
    model = sw.build(cfg, policy)[policy].eval()
    ep = rev.worlds(cfg, 12, 735)
    masks = rev.masks(ep, 4)
    assert not (masks["upstream"] & (masks["fork"] | masks["branch"])).any()
    assert torch.equal(masks["upstream"].sum(1) + 2, ep.hops[-1])
    age = 18
    old = rev.prefix(model, ep, age, "early")
    young = rev.prefix(model, ep, 8, "early")
    edits = rev.interventions(old, young, masks, policy == "learned")
    trace = rev.responses(model, ep, edits)
    # Independent replays, including the original distractor time and both possible futures.
    for i, case in enumerate(("latent", "control")):
        fresh = rail.generate(
            cfg,
            np.random.default_rng(742),
            np.random.default_rng(735).integers(1, 4, 12),
            case,
            age + 16,
            (4, age),
            12,
        )
        for changed in (True, False):
            state = model.initial(fresh)
            preds = []
            for t in range(age + 16):
                event = fresh.events.get(t) if t != age or changed else None
                state, out, _ = model.step(state, fresh.edges, event)
                if t >= age:
                    preds.append(out.argmax(1) == fresh.targets[age - 1 + int(changed)])
            if i == 0:
                if changed:
                    a = torch.stack(preds)
                else:
                    b = torch.stack(preds)
            else:
                correct = (a if changed else b) & torch.stack(preds)
                np.testing.assert_array_equal(
                    trace[:, int(not changed), 0], correct.numpy()
                )
    if policy != "learned":
        np.testing.assert_array_equal(
            trace[:, :, 1], trace[:, :, list(edits).index("both_all")]
        )
    if policy == "unit":
        np.testing.assert_array_equal(
            trace[:, :, 0], trace[:, :, list(edits).index("radius_all")]
        )
    if view == "open":
        torch.testing.assert_close(
            old.switches, rev.prefix(model, ep, age, "late").switches
        )


def test_nochange_and_latency():
    t = np.ones((16, 2, 2, 4), bool)
    t[:, 0, 0, 0] = False
    t[:, 1, 1, 1] = False
    t[1:, 0, 1, 2] = False
    base, edit = rev.metrics(t, 4)
    assert base["clean"] == 0.75
    assert edit["clean"] == 0.5
    assert edit["rescued"] == 0.25 and edit["broken"] == 0.5
    assert edit["miss"] == 0.5 and edit["latency"] == 9


def test_cli(tmp_path):
    run = tmp_path / "run"
    out = tmp_path / "results"
    j = night.Job("scale", 2, "sync", "cpu")
    folder = run / j.tag
    folder.mkdir(parents=True)
    (run / "plan.json").write_text(
        json.dumps({"keep": True, "jobs": [asdict(j)], "code": night.fingerprint()})
    )
    torch.save(
        {"sync": sw.build(j, "sync")["sync"].state_dict()}, folder / "weights.pt"
    )
    (folder / "done.json").write_text("{}")
    before = {p: p.stat().st_mtime_ns for p in run.rglob("*")}
    rev.main(
        [
            "--run",
            str(run),
            "--out",
            str(out),
            "--graphs",
            "3",
            "--ages",
            "16",
            "--device",
            "cpu",
        ]
    )
    assert before == {p: p.stat().st_mtime_ns for p in run.rglob("*")}
    with zipfile.ZipFile(out / "revision.zip") as z:
        assert set(z.namelist()) == {"manifest.json", "scores.csv", "means.csv"}
        assert (
            len(list(csv.DictReader(z.read("scores.csv").decode().splitlines()))) == 30
        )
