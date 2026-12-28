from .dispatch_report import contrasts, verdict


def test_joint_wins_and_gains():
    seeds = list(range(5))
    rows = []
    for seed in seeds:
        for arm, bpb in (
            ("hybrid", 3),
            ("receiver", 2.9 if seed == 1 else 4),
            ("shuffle", 3.1),
        ):
            rows.append(
                {
                    "arm": arm,
                    "task": "lm",
                    "world": "validation",
                    "seed": seed,
                    "bpb": bpb,
                    "moved": 0.3,
                }
            )
    pairs = contrasts(rows)
    assert "Replicate" in verdict(pairs, "lm", seeds, "screen")
    assert "No five" in verdict(pairs, "lm", seeds, "pilot")
    assert "No five" in verdict(contrasts(rows[:-1]), "lm", seeds, "screen")
    rows[-1]["bpb"] = 2.99
    assert "Stop" in verdict(contrasts(rows), "lm", seeds, "screen")
    rows[0]["moved"] = 0
    assert "Inactive" in verdict(contrasts(rows), "lm", seeds, "screen")
    vm = [
        dict(row, task="vm", world="mixed", success=1 - row["bpb"] / 10) for row in rows
    ]
    assert contrasts(vm)[0]["gain"] > 0
