"""Rebuild the small shareable Dispatch report from completed jobs only."""

from collections import defaultdict
from statistics import mean
from zipfile import ZIP_DEFLATED, ZipFile

from . import overnight as io


def contrasts(rows):
    groups = defaultdict(dict)
    for r in rows:
        groups[r["task"], r["world"], r["seed"]][r["arm"]] = r
    pairs = []
    for (task, world, seed), group in sorted(groups.items()):
        metric, sign = ("bpb", -1) if task == "lm" else ("success", 1)
        for arm, comparators in [
            ("hybrid", ("shuffle", "receiver", "sync")),
            ("dispatch", ("dispatch_now", "shift", "shift_hold", "hybrid")),
            ("shift", ("receiver", "sync", "direct")),
            ("direct", ("sync", "hybrid", "dispatch")),
        ]:
            for control in comparators:
                if arm in group and control in group:
                    r, c = group[arm], group[control]
                    pairs.append(
                        {
                            "task": task,
                            "world": world,
                            "seed": seed,
                            "arm": arm,
                            "control": control,
                            "gain": sign * (r[metric] - c[metric]),
                            "moved": r.get("moved"),
                        }
                    )
    return pairs


def verdict(pairs, task, seeds, profile):
    rows = defaultdict(dict)
    for r in pairs:
        if (
            r["task"] == task
            and r["arm"] == "hybrid"
            and r["world"] == ("mixed" if task == "vm" else "validation")
        ):
            rows[r["seed"]][r["control"]] = r
    controls = ("shuffle", "receiver")
    matched = [s for s in seeds if all(c in rows[s] for c in controls)]
    if not matched:
        return "Awaiting hybrid, shuffle and receiver on the same seed."
    gains = [mean(rows[s][c]["gain"] for s in matched) for c in controls]
    wins = sum(all(rows[s][c]["gain"] > 0 for c in controls) for s in matched)
    moved = min(rows[s]["shuffle"]["moved"] for s in matched)
    summary = (
        f"Hybrid won both comparisons on {wins}/{len(matched)} matched seeds. "
        f"Mean gains vs shuffle {gains[0]:+.5f} and receiver {gains[1]:+.5f}. "
        f"Minimum routing disagreement {moved:.2%}. "
    )
    if profile != "screen" or len(matched) != 5 or len(seeds) != 5:
        return summary + "No five-seed screen decision."
    if moved <= 0:
        return summary + "Inactive schedule control. Inconclusive."
    if wins >= 4 and min(gains) > 0:
        return summary + "Replicate on fresh data before scaling."
    return summary + "Stop scaling this variant on this task."


def report(root, jobs, config):
    results = [
        io.read(root / j / "done.json")
        for j in jobs
        if (root / j / "done.json").is_file()
    ]
    failures = [
        io.read(root / j / "failed.json")
        for j in jobs
        if (root / j / "failed.json").is_file()
    ]
    rows = [r for result in results for r in result["scores"]]
    pairs = contrasts(rows)
    progress = [r for result in results for r in result["curve"]]
    lines = [
        "# Dispatch",
        "",
        (
            f"{len(results)} of {len(jobs)} training jobs scored. "
            "Hybrid and shuffle share one job when paired."
        ),
        "",
        (
            "Positive paired gains favor the named arm. VM gains are differences in "
            "success probability and LM gains are reductions in bits per byte."
        ),
        "",
    ]
    if failures:
        lines.extend(["## Numerical failures", ""])
        lines.extend(f"- {f['job']} — {f['reason']}" for f in failures)
        lines.extend(
            ["", "These jobs are excluded from all scores and comparisons.", ""]
        )
    for task in config["tasks"]:
        lines.extend(
            [
                "## " + task.upper(),
                "",
                verdict(pairs, task, config["seeds"], config["profile"]),
                "",
            ]
        )
    lines.extend(
        [
            "## Mean by arm",
            "",
            "| Task | World | Arm | Seeds | Success or BPB |",
            "|---|---|---|---:|---:|",
        ]
    )
    means = defaultdict(list)
    for r in rows:
        means[r["task"], r["world"], r["arm"]].append(
            r["bpb" if r["task"] == "lm" else "success"]
        )
    for (task, world, arm), values in sorted(means.items()):
        lines.append(
            f"| {task} | {world} | {arm} | {len(values)} | {mean(values):.5f} |"
        )
    lines.extend(
        [
            "",
            (
                "Partial means can cover different seeds. Use paired.csv for comparisons. "
                "See DISPATCH.md for cost accounting and exploratory controls."
            ),
            "",
        ]
    )
    files = {
        "report.md": "\n".join(lines),
        "scores.csv": io.encode_table(rows),
        "paired.csv": io.encode_table(pairs),
        "training.csv": io.encode_table(progress),
    }
    if failures:
        files["failures.csv"] = io.encode_table(failures)
    if (root / "controls.json").exists():
        files["controls.csv"] = io.encode_table(io.read(root / "controls.json"))
    for name, content in files.items():
        io.atomic(
            root / name,
            lambda path, content=content: path.write_text(
                content, encoding="utf-8", newline=""
            ),
        )

    def pack(tmp):
        with ZipFile(tmp, "w", ZIP_DEFLATED) as z:
            if (root / "resume.json").is_file():
                z.write(root / "resume.json", "resume.json")
            for name in ["manifest.json", *files]:
                z.write(root / name, name)

    io.atomic(root / "dispatch.zip", pack)
    return len(results)
