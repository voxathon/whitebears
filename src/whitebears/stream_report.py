"""Small, incrementally rebuilt results. No weights or text in the archive."""

from collections import defaultdict
from statistics import mean
from zipfile import ZIP_DEFLATED, ZipFile

from . import overnight as io


def summary(tables):
    scores = tables["scores"]
    for row in scores:

        def same(r, row=row):
            return r["arm"] == row["arm"] and r["seed"] == row["seed"]

        quiet = [r for r in tables["dynamics"] if same(r) and r["mode"] == "quiet"]
        base, last = quiet[0], quiet[-1]
        row["quiet_ticks"] = last["tick"]
        for metric in (
            "spread",
            "context_js_bits",
            "next_bpb",
            "prior_cost_bpb",
            "prior_js_bits",
            "resume_bpb",
            "motion",
        ):
            row["quiet_" + metric] = last[metric]
            row["start_" + metric] = base[metric]
        for mode in (
            "erase",
            "swap",
            "workspace",
            "reset",
            "clear_each",
            "immediate",
            "borrow",
        ):
            fork = [r for r in tables["forks"] if same(r) and r["mode"] == mode]
            row[mode + "_first_cost_bpb"] = fork[0]["cost_bpb"]
            row[mode + "_cost_bpb"] = (
                sum(
                    (r["last_byte"] - r["first_byte"] + 1) * r["cost_bpb"] for r in fork
                )
                / fork[-1]["last_byte"]
            )
        for g in tables["generation"]:
            if same(g):
                row[g["mode"] + "_periodic_tail"] = g["periodic_tail"]
                row[g["mode"] + "_distinct_4"] = g["distinct_4"]
    by_seed = defaultdict(dict)
    for r in scores:
        by_seed[r["seed"]][r["arm"]] = r
    for seed, arms in by_seed.items():
        for name in ("learned", "free", "fixed", "lag"):
            for other in ("sync", "fixed", "shuffle", "lag"):
                if name not in arms or other not in arms or name == other:
                    continue
                x, y = arms[name], arms[other]
                tables["paired"].append(
                    {
                        "seed": seed,
                        "arm": name,
                        "control": other,
                        "bpb_gain": y["bpb"] - x["bpb"],
                        "quiet_bpb_gain": y["quiet_next_bpb"] - x["quiet_next_bpb"],
                        "resume_bpb_gain": y["quiet_resume_bpb"]
                        - x["quiet_resume_bpb"],
                        "quiet_prior_js_difference": x["quiet_prior_js_bits"]
                        - y["quiet_prior_js_bits"],
                    }
                )


def grid(rows, column, value, picks):
    """Seed means of value by arm, at the rows whose column is in picks."""
    arms = sorted({r["arm"] for r in rows})
    lines = ["| Arm | " + " | ".join(map(str, picks)) + " |"]
    lines.append("|---|" + "---:|" * len(picks))
    for arm in arms:
        cells = []
        for p in picks:
            xs = [r[value] for r in rows if r["arm"] == arm and r[column] == p]
            cells.append(f"{mean(xs):.4f}" if xs else "—")
        lines.append(f"| {arm} | " + " | ".join(cells) + " |")
    return lines


def doubling(values):
    values = sorted(set(values))
    if len(values) <= 6:
        return values
    step = (len(values) - 1) / 5
    return sorted({values[round(i * step)] for i in range(6)})


def report(root, jobs):
    tables = defaultdict(list)
    done = 0
    for key in jobs:
        if (root / key / "failed.json").is_file():
            tables["failures"].append(io.read(root / key / "failed.json"))
        elif (root / key / "done.json").is_file():
            done += 1
            for name, rows in io.read(root / key / "done.json").items():
                tables[name].extend(rows)
    summary(tables)
    failures = tables.get("failures", [])
    lines = [
        "# Persistent byte streams",
        "",
        f"{done}/{len(jobs)} jobs scored. {len(failures)} failures.",
        "",
        (
            "All scores below are seed means. Compare matched seeds in paired.csv. Lower BPB is better. "
            "A positive swap cost means authentic history helped. Motion alone can survive loss of context."
        ),
        "",
        "| Arm | Seeds | Text BPB | Crossing | Erase cost on first byte | Final quiet spread | Final quiet motion | Resume BPB | History swap cost on resume |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in sorted({r["arm"] for r in tables["scores"]}):
        rows = [r for r in tables["scores"] if r["arm"] == arm]
        values = [
            mean(r[k] for r in rows)
            for k in (
                "bpb",
                "cross_boundary",
                "erase_first_cost_bpb",
                "quiet_spread",
                "quiet_motion",
                "quiet_resume_bpb",
                "quiet_prior_cost_bpb",
            )
        ]
        lines.append(
            f"| {arm} | {len(rows)} | " + " | ".join(f"{x:.6g}" for x in values) + " |"
        )
    paired = [
        r for r in tables["paired"] if (r["arm"], r["control"]) == ("learned", "shuffle")
    ]
    if paired:
        lines += [
            "",
            "## Shuffle BPB minus learned BPB, per seed",
            "",
            "Positive means learned timing did better. Shuffle runs the same kind of",
            "delays, borrowed from a different text lane.",
            "",
            "| Seed | Text BPB | Prediction after silence | Resume after silence |",
            "|---:|---:|---:|---:|",
        ]
        for r in sorted(paired, key=lambda r: r["seed"]):
            lines.append(
                f"| {r['seed']} | {r['bpb_gain']:+.4f} | {r['quiet_bpb_gain']:+.4f} "
                f"| {r['resume_bpb_gain']:+.4f} |"
            )
    if tables.get("dynamics"):
        quiet = [r for r in tables["dynamics"] if r["mode"] == "quiet"]
        picks = doubling(r["tick"] for r in quiet)
        lines += [
            "",
            "## Silent ticks before the next byte arrives",
            "",
            "Tick 0 means no extra silence. The first table scores the byte the model is waiting for.",
            "",
            *grid(quiet, "tick", "next_bpb", picks),
            "",
            "### Resume BPB after reading that byte",
            "",
            *grid(quiet, "tick", "resume_bpb", picks),
            "",
            "### Cost of swapping histories at resumption, BPB",
            "",
            "Positive means the model predicted better with its own history.",
            "Both forks receive the same first byte after the pause.",
            "",
            *grid(quiet, "tick", "prior_cost_bpb", picks),
        ]
    if tables.get("ages"):
        lines += [
            "",
            "## BPB by machine age, in bytes read since it started",
            "",
            "Columns show the last age of each selected bin. Different bins score different bytes.",
            "",
            *grid(
                tables["ages"],
                "last_age",
                "bpb",
                doubling(r["last_age"] for r in tables["ages"]),
            ),
        ]
    if failures:
        lines.extend(["", "## Excluded jobs", ""])
        lines.extend(f"- {r['job']} — {r['reason']}" for r in failures)
    files = {
        name + ".csv": io.encode_table(rows) for name, rows in tables.items() if rows
    }
    files["report.md"] = "\n".join(lines) + "\n"
    for name, body in files.items():
        io.atomic(
            root / name,
            lambda tmp, body=body: tmp.write_text(body, encoding="utf-8", newline=""),
        )

    def pack(tmp):
        with ZipFile(tmp, "w", ZIP_DEFLATED) as z:
            for name in ["manifest.json", *files]:
                z.write(root / name, name)

    io.atomic(root / "stream.zip", pack)
    return done, len(failures)
