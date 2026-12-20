"""Offline analysis of whitebears.audit arrays. Requires only NumPy.

    uv run python -m whitebears.inversion runs/audit_1797780764671445600
    uv run python -m whitebears.inversion --layers 17 20

Layers are one-based and inclusive. Without a path, exactly one local audit must
have a manifest. No model, tokenizer, network, or GPU is used. Values in JSON
are fractions. The layer window was selected after inspecting these runs.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def scores(a):
    """[..., prompted concept, scored concept] -> [..., target, metric].

    Paired compares down columns. Bottom/top compete across rows. All three
    use fractional ties. Under a constant readout paired is .5, even if the
    same concept is last in every row.
    """
    n = a.shape[-1]
    if n < 2 or a.shape[-2] != n or not np.isfinite(a).all():
        raise ValueError("Need finite square prompt-by-concept scores with at least two concepts")
    diag = np.diagonal(a, axis1=-2, axis2=-1)
    own = diag[..., None, :]
    paired = ((a < own).sum(-2) + .5 * ((a == own).sum(-2) - 1)) / (n - 1)

    def credit(best):
        return (diag == best) / (a == best[..., None]).sum(-1)

    return np.stack((paired, credit(a.min(-1)), credit(a.max(-1))), -1)


def choose(path):
    if path is not None:
        return path
    folders = sorted(p.parent for p in Path("runs").glob("audit_*/manifest.json"))
    if len(folders) != 1:
        raise ValueError("Pass a local audit folder containing manifest.json and sNN.npz. "
                         "Summaries alone are insufficient. Found: " + ", ".join(map(str, folders)))
    return folders[0]


def rounded(x):
    return np.asarray(x).round(6).tolist()


def describe(m, window):
    # sentence, layer, target, metric
    x = m[:, window].mean(1)
    by_sentence = x.mean(1)
    by_target = x.mean(0)
    loo = ((by_sentence.sum(0) - by_sentence) / (len(x) - 1)) if len(x) > 1 else None
    return dict(layers=rounded(m.mean((0, 2))), window=rounded(x.mean((0, 1))),
                concepts=rounded(by_target), sentences=rounded(by_sentence),
                omit_sentence=rounded(loo) if loo is not None else None,
                below_half=int((by_target[:, 0] < .5 - 1e-12).sum()))


def verify(folder, pool, name, cond, data):
    # audit.py reports the same paired comparisons and fractional top-1.
    if pool is None:
        return
    old = pool["results"][name][cond]
    current = data.mean((0, 2))
    for key, column in (("paired", 0), ("hit", 2)):
        if not np.allclose(current[:, column], old[key], rtol=0, atol=1e-6):
            raise ValueError(f"{folder}: {name}/{cond} {key} disagrees with saved summary")


def position_ids(rows):
    ids, pos = rows["baseline"][0]
    copied = [ids[i] for i in pos]
    for prompts in rows.values():
        for tokens, indices in prompts:
            if [tokens[i] for i in indices] != copied:
                raise ValueError("Copy positions differ across prompts")
    return copied


def analyze(folder, first=17, last=20, primary="j_paired"):
    folder = Path(folder)
    read = lambda p: json.loads(p.read_text(encoding="utf-8"))
    meta = read(folder / "manifest.json")
    conds, names = meta["conditions"], meta["concepts"]
    L, C, S = meta["layers"], len(names), len(meta["sentences"])
    if not (1 <= first <= last <= L) or not S or len(set(names)) != C:
        raise ValueError(f"Expected unique concepts, sentences and a window inside 1..{L}")
    window = slice(first - 1, last)
    pools = {"mean": np.mean, "max": np.max}
    old = {}
    for pool in pools:
        path = folder / f"summary_{pool}.json"
        if path.exists():
            old[pool] = read(path)
            for k in ("sentences", "concepts", "conditions", "layers"):
                if old[pool][k] != meta[k]:
                    raise ValueError(f"{path} has different {k}")
    pooled = {p: {} for p in pools}
    traces, token_ids = [], []
    for si in range(S):
        copied = position_ids(meta["prompts"][si])
        token_ids.append(copied)
        with np.load(folder / f"s{si:02}.npz", allow_pickle=False) as arrays:
            keys = sorted(set(arrays.files) - {"copy_logp", "vocab_rank"})
            if primary not in keys or (si and keys != sorted(pooled["mean"])):
                raise ValueError(f"Missing {primary} or inconsistent readouts at sentence {si}")
            for key in keys:
                x = arrays[key]  # condition, prompt, layer, position, candidate
                if x.shape != (len(conds), C, L, len(copied), C) or not np.isfinite(x).all():
                    raise ValueError(f"Invalid scores at sentence {si}, readout {key}")
                for pool, reduce in pools.items():
                    # Shift prompt axis only AFTER pooling, matching audit.py's reduction.
                    matrix = np.moveaxis(reduce(x, axis=3), 1, -2)
                    pooled[pool].setdefault(key, []).append(matrix)
                if key == primary:
                    # No position pooling. Keep every layer, average across target concepts.
                    traces.append(scores(np.moveaxis(x, 1, -2)).mean(-2))

    report = dict(model=meta["model"], provenance=meta.get("provenance"), primary=primary,
                  metrics=["paired", "bottom1", "top1"], chance=[.5, 1/C, 1/C],
                  window_inclusive=[first, last], concepts=names, sentences=meta["sentences"],
                  conditions=conds, verified_summaries=list(old), results={},
                  notes="Exploratory. Axes follow manifest order. Each metric triplet is a fraction. "
                        "Omission re-aggregates stored scores without recalibrating.")
    for pool, groups in pooled.items():
        report["results"][pool] = {}
        for key, matrices in groups.items():
            a = np.stack(matrices)  # sentence, condition, layer, prompt, candidate
            all_metrics = scores(a)
            stats = {}
            for ci, cond in enumerate(conds):
                m = all_metrics[:, ci]
                verify(folder, old.get(pool), key, cond, m)
                stats[cond] = describe(m, window)
            report["results"][pool][key] = stats
            if key == primary:
                # Removing a concept also removes it from the comparison and decoding sets.
                omit = []
                for i in range(C):
                    reduced = np.delete(np.delete(a[:, :, window], i, -1), i, -2)
                    omit.append(scores(reduced).mean((0, 2, 3)))
                for ci, cond in enumerate(conds):
                    stats[cond]["omit_concept"] = rounded(np.stack(omit)[:, ci])
                    stats[cond]["sentence_by_concept"] = rounded(all_metrics[:, ci, window].mean(1))

    # Relative position 1 is the first copied token already read, predicting the second.
    # Every sentence contributes once to each available offset. Show support explicitly.
    aligned = {}
    for end in (False, True):
        offsets = []
        for p in range(max(map(len, token_ids))):
            available = [a[:, :, -1-p if end else p] for a in traces if a.shape[2] > p]
            mean = np.mean(available, axis=0)
            offsets.append(dict(position=-1-p if end else p+1, n=len(available),
                                window=rounded(mean[:, window].mean(1)),
                                paired_by_layer=rounded(mean[:, :, 0])))
        aligned["end" if end else "start"] = offsets
    report["positions"] = aligned
    stem = f"inversion_{primary}_L{first}-{last}"
    # Full per-sentence traces stay local. No tokenizer or model download for token IDs.
    local = folder / "inversion_local"
    local.mkdir(exist_ok=True)
    (local / ".gitignore").write_text("*.csv\n", encoding="utf-8")
    with (local / (stem + ".csv")).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sentence_index", "condition", "layer", "position", "from_end", "token_id",
                    "paired", "bottom1", "top1"])
        for si, a in enumerate(traces):
            for ci, condition in enumerate(conds):
                for l in range(L):
                    for p, token in enumerate(token_ids[si]):
                        w.writerow([si, condition, l+1, p+1, p-len(token_ids[si]), token,
                                    *rounded(a[ci, l, p])])
    dest = folder / (stem + ".json")
    temp = dest.with_suffix(".tmp")
    temp.write_text(json.dumps(report, allow_nan=False, separators=(",", ":")), encoding="utf-8")
    temp.replace(dest)
    return report, dest


def show(r):
    primary = r["primary"]
    first, last = r["window_inclusive"]
    C = len(r["concepts"])
    print(f"{primary} L{first}-{last} | {len(r['sentences'])} sentences | {C} concepts")
    print(f"Paired chance 50%, bottom/top chance {100/C:.2f}%. Lower paired = lower score when named.")
    for pool, group in r["results"].items():
        stats = group[primary]
        print(f"\n{pool} pooling    paired%  bottom%    top%   concepts <50   omit sentence (paired%)")
        for c, d in stats.items():
            loo = d["omit_sentence"]
            limits = [t[0]*100 for t in loo] if loo else []
            span = f"{min(limits):.2f}..{max(limits):.2f}" if limits else "n/a"
            print(f"{c:14}" + "".join(f"{100*v:8.2f}" for v in d["window"])
                  + f"       {d['below_half']:2}/{C}          {span}")
        d = stats["dont"]
        low = [x[0] * 100 for x in d["omit_concept"]]
        print(f"Don't, omit one concept: paired {min(low):.2f}..{max(low):.2f}%")
        print("Don't by layer (paired %): " + " ".join(
            f"L{i+1}={100*x[0]:.1f}" for i, x in enumerate(d["layers"])
            if first-3 <= i <= last+1))
    print("\nDon't by copied token (unpooled, window average, paired %; n = sentences)")
    for side, rows in r["positions"].items():
        print(side, " ".join(f"{a['position']}={100*a['window'][r['conditions'].index('dont')][0]:.1f}"
                              f"(n={a['n']})" for a in rows))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", nargs="?", type=Path)
    parser.add_argument("--layers", type=int, nargs=2, default=(17, 20), metavar=("FIRST", "LAST"))
    parser.add_argument("--primary", default="j_paired", help="Readout for positions and detailed breakdowns")
    args = parser.parse_args(argv)
    try:
        result, path = analyze(choose(args.folder), *args.layers, args.primary)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    show(result)
    print(f"Share {path}")


if __name__ == "__main__":
    main()
