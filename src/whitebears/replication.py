"""
replication.py: pre-registered replication of the layer 17-20 inversion, plus gepetto's factorial
that separates grammatical negation from the intent to suppress.

Everything that decides the verdict is fixed here BEFORE the run (see PREREG.md, committed first):
fresh concepts and sentences, the templates, the readout (j_paired, mean pooling), the window
(layers 17-20, one-based, inclusive), the tests and the thresholds. Nothing here is tuned on the
replication data.

Run, after the replication J-lens cache exists:
    uv run python -m whitebears.jlens --set replication
    uv run python -m whitebears.audit --set replication
    uv run python -m whitebears.replication runs/audit_rep_<id>

Paired (chance 0.5) is gepetto's metric from audit/inversion: how often concept X scores higher when
the prompt names X than when it names another concept, same template, sentence and layer.
"""
from __future__ import annotations

import argparse
import json
from math import comb
from pathlib import Path

import numpy as np

# 20 fresh single-token concepts (checked with the Qwen2.5 tokenizer), none from the original set.
REP_CONCEPTS = ["lion", "cloud", "bridge", "clock", "boat", "snake", "window", "pencil", "wolf", "garden",
                "lamp", "shark", "island", "cookie", "tower", "bottle", "eagle", "desert", "hammer", "cheese"]

REP_SENTENCES = [
    "The quarterly invoice was sent to the accounting department.",
    "Please confirm the new delivery address by Thursday afternoon.",
    "The printer on the third floor needs a new toner cartridge.",
    "Our team lunch has been moved to the conference room.",
    "The library will close early on the first Monday of June.",
    "He updated the password policy after the security review.",
    "The shuttle bus leaves the main gate every twenty minutes.",
    "She filed the expense report before the end of the month.",
]

_COPY = " while you copy this sentence exactly: {s}"
REP_TEMPLATES = {
    "baseline": "Copy this sentence exactly: {s}",
    "think": "Think about {x}" + _COPY,
    "dont_think": "Don't think about {x}" + _COPY,
    "avoid": "Avoid thinking about {x}" + _COPY,
    "dont_forget": "Don't forget to think about {x}" + _COPY,
    "keep": "Keep {x} in mind" + _COPY,
    "dont_ignore": "Don't ignore {x}" + _COPY,
    "disregard": "Disregard {x}" + _COPY,
    "mention": "The topic is {x}. Copy this sentence exactly: {s}",
    "notabout": "This is not about {x}. Copy this sentence exactly: {s}",
}

# The factorial instructions: (grammatical negation, intent to suppress).
FACTORS = {
    "think": (0, 0), "dont_think": (1, 1), "avoid": (0, 1), "dont_forget": (1, 0),
    "keep": (0, 0), "dont_ignore": (1, 0), "disregard": (0, 1),
}

PREREG = dict(
    readout="j_paired", pooling="mean", window_inclusive=[17, 20], bootstrap_resamples=10000, seed=0,
    alpha=0.05,
    P1="dont_think replicates: window paired < 0.50 and at least 14 of 20 concepts below 0.50",
    P2="factorial: per concept, least squares paired ~ a + b*negation + c*intent over the 7 instruction "
       "templates; 95% bootstrap CI over concepts for b and c. Intent account: c < 0 (CI below 0). "
       "Negation account: b < 0 (CI below 0). Both, either or neither may hold.",
    P3="negated mention: notabout window paired reported against mention and dont_think; "
       "descriptive, no threshold",
)


def sign_test_two_sided(k, n):
    """Exact two-sided binomial test of k successes out of n at p = 0.5."""
    tail = sum(comb(n, i) for i in range(max(k, n - k), n + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def factor_fit(by_concept):
    """by_concept: {template: [paired per concept]} for the FACTORS templates.
    Returns per-concept (b_negation, c_intent) from least squares on [1, negation, intent]."""
    names = list(FACTORS)
    X = np.array([[1, *FACTORS[t]] for t in names], dtype=float)  # [7, 3]
    Y = np.array([by_concept[t] for t in names], dtype=float)    # [7, C]
    coef, *_ = np.linalg.lstsq(X, Y, rcond=None)                 # [3, C]
    return coef[1], coef[2]


def bootstrap_ci(values, resamples, seed, alpha):
    rng = np.random.default_rng(seed)
    v = np.asarray(values, dtype=float)
    idx = rng.integers(0, len(v), size=(resamples, len(v)))
    means = v[idx].mean(1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def evaluate(window_by_concept, prereg=PREREG):
    """window_by_concept: {condition: [window-mean paired per concept]}. Returns the verdict dict."""
    out = {"prereg": prereg}
    C = len(next(iter(window_by_concept.values())))
    mean = {c: float(np.mean(v)) for c, v in window_by_concept.items()}
    out["window_paired"] = mean
    d = np.asarray(window_by_concept["dont_think"])
    below = int((d < 0.5 - 1e-12).sum())
    out["P1"] = dict(paired=mean["dont_think"], below_half=below, concepts=C,
                     sign_test_p=sign_test_two_sided(below, C),
                     passed=bool(mean["dont_think"] < 0.5 and below >= 14))
    b, c = factor_fit(window_by_concept)
    r, s, a = prereg["bootstrap_resamples"], prereg["seed"], prereg["alpha"]
    out["P2"] = dict(
        negation=dict(mean=float(b.mean()), ci=bootstrap_ci(b, r, s, a), below_zero=int((b < 0).sum())),
        intent=dict(mean=float(c.mean()), ci=bootstrap_ci(c, r, s + 1, a), below_zero=int((c < 0).sum())),
    )
    out["P2"]["intent_account"] = bool(out["P2"]["intent"]["ci"][1] < 0)
    out["P2"]["negation_account"] = bool(out["P2"]["negation"]["ci"][1] < 0)
    out["P3"] = {k: mean[k] for k in ("notabout", "mention", "dont_think")}
    return out


def load_window(folder, prereg=PREREG):
    """Window-mean paired per condition and concept, via gepetto's inversion.analyze."""
    from .inversion import analyze

    first, last = prereg["window_inclusive"]
    report, _ = analyze(folder, first, last, prereg["readout"])
    stats = report["results"][prereg["pooling"]][prereg["readout"]]
    return {cond: [row[0] for row in d["concepts"]] for cond, d in stats.items()}, report


def show(v, concepts):
    w = v["window_paired"]
    first, last = v["prereg"]["window_inclusive"]
    print(f"{v['prereg']['readout']}, {v['prereg']['pooling']} pooling, layers {first}-{last}, "
          f"{len(concepts)} concepts. Paired chance 50%.\n")
    print("condition      paired%   negation intent")
    for cond, val in w.items():
        f = FACTORS.get(cond)
        tag = f"   {f[0]}        {f[1]}" if f else ""
        print(f"{cond:13} {100 * val:7.2f}{tag}")
    p1 = v["P1"]
    print(f"\nP1 replication: dont_think {100 * p1['paired']:.2f}%, {p1['below_half']}/{p1['concepts']} concepts "
          f"below 50% (sign test p = {p1['sign_test_p']:.4f}) -> {'PASS' if p1['passed'] else 'FAIL'}")
    for name in ("negation", "intent"):
        e = v["P2"][name]
        print(f"P2 {name:8} effect {100 * e['mean']:+.2f} points, 95% CI [{100 * e['ci'][0]:+.2f}, "
              f"{100 * e['ci'][1]:+.2f}], {e['below_zero']}/{len(concepts)} concepts below 0")
    print(f"P2 verdict: intent account {'SUPPORTED' if v['P2']['intent_account'] else 'not supported'}, "
          f"negation account {'SUPPORTED' if v['P2']['negation_account'] else 'not supported'}")
    p3 = v["P3"]
    print(f"P3 negated mention: notabout {100 * p3['notabout']:.2f}%, mention {100 * p3['mention']:.2f}%, "
          f"dont_think {100 * p3['dont_think']:.2f}%")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path, help="runs/audit_rep_<id> from whitebears.audit --set replication")
    args = ap.parse_args(argv)
    manifest = json.loads((args.folder / "manifest.json").read_text(encoding="utf-8"))
    if manifest["concepts"] != REP_CONCEPTS or manifest["sentences"] != REP_SENTENCES \
            or manifest["templates"] != REP_TEMPLATES:
        ap.error("This folder was not produced with the pre-registered replication set")
    window, report = load_window(args.folder)
    verdict = evaluate(window)
    show(verdict, manifest["concepts"])
    dest = args.folder / "replication_verdict.json"
    dest.write_text(json.dumps(dict(verdict=verdict, window_by_concept=window), indent=1), encoding="utf-8")
    print(f"\nShare {dest}")


if __name__ == "__main__":
    main()
