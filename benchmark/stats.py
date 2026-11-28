"""Reproduce the retrieval-benchmark statistics reported in the paper.

Reads benchmark/results_dissertation_run.csv (per-query judged quality scores
transcribed from the author's MSc dissertation, Aston University, 2026,
Table 7.2) and computes:

  * mean judged quality per strategy;
  * percentile bootstrap 95% confidence intervals for each mean and for the
    paired dense-minus-hybrid mean difference (10,000 resamples over queries,
    seed 20261128);
  * failure counts under each cutoff used in the paper (exactly 0.0; below 0.3,
    the judge rubric's "completely irrelevant" band; at least 0.3; at least
    0.45, the sufficiency threshold);
  * exact two-sided McNemar tests on paired failure outcomes for each pair of
    strategies, under both failure definitions (exactly 0.0 and below 0.3).

Only the Python standard library is used, and the bootstrap seed is fixed, so
running this script always produces the same output.

Usage:
    python benchmark/stats.py
"""

import csv
import os
import random
from math import comb

SEED = 20261128
RESAMPLES = 10000
STRATEGIES = ["dense", "bm25", "hybrid"]

RESULTS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "results_dissertation_run.csv")


def load_scores(path=RESULTS_PATH):
    """Return {strategy: [scores in query order]} from the results CSV."""
    scores = {s: [] for s in STRATEGIES}
    with open(path, newline="") as f:
        rows = [line for line in f if not line.startswith("#")]
    for row in csv.DictReader(rows):
        for s in STRATEGIES:
            scores[s].append(float(row[s]))
    return scores


def percentile(sorted_values, q):
    """Percentile with linear interpolation, q in [0, 1]."""
    if not sorted_values:
        raise ValueError("no values")
    pos = q * (len(sorted_values) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = pos - lo
    return sorted_values[lo] * (1 - frac) + sorted_values[hi] * frac


def bootstrap_mean_ci(values, rng, resamples=RESAMPLES):
    n = len(values)
    means = []
    for _ in range(resamples):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    return percentile(means, 0.025), percentile(means, 0.975)


def bootstrap_paired_diff_ci(a, b, rng, resamples=RESAMPLES):
    diffs = [x - y for x, y in zip(a, b)]
    n = len(diffs)
    means = []
    for _ in range(resamples):
        sample = [diffs[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    return sum(diffs) / n, percentile(means, 0.025), percentile(means, 0.975)


def mcnemar_exact(b, c):
    """Exact two-sided McNemar p-value from discordant pair counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2 * tail)


def discordant(fail_a, fail_b):
    """b = A fails and B does not; c = B fails and A does not."""
    b = sum(1 for x, y in zip(fail_a, fail_b) if x and not y)
    c = sum(1 for x, y in zip(fail_a, fail_b) if y and not x)
    return b, c


def main():
    scores = load_scores()
    n = len(scores["dense"])
    rng = random.Random(SEED)

    print(f"Queries: {n}   Bootstrap: {RESAMPLES} resamples, seed {SEED}\n")

    print("Mean judged quality (95% bootstrap CI):")
    for s in STRATEGIES:
        vals = scores[s]
        mean = sum(vals) / len(vals)
        lo, hi = bootstrap_mean_ci(vals, rng)
        print(f"  {s:<7} {mean:.3f}  [{lo:.2f}, {hi:.2f}]")

    diff, lo, hi = bootstrap_paired_diff_ci(scores["dense"], scores["hybrid"], rng)
    print(f"\nPaired mean difference, dense minus hybrid: "
          f"{diff:.2f}  [{lo:.2f}, {hi:.2f}]")

    print("\nFailure counts by cutoff (of 25):")
    print(f"  {'Cutoff':<28}{'Dense':>6}{'Hybrid':>7}{'BM25':>6}")
    defs = [
        ("Exactly 0.0 (complete failure)", lambda v: v == 0.0),
        ("Below 0.3 (rubric: irrelevant)", lambda v: v < 0.3),
        ("At least 0.3", lambda v: v >= 0.3),
        ("At least 0.45 (sufficient)", lambda v: v >= 0.45),
    ]
    for label, pred in defs:
        counts = {s: sum(1 for v in scores[s] if pred(v)) for s in STRATEGIES}
        print(f"  {label:<28}{counts['dense']:>6}{counts['hybrid']:>7}"
              f"{counts['bm25']:>6}")

    print("\nExact McNemar tests on paired failure outcomes:")
    pairs = [("dense", "hybrid"), ("dense", "bm25"), ("hybrid", "bm25")]
    for label, pred in [("failures = exactly 0.0", lambda v: v == 0.0),
                        ("failures = below 0.3", lambda v: v < 0.3)]:
        print(f"  {label}:")
        for a, b in pairs:
            fa = [pred(v) for v in scores[a]]
            fb = [pred(v) for v in scores[b]]
            d_b, d_c = discordant(fa, fb)
            p = mcnemar_exact(d_b, d_c)
            print(f"    {a} vs {b}: discordant {d_b} vs {d_c}, p = {p:.3f}")


if __name__ == "__main__":
    main()
