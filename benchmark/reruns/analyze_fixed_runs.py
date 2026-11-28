"""Analysis of the fixed-reranker reruns for the preprint's Section 5.1.

Reads fixed_run_1.json to fixed_run_3.json in this directory (and, for the
comparison tables, the clamped run_1.json to run_3.json) and computes every
figure the seventh-pass Section 5.1 reports:

- per strategy and run: mean judged quality with a percentile bootstrap
  95% interval over queries (10,000 resamples, seed 20261128, the same
  convention as benchmark/stats.py), failure counts at exactly 0.0 and
  below 0.3, sufficiency counts from the preserved is_sufficient booleans
  and from the score threshold of 0.45, harness errors and judge fallbacks;
- exact McNemar tests for dense against hybrid failure outcomes at both
  cutoffs, per run;
- failure overlap between strategies at both cutoffs, per run;
- per-category failure counts and mean quality, pooled over the three runs
  (75 query-runs per strategy);
- the rerank-score tie rate in the recorded generation contexts: the share
  of evaluations whose context score list contains a duplicate value, and
  the share of individual scores that duplicate another score in the same
  list, at full recorded precision;
- the judge reasoning text for Q2 and Q14 in every run and strategy, for
  manual inspection of truncation complaints.

Usage:
    python benchmark/reruns/analyze_fixed_runs.py
"""

import glob
import json
import math
import os
from collections import defaultdict

import numpy as np

RERUN_DIR = os.path.dirname(os.path.abspath(__file__))
STRATEGIES = ["dense", "hybrid", "bm25"]
SEED = 20261128
RESAMPLES = 10000


def load(pattern):
    runs = []
    for path in sorted(glob.glob(os.path.join(RERUN_DIR, pattern))):
        with open(path) as f:
            runs.append(json.load(f))
    return runs


def bootstrap_ci(scores, seed):
    rng = np.random.default_rng(seed)
    arr = np.array(scores, dtype=float)
    n = len(arr)
    means = np.empty(RESAMPLES)
    for i in range(RESAMPLES):
        means[i] = rng.choice(arr, size=n, replace=True).mean()
    lo, hi = np.percentile(means, [2.5, 97.5])
    return round(float(lo), 3), round(float(hi), 3)


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value from discordant counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2 * tail)


def per_run_summary(run):
    by_strategy = defaultdict(list)
    for r in run["records"]:
        by_strategy[r["strategy"]].append(r)
    out = {}
    for strategy, recs in by_strategy.items():
        scores = [r["quality_score"] for r in recs]
        out[strategy] = {
            "mean": round(sum(scores) / len(scores), 4),
            "ci": bootstrap_ci(scores, SEED),
            "fail_zero": sum(1 for s in scores if s == 0.0),
            "fail_below_0_3": sum(1 for s in scores if s < 0.3),
            "sufficient_bool": sum(1 for r in recs if r["is_sufficient"]),
            "sufficient_0_45": sum(1 for s in scores if s >= 0.45),
            "errors": sum(1 for r in recs if r["error"]),
            "fallbacks": sum(1 for r in recs if r["judge_fallback"]),
            "scores_by_query": {r["query_id"]: r["quality_score"] for r in recs},
        }
    return out


def analyse(runs, label):
    print(f"\n===== {label} =====")
    summaries = [per_run_summary(run) for run in runs]
    for i, s in enumerate(summaries, start=1):
        for strategy in STRATEGIES:
            d = s[strategy]
            print(
                f"run {i} {strategy:<7} mean {d['mean']:.3f} CI {d['ci']} "
                f"fail0 {d['fail_zero']} fail<0.3 {d['fail_below_0_3']} "
                f"suff_bool {d['sufficient_bool']} suff>=0.45 {d['sufficient_0_45']} "
                f"errors {d['errors']} fallbacks {d['fallbacks']}"
            )
    for strategy in STRATEGIES:
        means = [s[strategy]["mean"] for s in summaries]
        print(
            f"across runs {strategy:<7} mean of means {sum(means) / len(means):.3f} "
            f"(range {min(means):.3f} to {max(means):.3f})"
        )

    # McNemar dense vs hybrid at both cutoffs, per run
    for cutoff, key in [(0.0, "fail_zero"), (0.3, "fail_below_0_3")]:
        for i, s in enumerate(summaries, start=1):
            dq = s["dense"]["scores_by_query"]
            hq = s["hybrid"]["scores_by_query"]
            if cutoff == 0.0:
                d_fail = {q for q, v in dq.items() if v == 0.0}
                h_fail = {q for q, v in hq.items() if v == 0.0}
            else:
                d_fail = {q for q, v in dq.items() if v < 0.3}
                h_fail = {q for q, v in hq.items() if v < 0.3}
            b = len(d_fail - h_fail)
            c = len(h_fail - d_fail)
            print(
                f"McNemar dense vs hybrid, cutoff {cutoff}, run {i}: "
                f"dense-only {b}, hybrid-only {c}, p = {mcnemar_exact(b, c):.3f}"
            )

    # Failure overlap per run at both cutoffs
    for cutoff in [0.0, 0.3]:
        for i, s in enumerate(summaries, start=1):
            sets = {}
            for strategy in STRATEGIES:
                sq = s[strategy]["scores_by_query"]
                if cutoff == 0.0:
                    sets[strategy] = {q for q, v in sq.items() if v == 0.0}
                else:
                    sets[strategy] = {q for q, v in sq.items() if v < 0.3}
            all_three = sets["dense"] & sets["hybrid"] & sets["bm25"]
            two = (
                (sets["dense"] & sets["hybrid"])
                | (sets["dense"] & sets["bm25"])
                | (sets["hybrid"] & sets["bm25"])
            ) - all_three
            print(
                f"overlap cutoff {cutoff} run {i}: all three {sorted(all_three)}; "
                f"exactly two {sorted(two)}; "
                f"dense only {sorted(sets['dense'] - sets['hybrid'] - sets['bm25'])}; "
                f"hybrid only {sorted(sets['hybrid'] - sets['dense'] - sets['bm25'])}; "
                f"bm25 only {sorted(sets['bm25'] - sets['dense'] - sets['hybrid'])}"
            )

    # Per-category pooled over runs
    cat = defaultdict(lambda: defaultdict(lambda: {"n": 0, "fail": 0, "scores": []}))
    for run in runs:
        for r in run["records"]:
            cell = cat[r["category"]][r["strategy"]]
            cell["n"] += 1
            cell["scores"].append(r["quality_score"])
            if r["quality_score"] < 0.3:
                cell["fail"] += 1
    print("\nper-category (pooled over runs; failures below 0.3, and mean):")
    for category in sorted(cat):
        parts = []
        for strategy in STRATEGIES:
            cell = cat[category][strategy]
            mean = sum(cell["scores"]) / len(cell["scores"]) if cell["scores"] else 0
            parts.append(f"{strategy} {cell['fail']}/{cell['n']} mean {mean:.2f}")
        print(f"  {category:<15} " + "; ".join(parts))
    return summaries


def tie_rate(runs):
    evals_with_dup = 0
    total_evals = 0
    dup_scores = 0
    total_scores = 0
    for run in runs:
        for r in run["records"]:
            scores = r.get("context_rerank_scores") or []
            if not scores:
                continue
            total_evals += 1
            total_scores += len(scores)
            seen = set()
            dups_here = 0
            for s in scores:
                if s in seen:
                    dups_here += 1
                seen.add(s)
            extra = len(scores) - len(seen)
            if extra > 0:
                evals_with_dup += 1
            dup_scores += extra
    print(
        f"\nrerank tie rate (fixed runs): {evals_with_dup} of {total_evals} evaluations "
        f"contain a duplicated context score; {dup_scores} of {total_scores} scores "
        f"duplicate an earlier score in the same context (full recorded precision)."
    )


def reasoning_extract(runs, query_ids=("Q2", "Q14")):
    for qid in query_ids:
        print(f"\n----- judge reasoning for {qid} (fixed runs) -----")
        for i, run in enumerate(runs, start=1):
            for r in run["records"]:
                if r["query_id"] == qid:
                    print(f"[run {i} {r['strategy']}] score={r['quality_score']} :: {r['judge_reasoning']}")


def main():
    fixed = load("fixed_run_*.json")
    if not fixed:
        print("No fixed_run_*.json files found.")
        return
    analyse(fixed, "FIXED RERANKER RERUNS")
    tie_rate(fixed)
    reasoning_extract(fixed)
    clamped = load("run_*.json")
    clamped = [r for r in clamped if r.get("run_set") != "fixed_reranker"]
    if clamped:
        analyse(clamped, "CLAMPED RERANKER RERUNS (sixth pass, for comparison)")


if __name__ == "__main__":
    main()
