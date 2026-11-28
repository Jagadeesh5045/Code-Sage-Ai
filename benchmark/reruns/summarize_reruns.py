"""Summarise the logged rerun outputs produced by run_reruns.py.

Reads run_1.json, run_2.json, ... in this directory and reports, per
strategy: mean judged quality per run and across runs (with the across-run
range), failure counts at exactly 0.0 and below 0.3 (the judge rubric's
"completely irrelevant" band) per run, sufficiency counts from the preserved
is_sufficient booleans per run, and the number of harness errors and judge
fallback scores per run. Also prints the dissertation run's figures, read
from benchmark/results_dissertation_run.csv by benchmark/stats.py's loader
when available, for side-by-side comparison.

Usage:
    python benchmark/reruns/summarize_reruns.py
"""

import glob
import json
import os
from collections import defaultdict

RERUN_DIR = os.path.dirname(os.path.abspath(__file__))

STRATEGIES = ["dense", "hybrid", "bm25"]


def summarise_run(run):
    by_strategy = defaultdict(list)
    for r in run["records"]:
        by_strategy[r["strategy"]].append(r)
    out = {}
    for strategy, recs in by_strategy.items():
        scores = [r["quality_score"] for r in recs]
        out[strategy] = {
            "mean_quality": round(sum(scores) / len(scores), 4) if scores else 0,
            "failures_at_zero": sum(1 for s in scores if s == 0.0),
            "failures_below_0_3": sum(1 for s in scores if s < 0.3),
            "sufficient_count": sum(1 for r in recs if r["is_sufficient"]),
            "errors": sum(1 for r in recs if r["error"]),
            "judge_fallbacks": sum(1 for r in recs if r["judge_fallback"]),
            "n": len(recs),
        }
    return out


def main():
    files = sorted(glob.glob(os.path.join(RERUN_DIR, "run_*.json")))
    files = [f for f in files if not f.endswith("summary.json")]
    if not files:
        print("No run_*.json files found. Run run_reruns.py first.")
        return
    per_run = []
    for path in files:
        with open(path) as f:
            run = json.load(f)
        per_run.append(summarise_run(run))
        print(f"{os.path.basename(path)}: model={run['model']} "
              f"temperature={run['llm_temperature']} wall={run['wall_time_s']}s")

    print(f"\n{'Strategy':<8} {'Run':>4} {'Mean':>7} {'Fail=0':>7} {'Fail<0.3':>9} {'Sufficient':>11} {'Errors':>7} {'Fallbacks':>10}")
    for i, summary in enumerate(per_run, start=1):
        for strategy in STRATEGIES:
            s = summary[strategy]
            print(f"{strategy:<8} {i:>4} {s['mean_quality']:>7.3f} "
                  f"{s['failures_at_zero']:>7} {s['failures_below_0_3']:>9} "
                  f"{s['sufficient_count']:>11} {s['errors']:>7} {s['judge_fallbacks']:>10}")

    print("\nAcross runs (mean and range of per-run means):")
    for strategy in STRATEGIES:
        means = [s[strategy]["mean_quality"] for s in per_run]
        print(f"  {strategy:<8} mean {sum(means) / len(means):.3f} "
              f"(range {min(means):.3f} to {max(means):.3f})")


if __name__ == "__main__":
    main()
