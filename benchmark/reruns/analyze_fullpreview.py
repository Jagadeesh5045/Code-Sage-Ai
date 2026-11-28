"""Compare the full-preview run against the three fixed-reranker runs.

The full-preview run (fullpreview_run_1.json) repeats the headline
configuration of fixed_run_1..3.json exactly, except that the judge was
shown the full text of each of the top 5 chunks instead of the first
300 characters. This script reports, per strategy: the mean judged
quality in the full-preview run and in the fixed runs, how many of the
75 evaluations changed score against the fixed three-run mean, the
direction and mean size of the changes, the scores for Q2 and Q14, and
the judge_preview_chars distribution recorded by the full-preview run.

Usage: python3 analyze_fullpreview.py
"""

import json
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
STRATEGIES = ["dense", "hybrid", "bm25"]


def load(name):
    with open(os.path.join(HERE, name)) as fh:
        return json.load(fh)["records"]


def score_map(records):
    return {(r["query_id"], r["strategy"]): r["quality_score"] for r in records}


def main():
    fixed_maps = [score_map(load(f"fixed_run_{i}.json")) for i in (1, 2, 3)]
    full = load("fullpreview_run_1.json")
    full_map = score_map(full)

    keys = sorted(full_map)
    fixed_mean = {
        k: sum(m[k] for m in fixed_maps) / len(fixed_maps) for k in keys
    }

    def diff(k):
        return round(full_map[k] - fixed_mean[k], 9)

    changed = [k for k in keys if diff(k) != 0]
    rose = [k for k in changed if diff(k) > 0]
    fell = [k for k in changed if diff(k) < 0]
    shifts = [full_map[k] - fixed_mean[k] for k in keys]

    print(f"Evaluations compared: {len(keys)}")
    print(f"Changed vs fixed three-run mean: {len(changed)} "
          f"(rose {len(rose)}, fell {len(fell)}, unchanged {len(keys) - len(changed)})")
    print(f"Mean shift across all evaluations: {statistics.mean(shifts):+.3f}")
    print()
    qids = [f"Q{i}" for i in range(1, 26)]
    for strat in STRATEGIES:
        fmean = statistics.mean(fixed_mean[(q, strat)] for q in qids)
        pmean = statistics.mean(full_map[(q, strat)] for q in qids)
        print(f"{strat:7s} fixed three-run mean {fmean:.3f}  "
              f"full-preview {pmean:.3f}  shift {pmean - fmean:+.3f}")
    print()
    for qid in ("Q2", "Q14"):
        for strat in STRATEGIES:
            per_run = [m[(qid, strat)] for m in fixed_maps]
            print(f"{qid} {strat:7s} fixed runs {per_run} "
                  f"(mean {fixed_mean[(qid, strat)]:.2f})  "
                  f"full-preview {full_map[(qid, strat)]:.2f}")
    print()
    chars = [r["judge_preview_chars"] for r in full]
    print(f"judge_preview_chars: median {int(statistics.median(chars))}, "
          f"mean {statistics.mean(chars):.0f}, max {max(chars)}; "
          f"{sum(1 for c in chars if c > 1500)} of {len(chars)} evaluations "
          f"exceeded the 1500-character cap of the headline runs")


if __name__ == "__main__":
    main()
