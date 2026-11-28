"""Logged reproduction runs of the 25-query retrieval benchmark.

Runs the released benchmark (benchmark/queries_25.json) three times against
an ingested project, capturing the full record the original dissertation run
did not preserve: for every query and strategy, the judged quality score, the
judge's is_sufficient boolean, the judge's reasoning text, any harness
exception (which eval_benchmark records as a score of 0), and any judge
fallback event (check_quality returns a similarity-average score with a
reasoning string starting "Heuristic evaluation based on similarity scores"
when the judge call errors).

Temperature: the system has a single shared LLM temperature,
config.LLM_TEMPERATURE, used by both the query planner and the quality judge
through core.openrouter.quick_llm. This runner sets config.LLM_TEMPERATURE = 0
at runtime before any benchmark call, so planner and judge both run at
temperature 0 in the reruns. No system code is modified; the override is a
runtime attribute assignment in this script only, and it is recorded in every
output file's metadata.

The evaluation logic is unchanged. This script calls
eval_benchmark.evaluate_strategy exactly as eval_benchmark.run_benchmark
does, with a pass-through wrapper around eval_benchmark.check_quality that
only records the returned dict (reasoning and fallback detection) before
returning it untouched.

Prerequisites:
    - A virtual environment with requirements.txt installed.
    - OPENROUTER_API_KEY set in the environment (config.py reads it via
      os.getenv). The script refuses to start without it.
    - The Code Sage codebase ingested as a project with status "ready"
      (see benchmark/reruns/README.md).

Usage:
    python benchmark/reruns/run_reruns.py [--runs 3] [--project-id ID]

Outputs (in this directory):
    run_1.json, run_2.json, run_3.json   full per-query records per run
    runs are also summarised by benchmark/reruns/summarize_reruns.py
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone

# Repository root is two levels up from this file (benchmark/reruns/).
RERUN_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(RERUN_DIR))
sys.path.insert(0, REPO_ROOT)
os.chdir(REPO_ROOT)

import config

# Fail fast: no key, no run. The key value is never printed or stored.
if not config.OPENROUTER_API_KEY:
    sys.exit(
        "OPENROUTER_API_KEY is not set (config.OPENROUTER_API_KEY is empty). "
        "Export a valid OpenRouter key in the environment and re-run. "
        "See benchmark/reruns/README.md."
    )

# Temperature override for the reruns (see module docstring): the planner
# and the judge share config.LLM_TEMPERATURE; set both to 0 at runtime.
config.LLM_TEMPERATURE = 0

import eval_benchmark
from core.database import get_all_projects, get_project

FALLBACK_REASONING_PREFIX = "Heuristic evaluation based on similarity scores"

# Records captured by the check_quality wrapper, in call order.
_quality_records = []
_original_check_quality = eval_benchmark.check_quality


def _recording_check_quality(query, retrieved_chunks):
    result = _original_check_quality(query, retrieved_chunks)
    reasoning = result.get("reasoning", "") or ""
    _quality_records.append(
        {
            "judge_reasoning": reasoning,
            "judge_fallback": reasoning.startswith(FALLBACK_REASONING_PREFIX),
            "judge_is_sufficient": result.get("is_sufficient"),
            "judge_quality_score": result.get("quality_score"),
        }
    )
    return result


eval_benchmark.check_quality = _recording_check_quality

STRATEGY_LABELS = {"dense": "dense", "sparse": "bm25", "hybrid": "hybrid"}


def load_queries():
    path = os.path.join(REPO_ROOT, "benchmark", "queries_25.json")
    with open(path) as f:
        raw = json.load(f)
    queries = []
    for i, item in enumerate(raw):
        if isinstance(item, dict):
            queries.append(
                {
                    "id": item.get("id", f"Q{i + 1}"),
                    "question": item["question"],
                    "category": item.get("category"),
                }
            )
        else:
            queries.append({"id": f"Q{i + 1}", "question": item, "category": None})
    return queries


def select_project(project_id):
    if project_id:
        project = get_project(project_id)
        if not project:
            sys.exit(f"Project {project_id} not found.")
        return project
    ready = [p for p in get_all_projects() if p["status"] == "ready"]
    if not ready:
        sys.exit("No ready projects. Ingest the codebase first (see README.md in this directory).")
    if len(ready) > 1:
        sys.exit(
            "More than one ready project; pass --project-id. Ready projects: "
            + ", ".join(f"{p['id']} ({p['name']})" for p in ready)
        )
    return ready[0]


def run_once(run_index, project_id, queries):
    started = datetime.now(timezone.utc).isoformat()
    t0 = time.time()
    records = []
    for strategy in ["dense", "sparse", "hybrid"]:
        for q in queries:
            _quality_records.clear()
            error = None
            try:
                r = eval_benchmark.evaluate_strategy(q["question"], project_id, strategy)
            except Exception as e:  # mirrors eval_benchmark.run_benchmark
                error = str(e)
                r = {
                    "quality_score": 0,
                    "is_sufficient": False,
                    "chunks_retrieved": 0,
                    "chunks_after_rerank": 0,
                    "latency_ms": 0,
                }
            judge = _quality_records[-1] if _quality_records else {
                "judge_reasoning": None,
                "judge_fallback": False,
                "judge_is_sufficient": None,
                "judge_quality_score": None,
            }
            records.append(
                {
                    "query_id": q["id"],
                    "question": q["question"],
                    "category": q["category"],
                    "strategy": STRATEGY_LABELS[strategy],
                    "quality_score": r["quality_score"],
                    "is_sufficient": r["is_sufficient"],
                    "judge_reasoning": judge["judge_reasoning"],
                    "judge_fallback": judge["judge_fallback"],
                    "error": error,
                    "chunks_retrieved": r.get("chunks_retrieved", 0),
                    "chunks_after_rerank": r.get("chunks_after_rerank", 0),
                    "top_rerank_scores": r.get("top_rerank_scores", []),
                    "latency_ms": r.get("latency_ms", 0),
                    "recorded_at": datetime.now(timezone.utc).isoformat(),
                }
            )
            print(
                f"  run {run_index} [{strategy}] {q['id']}: "
                f"score={r['quality_score']:.2f} sufficient={r['is_sufficient']} "
                f"fallback={judge['judge_fallback']} error={error}",
                flush=True,
            )
    wall = round(time.time() - t0, 1)
    return {
        "run_index": run_index,
        "started_at": started,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "wall_time_s": wall,
        "model": config.LLM_MODEL,
        "llm_temperature": config.LLM_TEMPERATURE,
        "temperature_note": (
            "config.LLM_TEMPERATURE set to 0 at runtime by run_reruns.py; "
            "the planner and the judge share this setting."
        ),
        "project_id": project_id,
        "records": records,
    }


def main():
    parser = argparse.ArgumentParser(description="Logged reruns of the 25-query benchmark")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--project-id", type=int, default=None)
    args = parser.parse_args()

    project = select_project(args.project_id)
    queries = load_queries()
    print(
        f"Project: {project['name']} (id={project['id']}, "
        f"files={project['total_files']}, chunks={project['total_chunks']})"
    )
    print(f"Model: {config.LLM_MODEL}; LLM temperature: {config.LLM_TEMPERATURE}")

    for i in range(1, args.runs + 1):
        run = run_once(i, project["id"], queries)
        out = os.path.join(RERUN_DIR, f"run_{i}.json")
        with open(out, "w") as f:
            json.dump(run, f, indent=2)
        print(f"Run {i} written to {out} (wall time {run['wall_time_s']}s)")


if __name__ == "__main__":
    main()
