"""Logged reruns of the 25-query benchmark with the fixed reranker.

Seventh-pass companion to run_reruns.py. The first logged reruns
(run_1.json to run_3.json) used the released cross-encoder score mapping,
which clamped raw logits into a 1 to 10 range in a way that tied most
chunks at exactly 1.0 and left them in retrieval order. The reranker was
fixed (sigmoid mapping, commit 63766419d5886fa6018a912239b9792f42f322fd)
and this runner repeats the same three logged runs against the same
ingested project, at the same runtime temperature of 0, with the same
judge capture as run_reruns.py, plus one addition: a pass-through wrapper
around eval_benchmark.rerank records the rerank scores of the final
context chunks (the chunks the reranker returns, in order) for every
evaluation, so the score distribution the generation step actually saw
is preserved.

Outputs (in this directory):
    fixed_run_1.json, fixed_run_2.json, fixed_run_3.json

Prerequisites and usage are the same as run_reruns.py.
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

# Temperature override (shared planner and judge setting), as in
# run_reruns.py: both run at temperature 0 in these reruns.
config.LLM_TEMPERATURE = 0

import eval_benchmark
from core.database import get_all_projects, get_project

FALLBACK_REASONING_PREFIX = "Heuristic evaluation based on similarity scores"
RERANKER_FIX_COMMIT = "63766419d5886fa6018a912239b9792f42f322fd"

# Records captured by the wrappers, in call order.
_quality_records = []
_original_check_quality = eval_benchmark.check_quality
_rerank_records = []
_original_rerank = eval_benchmark.rerank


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


def _chunk_label(chunk):
    name = chunk.get("name") or chunk.get("metadata", {}).get("name", "")
    fpath = chunk.get("file_path") or chunk.get("metadata", {}).get("file_path", "")
    return {"name": name, "file_path": fpath}


def _recording_rerank(query, chunks, top_k=5):
    result = _original_rerank(query, chunks, top_k=top_k)
    _rerank_records.append(
        [
            dict(_chunk_label(c), rerank_score=c.get("rerank_score"))
            for c in result
        ]
    )
    return result


eval_benchmark.check_quality = _recording_check_quality
eval_benchmark.rerank = _recording_rerank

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
            _rerank_records.clear()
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
            context = _rerank_records[-1] if _rerank_records else []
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
                    "context_rerank_scores": [c["rerank_score"] for c in context],
                    "context_chunks": context,
                    "top_rerank_scores": r.get("top_rerank_scores", []),
                    "latency_ms": r.get("latency_ms", 0),
                    "recorded_at": datetime.now(timezone.utc).isoformat(),
                }
            )
            print(
                f"  fixed run {run_index} [{strategy}] {q['id']}: "
                f"score={r['quality_score']:.2f} sufficient={r['is_sufficient']} "
                f"fallback={judge['judge_fallback']} error={error}",
                flush=True,
            )
    wall = round(time.time() - t0, 1)
    return {
        "run_index": run_index,
        "run_set": "fixed_reranker",
        "started_at": started,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "wall_time_s": wall,
        "model": config.LLM_MODEL,
        "llm_temperature": config.LLM_TEMPERATURE,
        "temperature_note": (
            "config.LLM_TEMPERATURE set to 0 at runtime by run_fixed_reruns.py; "
            "the planner and the judge share this setting."
        ),
        "reranker_note": (
            "Cross-encoder scores mapped with the fixed sigmoid mapping "
            "rerank_score = 1 + 9 / (1 + exp(-raw logit)), commit "
            + RERANKER_FIX_COMMIT
            + ". The earlier clamped mapping was used for run_1.json to "
            "run_3.json and for the dissertation run."
        ),
        "reranker_fix_commit": RERANKER_FIX_COMMIT,
        "project_id": project_id,
        "records": records,
    }


def main():
    parser = argparse.ArgumentParser(description="Logged reruns with the fixed reranker")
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
        out = os.path.join(RERUN_DIR, f"fixed_run_{i}.json")
        with open(out, "w") as f:
            json.dump(run, f, indent=2)
        print(f"Fixed run {i} written to {out} (wall time {run['wall_time_s']}s)")


if __name__ == "__main__":
    main()
