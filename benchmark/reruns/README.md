# Logged reruns of the 25-query benchmark

This directory holds the reproduction package for the retrieval benchmark
reported in the Code Sage AI paper: a runner that repeats the dissertation
benchmark (25 queries, three strategies) with the full logging the original
run did not preserve, and a summariser for its output.

## Status

The runner is prepared and verified to fail fast with a clear message when
no API key is present. An actual rerun requires an OpenRouter API key, which
is read from the environment (see below). Run outputs (run_1.json,
run_2.json, run_3.json) will appear in this directory once the runs execute.

## Prerequisites

1. Python environment with the system dependencies installed:

       python3 -m venv .venv
       .venv/bin/pip install -r requirements.txt

2. An OpenRouter API key in the environment. config.py reads
   OPENROUTER_API_KEY via os.getenv; there is no default. Never commit a key.

       export OPENROUTER_API_KEY=<your key>

3. The Code Sage codebase ingested as a project with status "ready":
   initialise the database with `python init_db.py`, start the app
   (`python app.py`), and create a project from this repository (GitHub
   source or a zip of the repo) on the ingest page. In the dissertation run
   the ingested project held 203 files and 960 chunks; check the project's
   file and chunk counts match before benchmarking, and note the project id.

## What the runner changes, and what it does not

- Temperature: the system has one shared LLM temperature,
  config.LLM_TEMPERATURE, used by the query planner and the quality judge.
  The runner sets it to 0 at runtime (an attribute assignment in the runner
  only; no system file is modified) and records this in every output file.
- Logging: the runner wraps eval_benchmark.check_quality with a
  pass-through recorder so each record keeps the judge's reasoning text and
  a flag for judge fallback events (the similarity-average score
  check_quality returns when the judge call errors). Harness exceptions are
  recorded per query with their message, mirroring eval_benchmark's own
  behaviour of scoring them 0.
- Evaluation logic, prompts, retrieval, reranking and scoring are untouched:
  the runner calls eval_benchmark.evaluate_strategy exactly as
  eval_benchmark.run_benchmark does.

## Running

    .venv/bin/python benchmark/reruns/run_reruns.py --runs 3 [--project-id ID]

Each run writes run_<i>.json with run metadata (model identifier,
temperature, timestamps, wall time) and one record per query and strategy:
quality score, is_sufficient, judge reasoning, fallback flag, error,
chunk counts and latency.

## Summarising

    .venv/bin/python benchmark/reruns/summarize_reruns.py

Prints per-run and across-run means, failure counts at exactly 0.0 and below
0.3, sufficiency counts from the preserved booleans, and error and fallback
counts, for comparison with the dissertation figures in
benchmark/results_dissertation_run.csv.
