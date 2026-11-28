# Logged reruns of the 25-query benchmark

This directory holds the reproduction package for the retrieval benchmark
reported in the Code Sage AI paper: a runner that repeats the dissertation
benchmark (25 queries, three strategies) with the full logging the original
run did not preserve, and a summariser for its output.

## Status

Executed on 28 November 2026: three runs completed and their full records
are in this directory (run_1.json, run_2.json, run_3.json). The runner was
first verified to fail fast with a clear message when no API key is present;
the runs then used an OpenRouter API key read from the environment (see
below; the key was never written to any file).

Execution record for the released runs:

- Corpus: this repository, ingested as project 1 with the system's own
  directory ingestion: 65 files, 434 chunks. The dissertation run used the
  author's working tree (203 files, 960 chunks), which was never released
  in full, so the reruns reproduce the benchmark on the released system
  rather than on the original corpus.
- Environment: Python 3.12 venv; torch 2.15.0+cpu (the CPU wheel from the
  PyTorch CPU index; requirements.txt asks for torch>=2.0.0, and the full
  CUDA wheel download stalled in the sandbox, so the CPU build was used),
  with the remaining requirements installed at the versions the >=
  constraints resolved to on that date (among them sentence-transformers
  6.3.0 and chromadb 1.5.9, both newer than the dissertation-era stack).
- Model and temperature: openai/gpt-4o-2024-08-06; the shared planner and
  judge temperature set to 0 at runtime by the runner (the original run
  used the system default of 0.3).
- Outcome: 225 evaluations (450 model calls), no harness exceptions and no
  judge fallback scores. Across-run mean quality: dense 0.343 (per-run
  range 0.340 to 0.344), BM25 0.341 (0.336 to 0.344), hybrid 0.317 (0.312
  to 0.328). The dissertation means were 0.300, 0.228 and 0.280 in the
  same dense, BM25, hybrid orderings used in the paper; the reruns do not
  reproduce that ordering in full, as reported in the paper's Section 5.1.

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
   the ingested project held 203 files and 960 chunks; the released
   repository ingests to 65 files and 434 chunks (see the execution record
   above). Note the project id from whichever corpus you ingest.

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

## Fixed-reranker runs and the full-preview run (28 November 2026)

Two further run sets were executed on 28 November 2026, on the same corpus
(project 1, 65 files, 434 chunks), at temperature 0, with the same runner
logging as the set above.

- Fixed-reranker set (fixed_run_1.json, fixed_run_2.json, fixed_run_3.json;
  runner run_fixed_reruns.py; analysis analyze_fixed_runs.py). Identical to
  the set above except that the cross-encoder reranker's score mapping is
  the fixed sigmoid mapping, 1 + 9/(1 + exp(-raw)), instead of the released
  clamp of raw x 10 into the range 1 to 10, which tied every chunk with a
  logit at or below 0.1 at exactly 1.0. Across-run mean quality: dense
  0.396, BM25 0.395, hybrid 0.383. No harness exceptions and no judge
  fallback scores in 225 evaluations. This is the headline set in the
  paper's Section 5.1; the clamped set above is reported there as a control
  isolating the reranker change.
- Full-preview run (fullpreview_run_1.json; runner
  run_fullpreview_rerun.py; analysis analyze_fullpreview.py). A single run
  identical to the fixed-reranker set except that the judge was shown the
  full text of each of the top 5 chunks instead of the first 300
  characters. The runner achieves this at runtime only, by replacing the
  single [:300] slice in the source of agent.self_correction.check_quality
  and executing the variant in that module's namespace; no committed system
  file is modified, and each record carries judge_preview_chars, the total
  chunk characters the judge was shown. Against the fixed three-run means,
  52 of 75 scores rose, none fell, and the mean shift was +0.202 (dense
  0.588, hybrid 0.604, BM25 0.588). Q2 and Q14 scored 0.9 under all three
  strategies. Median judge preview was 4,666 characters per evaluation,
  against the 1,500-character cap of the headline runs. Since that run,
  the [:300] slice has been removed from agent/self_correction.py itself,
  so the released check_quality now shows the judge the full content of
  each of the first 5 chunks.
