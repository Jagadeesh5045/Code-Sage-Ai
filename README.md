# Code Sage AI: Agentic RAG Code Assistant

An agentic retrieval-augmented generation (RAG) system that answers questions over codebases with **checkable citations**, built as an MSc Artificial Intelligence dissertation project at Aston University.

Instead of trusting an LLM's memory of your code, Code Sage AI ingests a repository, builds a hybrid retrieval index over it, and reasons over the results with a multi-step agent. Every claim in an answer is traced back to exact file paths and line numbers, and a hallucination guard verifies groundedness before responding.

![Python](https://img.shields.io/badge/Python-3.10-blue)
![Flask](https://img.shields.io/badge/Flask-2.3-green)
![LangGraph](https://img.shields.io/badge/LangGraph-agent_orchestration-orange)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

## What it does

- **Ingest** any codebase (upload a zip or pick a seeded test project): Tree-sitter parses source files into AST-aware chunks across 13 languages
- **Ask questions** in natural language via a chat UI, e.g. *"Where is authentication handled and how does the token flow work?"*
- **Get grounded answers** with inline citations pointing to the exact files and lines the answer came from
- **Explore** via a dashboard: projects, query history, agent execution traces, ingestion logs and analytics
- **Evaluate** retrieval quality with a built-in 25-query benchmark across 7 categories

## Architecture

Five components work as one unified pipeline:

| Component | What it does |
|---|---|
| **Tree-sitter parsing engine** | AST decomposition of source files across 13 languages into semantically meaningful chunks |
| **Agent orchestration layer** | 13-state LangGraph state graph: query planning, retrieval, self-correction and multi-hop reasoning (`agent/`) |
| **Hybrid retrieval** | Dense vector search (ChromaDB, `all-MiniLM-L6-v2`) + BM25 sparse matching + cross-encoder re-ranking (`ms-marco-MiniLM-L-6-v2`), with fine-tuning scripts in `scripts/` |
| **Citation engine** | Traces every claim in a generated answer to exact file paths and line numbers |
| **Hallucination guard** | Checks groundedness of the draft answer; triggers self-correction retries when evidence is thin |

```
User question
    → Query planner (decompose / reformulate)
    → Hybrid retrieval (dense + BM25 → cross-encoder re-rank, top-k)
    → Citation-aware generation (OpenRouter LLM)
    → Hallucination guard (groundedness check)
    → Self-correction loop (up to 3 retries) → Final answer + citations
```

## Evaluation highlights

The evaluation is written up in the preprint *"What Mean Scores Hide: Cutoffs, Rubrics and Citation Checkers in Evaluating a Code RAG Assistant"* (Jagadeeswara Rao Padala, 2026). Its headline findings, all reproducible from the logs in `benchmark/reruns/`:

- **The three retrieval strategies cannot be told apart on this benchmark.** In three fully logged runs on the released repository with a working reranker, mean LLM-judged quality was 0.396 (dense), 0.395 (BM25) and 0.383 (hybrid): within 0.013 of each other, with exact McNemar tests at p = 1.000 at both failure cutoffs and overlapping confidence intervals. Failure counts at stated cutoffs belong in the headline table next to the mean, because which summary a report leads with can name a different winner.
- **A silent reranker bug had been manufacturing a ranking.** The originally released score mapping clamped cross-encoder logits so that most chunks tied at exactly 1.0 and were never reordered. Fixing it (a sigmoid mapping onto the same 1 to 10 scale) raised every strategy's mean by 0.053 to 0.066 and roughly halved complete failures. The clamped runs are kept in `benchmark/reruns/` as the control that isolates the fix.
- **The judge's truncated preview caps the scores it gives.** The judge scores from the first 300 characters of each top-5 chunk. In a full-preview ablation run, identical retrieved context scored with the full chunk text, 52 of 75 scores rose, none fell, and the mean rose by 0.202; two queries whose judge reasoning had blamed incomplete chunks rose to 0.9 under every strategy.
- **The dissertation run is reported as secondary evidence.** It used the author's larger working tree, a different temperature and the clamped reranker, so its sharper ranking (dense led on mean quality; hybrid had the fewest exact-zero failures, all of them scores of 0.2 inside the rubric's "completely irrelevant" band) cannot be attributed to any one of those differences. Its per-query scores are in `benchmark/results_dissertation_run.csv`. A generation-only baseline in that evaluation answered no query with project-specific evidence.
- **Like-for-like vs ChatGPT** on an unseen repository with both systems holding the same source: both answered every question correctly, differing in whether answers carried checkable file-and-line citations

## Running the 25-query benchmark

The paper's headline runs were made against an ingestion of the released repository itself (65 files, 434 chunks); the earlier dissertation run used the author's working tree (203 files, 960 chunks). Neither used the seeded projects in `test_data/`, which are for development and demonstration. To run the same 25 questions against an ingested project:

```bash
# Ingest the target project first (via the web UI or seed scripts), then:
python eval_benchmark.py --project-id <id> --queries benchmark/queries_25.json
```

`benchmark/` also contains:

- `queries_25.json`: the 25 questions and their categories.
- `results_dissertation_run.csv`: the per-query judged quality scores from the dissertation run (single run per query, GPT-4o at temperature 0.3), transcribed from the dissertation's Table 7.2.
- `stats.py`: reproduces the paper's statistics from that CSV (means, bootstrap confidence intervals with seed 20261128, failure counts at each cutoff, exact McNemar tests). Run it with `python benchmark/stats.py`; it needs no third-party packages.
- `generation_only_baseline.py`: the generation-only baseline condition (same model, no retrieval), prepared for this release; see the header of that file for its provenance and for the evidence-screening method.
- `reruns/`: the fully logged reruns behind the paper's headline results: three runs with the clamped reranker, three with the fixed reranker, and one full-preview ablation run, with the runners, analysis scripts and a README describing each set.

## Project structure

```
├── app.py                 # Flask application (dashboard, chat, ingest, evaluation pages)
├── config.py              # All configuration via environment variables
├── core/
│   ├── code_parser.py     # Tree-sitter AST parsing & chunking
│   ├── doc_parser.py      # Markdown/text/PDF parsing
│   ├── embedder.py        # Embedding generation (sentence-transformers)
│   ├── vector_store.py    # ChromaDB / numpy vector store backends
│   ├── bm25_search.py     # Sparse retrieval
│   ├── reranker.py        # Cross-encoder re-ranking
│   ├── citation_engine.py # Claim → file:line attribution
│   ├── hallucination_guard.py
│   ├── openrouter.py      # LLM client
│   └── database.py        # SQLite persistence (projects, queries, traces)
├── agent/                 # LangGraph orchestration
│   ├── states.py          # 13-state agent state definition
│   ├── graph_engine.py    # State graph construction
│   ├── query_planner.py
│   ├── retrieval_agent.py
│   ├── self_correction.py
│   └── orchestrator.py
├── scripts/
│   ├── finetune_embeddings.py
│   └── train_reranker.py
├── templates/ & static/   # Web UI
├── test_data/             # 10 seeded sample projects for demos and development
├── benchmark/             # 25-query set, dissertation results, stats, baseline, logged reruns
├── eval_benchmark.py      # Retrieval benchmark harness
├── init_db.py / seed_test_data.py
├── Dockerfile / docker-compose.yml
└── requirements.txt
```

## Quickstart

```bash
# 1. Clone and set up
git clone https://github.com/Jagadeesh5045/Code-Sage-Ai.git
cd Code-Sage-Ai
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Configure (at minimum, an OpenRouter key for generation)
cp .env.example .env
# edit .env -> OPENROUTER_API_KEY=...

# 3. Seed demo data and run
python seed_test_data.py
python app.py
# open http://localhost:5000
```

Or with Docker:

```bash
cp .env.example .env   # fill in OPENROUTER_API_KEY
docker compose up --build
```

## Tech stack

Python · Flask · LangGraph · Tree-sitter · ChromaDB · sentence-transformers · rank-bm25 · cross-encoders · SQLite · OpenRouter · Docker

## Background

Developed as the dissertation project for the MSc in Artificial Intelligence at Aston University (2026):
*"Gen AI Adoption in Programming Courses: An AI-Powered Code Assistant Using Agentic Retrieval-Augmented Generation."*

## License

MIT (see [LICENSE](LICENSE)).
