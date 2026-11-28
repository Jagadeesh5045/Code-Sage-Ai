"""Generation-only baseline for the 25-query benchmark.

The baseline condition in the paper: the same generation model used by the
system (GPT-4o, openai/gpt-4o-2024-08-06, temperature 0.3, as configured in
config.py) answers each benchmark question with NO retrieval and NO code
context, exactly as a general-purpose chat model would when asked about a
codebase it has never seen. The answers are then checked for
project-specific evidence, as defined in the paper: an answer contains
project-specific evidence when it asserts at least one fact specific to the
ingested codebase, such as a named function, a constant and its value, a
file, or a behaviour of the code, that can be checked against the source.
Generic framework knowledge, requests to see the code, and boilerplate do
not count.

Provenance, stated honestly: no baseline script was part of the original
dissertation code release, and none was found in the repository when this
file was prepared. This script was written in November 2026, for the
paper's public release, to make the baseline condition reproducible. It
implements the condition described above using the repository's own LLM
client (core.openrouter.chat_completion) and configuration; it is not the
code that produced the dissertation's original baseline answers.

Evidence screening: the dissertation's baseline answers were scored by
inspection against the definition above. This script automates a screening
proxy only: it collects the ingested project's identifiers (chunk names
and file stems from the project database) and flags any answer that
mentions at least one of them. A flag means "inspect this answer against
the paper's definition"; it is not by itself a finding of project-specific
evidence, because mentioning a name is not the same as asserting a
checkable fact about it. Unflagged answers contain no codebase identifier
at all and therefore cannot contain project-specific evidence.

Usage:
    python benchmark/generation_only_baseline.py --project-id 1
    python benchmark/generation_only_baseline.py --project-id 1 \
        --queries benchmark/queries_25.json --export baseline_answers.json

Requires a configured OpenRouter API key (config.py / environment), like
the rest of the system. Each run makes one LLM call per query.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from core.database import get_chunks_for_project, get_project
from core.openrouter import chat_completion

DEFAULT_QUERIES_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    "queries_25.json")

PROMPT_TEMPLATE = (
    "You are answering questions about a specific software codebase. "
    "Answer the following question about the codebase as accurately as "
    "you can.\n\nQuestion: {question}"
)


def load_questions(path):
    with open(path) as f:
        raw = json.load(f)
    return [item["question"] if isinstance(item, dict) else item
            for item in raw]


def project_identifiers(project_id):
    """Identifiers that would count as codebase-specific if asserted."""
    identifiers = set()
    for chunk in get_chunks_for_project(project_id):
        name = chunk["name"] if "name" in chunk.keys() else None
        if name:
            identifiers.add(name)
        file_path = chunk["file_path"] if "file_path" in chunk.keys() else None
        if file_path:
            identifiers.add(os.path.basename(file_path))
            identifiers.add(os.path.splitext(os.path.basename(file_path))[0])
    return {i for i in identifiers if len(i) >= 3}


def screen_for_evidence(answer, identifiers):
    """Flag identifiers mentioned in the answer (screening proxy only)."""
    return sorted(i for i in identifiers if i in answer)


def main():
    parser = argparse.ArgumentParser(
        description="Generation-only baseline (no retrieval) for the benchmark")
    parser.add_argument("--project-id", type=int, required=True,
                        help="Ingested project the questions are about")
    parser.add_argument("--queries", type=str, default=DEFAULT_QUERIES_PATH,
                        help="JSON file with benchmark questions")
    parser.add_argument("--export", type=str,
                        help="Export answers and screening flags to JSON")
    args = parser.parse_args()

    project = get_project(args.project_id)
    if not project:
        print(f"Project {args.project_id} not found.")
        sys.exit(1)

    questions = load_questions(args.queries)
    identifiers = project_identifiers(args.project_id)
    print(f"Project: {project['name']} (id={args.project_id}); "
          f"{len(identifiers)} identifiers for evidence screening")
    print(f"Model: {config.LLM_MODEL}, temperature {config.LLM_TEMPERATURE}, "
          f"no retrieval\n")

    results = []
    flagged = 0
    for i, q in enumerate(questions):
        print(f"  [{i + 1}/{len(questions)}] {q[:60]}...", end=" ", flush=True)
        resp = chat_completion([{
            "role": "user",
            "content": PROMPT_TEMPLATE.format(question=q),
        }])
        answer = resp.get("content", "")
        hits = [] if resp.get("error") else screen_for_evidence(answer, identifiers)
        if hits:
            flagged += 1
        print(f"error={bool(resp.get('error'))}  identifiers mentioned: "
              f"{len(hits)}")
        results.append({
            "question": q,
            "answer": answer,
            "error": bool(resp.get("error")),
            "identifiers_mentioned": hits,
            "screening_flag": bool(hits),
        })

    print(f"\nAnswers mentioning at least one codebase identifier "
          f"(screening proxy, inspect before scoring): "
          f"{flagged} of {len(questions)}")

    if args.export:
        with open(args.export, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Answers exported to {args.export}")


if __name__ == "__main__":
    main()
