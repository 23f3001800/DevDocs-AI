"""Citation metrics from the saved end-to-end answers. Makes no LLM calls.

    python -m evals.citations      # writes evals/results/citations.json

The app lists every document it retrieved as a source (`app.chain.ask_stream`),
so the cited sources of a saved answer are its unique `retrieved_doc_ids`.
Whether an answer is a refusal comes from the saved judge verdict in e2e.json.
"""

import json
from pathlib import Path
from statistics import fmean

from evals.metrics import calculate_citation_coverage

RESULTS = Path(__file__).resolve().parent / "results"
CONFIGS = {"Hybrid + reranker": "before", "Dense only": "after"}


def citation_scores(rows: list[dict], relevant: dict[str, set[str]], refused: set[str]) -> dict:
    """Score answerable questions; `relevant` maps question id to its labelled documents."""
    cited = {r["id"]: set(r["retrieved_doc_ids"]) for r in rows}
    answered = [r for r in rows if r["id"] not in refused]
    hits = {i: docs & relevant[i] for i, docs in cited.items()}
    return {
        "questions": len(rows),
        "answered": len(answered),
        "refused": len(rows) - len(answered),
        "citation_coverage": fmean(
            calculate_citation_coverage(r["answer"], list(cited[r["id"]]), has_answer=True)
            for r in answered
        ),
        "right_source_cited": fmean(bool(h) for h in hits.values()),
        "citation_precision": fmean(len(hits[i]) / len(d) if d else 0.0 for i, d in cited.items()),
        # Best precision possible when few documents are labelled but several are listed.
        "citation_precision_ceiling": fmean(
            min(len(relevant[i]), len(d)) / len(d) if d else 0.0 for i, d in cited.items()
        ),
        "sources_per_answer": fmean(len(d) for d in cited.values()),
        "refusals_listing_sources": sum(bool(cited[i]) for i in cited if i in refused),
    }


def main() -> None:
    from evals import corpora

    relevant = {f"soqa:{q}": docs for q, docs in corpora.load("soqa-test").qrels.items()}
    judged = json.loads((RESULTS / "e2e.json").read_text())["slices"]["soqa"]
    report = {}
    for label, name in CONFIGS.items():
        rows = json.loads((RESULTS / f"e2e-answers-{name}-soqa.json").read_text())
        refused = {c["id"] for c in judged[name]["per_case"] if c["declined"]}
        report[label] = citation_scores(rows, relevant, refused)
        print(label, report[label])
    (RESULTS / "citations.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
