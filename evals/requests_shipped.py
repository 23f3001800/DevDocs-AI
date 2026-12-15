"""Today's defaults on the Requests library: its source code and official PDF.

Nothing was tuned on this corpus, and it is not StackExchange data, so it is an
outside check on the choice of dense search. Labels are source files for code and
physical pages for the PDF (the same 25 questions as requests_remaining).

    git clone https://github.com/psf/requests && git -C requests checkout 3c7baaa05ab4
    python -m evals.requests_shipped code requests
    python -m evals.requests_shipped pdf
    python -m evals.requests_shipped pdf --chunk-size 600   # the previous default
"""

import argparse
import json
import os
from pathlib import Path

from evals import run_evals
from evals.requests_benchmark import QUESTIONS
from evals.requests_remaining import ANSWERS, PDF_PAGES

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "evals" / "results" / "requests-shipped.json"


def load_corpus(track: str, repository: Path | None) -> list[dict]:
    if track == "code":
        files = sorted((repository / "src" / "requests").glob("*.py"))
        if not files:
            raise ValueError(f"No Requests source files under {repository}")
        return [
            {"doc_id": f.name, "source_path": f.name, "text": f.read_text(), "file_type": "py"}
            for f in files
        ]
    from pypdf import PdfReader

    pages = PdfReader(ROOT / "output" / "pdf" / "requests-official.pdf").pages
    return [
        {"doc_id": f"page-{n}", "source_path": f"requests.pdf#page={n}", "text": text, "file_type": "pdf"}
        for n, page in enumerate(pages, start=1)
        if (text := page.extract_text() or "").strip()
    ]


def load_cases(track: str) -> list[dict]:
    cases = [
        {
            "case_id": f"REQ-{i + 1:02}",
            "question": question[0],
            "ground_truth_doc_ids": [question[1]] if question[1] else [],
            "ground_truth_answer": ANSWERS[i],
        }
        for i, question in enumerate(QUESTIONS)
    ]
    if track == "pdf":
        for case, pages in zip(cases, PDF_PAGES, strict=True):
            case["ground_truth_doc_ids"] = [f"page-{p}" for p in pages]
        cases[20]["question"] = "How do I enable HTTP Digest authentication in Requests?"
    return cases


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("track", choices=("code", "pdf"))
    parser.add_argument("repository", type=Path, nargs="?")
    parser.add_argument("--chunk-size", type=int, help="Text chunk size to compare (10%% overlap)")
    args = parser.parse_args()
    if args.track == "code" and not args.repository:
        parser.error("the code track needs a Requests checkout")

    key = args.track
    if args.chunk_size:
        os.environ["CHUNK_SIZE_TEXT"] = str(args.chunk_size)
        os.environ["CHUNK_OVERLAP_TEXT"] = str(args.chunk_size // 10)
        key += f"-chunk{args.chunk_size}"
    cases = load_cases(args.track)
    run_evals.build_isolated_index(load_corpus(args.track, args.repository), f"requests-{args.track}")
    configs = run_evals.build_configs()
    results = {name: run_evals.score_retrieval(r, cases, 5) for name, r in configs.items()}
    # Best relevance per question: would the weak-retrieval gate refuse any?
    shipped = configs[run_evals.SHIPPED]
    gate = {
        c["case_id"]: round(max(x["relevance"] for x in shipped.retrieve(c["question"], k=5)), 3)
        for c in cases
    }
    report = json.loads(OUT.read_text()) if OUT.exists() else {}
    report[key] = {"retrieval": results, "best_relevance": gate}
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(run_evals.markdown_table(results, 5))
    print("lowest best-relevance:", sorted(gate.items(), key=lambda kv: kv[1])[:5])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
