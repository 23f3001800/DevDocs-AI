"""Complete generation and candidate/context depth evaluation for Requests."""

import argparse
import json
import os
import tempfile
from pathlib import Path

from pypdf import PdfReader

from evals.golden_runner import pin_original_settings, run
from evals.requests_benchmark import QUESTIONS

# Physical PDF page numbers verified against the downloaded official reference.
PDF_PAGES = [[20], [20], [19], [21, 22], [22], [24], [36], [35], [34],
             [23], [23], [26], [27, 38], [12], [16, 19], [11], [15],
             [18], [18], [19], [37], [29], [28], [], []]

ANSWERS = [
    "Method-level dictionary values override session defaults and the dictionaries are merged.",
    "Set the method-level dictionary key to None to omit it.",
    "Session cookies persist across requests through the session cookie jar.",
    "Use Session.prepare_request to apply session settings to a Request.",
    "Call Session.merge_environment_settings and pass the resulting settings to Session.send.",
    "Consume all response data or call Response.close to release a streamed connection.",
    "Pass a timeout tuple containing connect timeout and read timeout.",
    "Configure urllib3 Retry through HTTPAdapter max_retries and mount the adapter.",
    "The session selects the adapter with the longest matching URL prefix.",
    "verify=False accepts certificates without verifying certificate validity or hostname and exposes man-in-the-middle risks.",
    "Pass cert as a tuple containing certificate path and private key path.",
    "Response hooks receive the response and keyword arguments and a returned value replaces the response.",
    "Subclass AuthBase and implement __call__ to modify and return the prepared request.",
    "Response.json raises requests.exceptions.JSONDecodeError for invalid JSON including an empty response.",
    "Call Response.raise_for_status to raise HTTPError for unsuccessful HTTP status codes.",
    "Pass a list as a params dictionary value to produce repeated query keys.",
    "Use a files dictionary value tuple containing filename, file object, and content type.",
    "Set allow_redirects=False when making the request.",
    "Response.history contains the responses followed during redirects in order.",
    "Requests raises ConnectionError for network connection failures.",
    "HTTPDigestAuth handles a 401 challenge and resends a prepared request with the Digest Authorization header.",
    "Include username and password in the proxy URL using scheme://user:password@host.",
    "iter_lines is not reentrant safe. Create one iterator and reuse it to avoid losing data.",
    "The documentation does not specify such a built-in infinite retry setting.",
    "Requests does not document an exactly-once payment delivery guarantee.",
]


def main():
    pin_original_settings()
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("repository", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--force", action="store_true", help="Recompute existing result keys")
    parser.add_argument("--case-id", action="append", help="Focus on selected cases")
    parser.add_argument("--depth-only", action="store_true")
    parser.add_argument("--results-file", default="official-results.json")
    args = parser.parse_args()
    if args.env_file:
        from dotenv import load_dotenv

        load_dotenv(args.env_file)
    os.environ["CHROMA_PATH"] = tempfile.mkdtemp(prefix="requests-benchmark-")
    from app.config import get_settings
    get_settings.cache_clear()
    from app.llm_providers import llm_manager

    if not args.retrieval_only and llm_manager.active_provider == "mock":
        raise RuntimeError("Real model credentials are required")
    source = args.repository / "src" / "requests"
    code = [(p.name, str(p.relative_to(args.repository)), p.read_text())
            for p in sorted(source.glob("*.py"))]
    if not code:
        raise ValueError(f"No Python source files found in {source}")
    pdf = []
    for index, page in enumerate(PdfReader(args.output / "requests-official.pdf").pages):
        text = page.extract_text() or ""
        pdf.append((f"page-{index + 1}", f"requests-official.pdf#page={index + 1}", text))
    (args.output / "requests-official.txt").write_text(
        "\n\n".join(f"PAGE {i + 1}\n{item[2]}" for i, item in enumerate(pdf)))
    path = args.output / args.results_file
    results = json.loads(path.read_text()) if path.exists() and not args.force else {}
    for track, corpus, label in (("repository", code, 1), ("pdf", pdf, 2)):
        cases = [{"case_id": f"REQ-{index + 1:02}", "question": item[0],
                  "ground_truth_doc_ids": [item[label]] if item[label] else [],
                  "ground_truth_answer": ANSWERS[index]}
                 for index, item in enumerate(QUESTIONS)]
        if track == "pdf":
            for index, case in enumerate(cases):
                case["ground_truth_doc_ids"] = [f"page-{page}" for page in PDF_PAGES[index]]
            cases[20]["question"] = "How do I enable HTTP Digest authentication in Requests?"
            cases[20]["ground_truth_answer"] = "Pass HTTPDigestAuth(username, password) as the auth argument."
        if args.case_id:
            cases = [case for case in cases if case["case_id"] in args.case_id]
        results.setdefault(track, {})
        from langchain_core.documents import Document

        from app.chunker import chunk_documents
        from app.hybrid_retriever import HybridRetriever
        from app.vectorstore import VectorStore
        from evals.golden_runner import (
            _BM25OnlyRetriever,
            _DenseOnlyRetriever,
            _HybridNoRerankRetriever,
        )

        get_settings().chroma_collection = f"requests-{track}"
        documents = [Document(page_content=body, metadata={
            "doc_id": doc_id, "file_path": source_path, "source": track,
            "file_type": "py" if track == "repository" else "pdf",
        }) for doc_id, source_path, body in corpus]
        chunks = chunk_documents(documents)
        stored = VectorStore().upsert(chunks)
        results[track]["database_chunks"] = stored
        strategies = {"dense": _DenseOnlyRetriever(), "bm25": _BM25OnlyRetriever(),
                      "hybrid": _HybridNoRerankRetriever(), "rerank": HybridRetriever()}
        for mode, retriever in strategies.items():
            if args.depth_only:
                continue
            retrieval_key = f"retrieval/{mode}"
            if retrieval_key not in results[track]:
                results[track][retrieval_key] = run(cases, 5, True, False, retriever, True)
                path.write_text(json.dumps(results, indent=2))
            key = f"generation/{mode}"
            if args.retrieval_only:
                continue
            if key in results[track]:
                continue
            results[track][key] = run(cases, 5, False, False, retriever, True)
            path.write_text(json.dumps(results, indent=2))
            print(track, key, results[track][key].get("keyword_coverage"), flush=True)
        retriever = strategies["rerank"]
        for depth, final_k in ((5, 3), (10, 5), (20, 5), (40, 5), (20, 8)):
            key = f"depth/{depth}/{final_k}"
            if key in results[track]:
                continue
            retriever.default_initial_k = depth
            results[track][key] = run(cases, final_k, True, False, retriever, True)
            path.write_text(json.dumps(results, indent=2))
            print(track, key, results[track][key]["recall_at_k"], flush=True)


if __name__ == "__main__":
    main()
