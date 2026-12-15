"""Independent Requests source and PDF benchmark. Questions stay outside README."""

import argparse
import hashlib
import json
from pathlib import Path
from xml.sax.saxutils import escape

from pypdf import PdfReader
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

from evals.golden_runner import pin_original_settings, run
from evals.run_ablation import InMemoryHybridRetriever

REVISION = "3c7baaa05ab4aa49cc819ce3a819d260de19c157"
# Manually assigned file-level evidence labels, independently of retrieval output.
QUESTIONS = [
    ("How does a Session merge request dictionaries with its defaults?", "sessions.py", "advanced.rst"),
    ("How can one omit a session-level dictionary key for a single call?", "sessions.py", "advanced.rst"),
    ("How are cookies carried across calls on one session?", "sessions.py", "advanced.rst"),
    ("How do I prepare a request while keeping session defaults?", "sessions.py", "advanced.rst"),
    ("How can a prepared request use environment certificate and proxy settings?", "sessions.py", "advanced.rst"),
    ("When can a streamed connection return to the pool?", "models.py", "advanced.rst"),
    ("How do I provide separate connection and read timeouts?", "adapters.py", "advanced.rst"),
    ("How do I configure automatic retries through an HTTP adapter?", "adapters.py", "advanced.rst"),
    ("How does mounting an adapter choose a URL prefix?", "sessions.py", "advanced.rst"),
    ("What does disabling TLS verification do?", "adapters.py", "advanced.rst"),
    ("How do I specify a client certificate and private key?", "adapters.py", "advanced.rst"),
    ("How do response hooks receive and replace a response?", "hooks.py", "advanced.rst"),
    ("How can a custom authentication implementation modify a prepared request?", "auth.py", "authentication.rst"),
    ("What happens when JSON decoding fails on an empty response?", "models.py", "quickstart.rst"),
    ("How can I raise an exception for an unsuccessful HTTP status?", "models.py", "quickstart.rst"),
    ("How do I send repeated values for a query parameter?", "models.py", "quickstart.rst"),
    ("How can a multipart upload include a filename and content type?", "models.py", "quickstart.rst"),
    ("How do I disable following redirects for a GET?", "sessions.py", "quickstart.rst"),
    ("How can I inspect the redirect history?", "sessions.py", "quickstart.rst"),
    ("What happens when a network connection cannot be established?", "adapters.py", "quickstart.rst"),
    ("How does Digest authentication retry a challenged request?", "auth.py", "authentication.rst"),
    ("How are proxy credentials supplied in a proxy URL?", "utils.py", "advanced.rst"),
    ("Why should streamed line iteration use a single iterator?", "models.py", "advanced.rst"),
    ("Which built-in setting automatically retries a request exactly every 17 seconds forever?", None, None),
    ("Which Requests function guarantees exactly-once delivery of payments?", None, None),
]


def main():
    pin_original_settings()
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("repository", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    source = args.repository / "src" / "requests"
    docs = args.repository / "docs" / "user"
    code_corpus = [(p.name, str(p.relative_to(args.repository)), p.read_text())
                   for p in sorted(source.glob("*.py"))]
    styles = getSampleStyleSheet()
    story = [Paragraph("Requests - HTTP Client Technical Reference", styles["Title"]),
             Paragraph(f"Source revision {REVISION}. Adapted from PSF Requests user documentation. "
                       "Apache License 2.0. https://github.com/psf/requests", styles["Normal"])]
    # Each source document begins on a new page. Page identity is recorded
    # during construction, then validated against extracted PDF text.
    from reportlab.platypus import PageBreak

    for name in ("quickstart.rst", "advanced.rst", "authentication.rst"):
        story.append(PageBreak())
        story.append(Paragraph(name, styles["Heading1"]))
        for paragraph in (docs / name).read_text().split("\n\n"):
            if paragraph.strip():
                story.append(Paragraph(escape(paragraph).replace("\n", "<br/>"), styles["BodyText"]))
                story.append(Spacer(1, 5))
    pdf = args.output / "requests-technical-reference.pdf"
    SimpleDocTemplate(str(pdf), title="Requests Technical Reference").build(story)
    pdf_corpus = []
    current = None
    for index, page in enumerate(PdfReader(pdf).pages):
        text = page.extract_text() or ""
        for name in ("quickstart.rst", "advanced.rst", "authentication.rst"):
            if text.startswith(name):
                current = name
        if current:
            pdf_corpus.append((current, f"requests-technical-reference.pdf#page={index + 1}", text))
    result_path = args.output / "results.json"
    results = json.loads(result_path.read_text()) if result_path.exists() else {}
    results.update(revision=REVISION, pdf_sha256=hashlib.sha256(pdf.read_bytes()).hexdigest())
    cases_by_track = {}
    for track, corpus, label_index in (("repository", code_corpus, 1), ("pdf", pdf_corpus, 2)):
        cases = [{"case_id": f"REQ-{i + 1:02}", "question": item[0],
                  "ground_truth_doc_ids": [item[label_index]] if item[label_index] else [],
                  "ground_truth_answer": "", "label_granularity": "source_file"}
                 for i, item in enumerate(QUESTIONS)]
        cases_by_track[track] = cases
        results.setdefault(track, {})
        for size, overlap in ((400, 0), (400, 80), (600, 60), (1200, 120)):
            retriever = InMemoryHybridRetriever(corpus, size, overlap, initial_k=20)
            for mode in ("dense", "bm25", "hybrid", "rerank"):
                retriever.mode = mode
                fingerprint = hashlib.sha256(json.dumps([c["content"] for c in retriever.chunks]).encode()).hexdigest()
                for count in (20, 25):
                    key = f"{count}/{mode}/{size}/{overlap}"
                    if key in results[track]:
                        continue
                    result = run(cases[:count], 5, True, False, retriever, include_case_results=True)
                    result.update(chunks=len(retriever.chunks), chunk_fingerprint=fingerprint)
                    results[track][key] = result
                    print(track, key, round(result["recall_at_k"], 4), flush=True)
                (args.output / "results.json").write_text(json.dumps(results, indent=2))
    (args.output / "questions.json").write_text(json.dumps(cases_by_track, indent=2))


if __name__ == "__main__":
    main()
