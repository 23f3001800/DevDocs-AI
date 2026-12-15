"""Extract the evaluation corpus — and ONLY the corpus — from the fixture PDF.

WHY this exists: `data/devdocs_ragas_eval_test_cases.pdf` holds two things —
the 13 evidence documents (section 3) *and* the answer key (sections 4–6:
verbatim questions, expected doc IDs, reference answers). Ingesting the whole
PDF puts the answer key in the index, so a question retrieves its own answer
row. That is test-set leakage, and it inflated every earlier number.

This script slices out section 3, splits it into one record per doc_id, and
writes `data/eval_corpus.json`. The evaluator indexes that file and nothing
else. The JSON is committed so reviewers can read exactly what was indexed.

    python -m scripts.build_eval_corpus
"""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "data" / "devdocs_ragas_eval_test_cases.pdf"
OUT = ROOT / "data" / "eval_corpus.json"

_START = "3. Mini Technical Corpus"
_END = "4. Test Matrix"
_HEADER = re.compile(r"^(doc_[a-z]+_\d{2}) (docs/\S+\.md)$")
_NOISE = re.compile(r"^(Page \d+|•\s*)$")


def extract(pdf_path: Path = PDF) -> list[dict]:
    from pypdf import PdfReader

    text = "\n".join(page.extract_text() for page in PdfReader(str(pdf_path)).pages)
    start, end = text.index(_START), text.index(_END)
    section = text[start + len(_START) : end]

    docs: list[dict] = []
    for raw in section.splitlines():
        line = raw.replace("•", "").strip()
        if not line or _NOISE.match(line):
            continue
        header = _HEADER.match(line)
        if header:
            docs.append({"doc_id": header[1], "source_path": header[2], "title": "", "lines": []})
        elif docs and not docs[-1]["title"]:
            docs[-1]["title"] = line
        elif docs:
            docs[-1]["lines"].append(line)

    corpus = []
    for doc in docs:
        # Re-join PDF line wraps; a line ending in a full stop closes a bullet.
        paragraphs, current = [], []
        for line in doc["lines"]:
            current.append(line)
            if line.endswith((".", ":")):
                paragraphs.append(" ".join(current))
                current = []
        if current:
            paragraphs.append(" ".join(current))
        corpus.append(
            {
                "doc_id": doc["doc_id"],
                "source_path": doc["source_path"],
                "title": doc["title"],
                "text": f"# {doc['title']}\n\n" + "\n\n".join(paragraphs),
            }
        )
    return corpus


def main() -> None:
    corpus = extract()
    if len(corpus) != 13:
        raise SystemExit(f"Expected 13 corpus documents, parsed {len(corpus)}")
    OUT.write_text(json.dumps(corpus, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {len(corpus)} documents to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
