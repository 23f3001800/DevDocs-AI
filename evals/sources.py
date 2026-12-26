"""The evaluation corpus: what the "main" user ingests, and what a second user
ingests, all through the app's own API (/ingest and /ingest/upload).

Public sources are fetched at run time, not committed. The repository has no
pinned commit, because /ingest clones the default branch the way a user's
would; evals/run.py records the commit it got.
"""

from pathlib import Path

FIXTURES = Path(__file__).parent / "fixtures"

GITHUB = ["https://github.com/fastapi/fastapi"]

PDFS = [
    "https://www.rfc-editor.org/rfc/rfc9110.pdf",  # HTTP Semantics
    "https://www.rfc-editor.org/rfc/rfc9111.pdf",  # HTTP Caching
    "https://www.rfc-editor.org/rfc/rfc9457.pdf",  # Problem Details for HTTP APIs
]

WEB_PAGES = [
    "https://docs.python.org/3/library/asyncio-task.html",
    "https://docs.python.org/3/library/sqlite3.html",
    "https://docs.python.org/3/howto/logging.html",
    "https://peps.python.org/pep-0008/",
    "https://12factor.net/config",
    "https://pydantic.dev/docs/validation/latest/concepts/validators/",
]

# Uploaded as PDFs by the main user.
MAIN_UPLOADS = [
    FIXTURES / "orion_runbook_v1.pdf",
    FIXTURES / "orion_runbook_v2.pdf",
    FIXTURES / "orion_release_notes_2_3.pdf",
]

# Uploaded by a second user only. The main user must never see it.
OTHER_UPLOADS = [FIXTURES / "kestrel_private_plan.pdf"]


def main_sources(include_repo: bool = True) -> list[str]:
    return (GITHUB if include_repo else []) + PDFS + WEB_PAGES
