"""LangSmith tracing and request correlation.

One question is one trace:  ask_stream → retrieve → one LLM run per provider tried.

Privacy: `traceable` records every argument by default, which would include a
caller's own Gemini key (BYOK). Each traced function therefore names exactly
what it records. Questions and answers are sent; keys, session ids and the text
of users' documents are not.
"""

import logging
import os
from contextvars import ContextVar

log = logging.getLogger(__name__)

# Set per request by the middleware; "-" outside a request (startup, scripts).
request_id_var: ContextVar[str] = ContextVar("request_id", default="-")
conversation_id_var: ContextVar[str | None] = ContextVar("conversation_id", default=None)


class RequestIdFilter(logging.Filter):
    """Put the current request id on every log record."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_var.get()
        return True


def _setting(name: str) -> str:
    """LANGSMITH_* first, then the legacy LANGCHAIN_* name, as the SDK does."""
    return (os.getenv(f"LANGSMITH_{name}") or os.getenv(f"LANGCHAIN_{name}") or "").strip()


def tracing_configured() -> bool:
    """True when tracing is switched on and usable; explains itself when not."""
    if (_setting("TRACING_V2") or _setting("TRACING")).lower() != "true":
        return False
    if not _setting("API_KEY"):
        log.warning("Tracing is on but LANGSMITH_API_KEY is empty, so nothing will be traced.")
        return False
    if _setting("AGENT_ID") and (_setting("PROJECT") or _setting("SESSION")):
        # The SDK drops every run when both destinations are set.
        log.warning(
            "LANGSMITH_AGENT_ID and a LANGSMITH/LANGCHAIN project are both set. "
            "Remove the project, or nothing will be traced."
        )
        return False
    return True


def _noop_traceable(*args, **kwargs):
    return lambda fn: fn


# Decided once at import: when off, functions are not wrapped and cost nothing.
if tracing_configured():
    from langsmith import get_current_run_tree, traceable
else:
    traceable = _noop_traceable

    def get_current_run_tree():
        return None


def trace_metadata() -> dict:
    """Links a trace to its log lines, and groups a conversation into a thread."""
    metadata = {"request_id": request_id_var.get()}
    if conversation_id := conversation_id_var.get():
        metadata["thread_id"] = conversation_id
    return metadata


def tag_run(**metadata) -> None:
    """Add request/conversation ids (and any extras) to the current run."""
    if run := get_current_run_tree():
        run.add_metadata({**trace_metadata(), **metadata})


def record_usage(input_tokens: int | None, output_tokens: int | None) -> None:
    """Report token counts on the current LLM run; LangSmith derives the cost."""
    run = get_current_run_tree()
    if run and input_tokens is not None:
        output_tokens = output_tokens or 0
        run.set(
            usage_metadata={
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens,
            }
        )


# ── What each run records ────────────────────────────────────


def question_inputs(inputs: dict) -> dict:
    return {"question": inputs.get("question"), "k": inputs.get("k")}


def retrieval_inputs(inputs: dict) -> dict:
    return {"query": inputs.get("question"), "k": inputs.get("k")}


def retrieval_outputs(chunks) -> dict:
    """Which files matched and how well, without the document text."""
    return {
        "documents": [
            {
                "type": "Document",
                "page_content": f"[text not sent: {len(c['content'])} characters]",
                "metadata": {
                    "file_path": c["metadata"].get("file_path", "unknown"),
                    "relevance": c.get("relevance"),
                },
            }
            for c in chunks or []
        ]
    }


def llm_inputs(inputs: dict) -> dict:
    """The prompt holds users' document text, so only its size is recorded."""
    return {
        "messages": [
            {"role": "system", "content": inputs.get("system")},
            {
                "role": "user",
                "content": f"[prompt not sent: {len(inputs.get('user_message') or '')} characters]",
            },
        ],
        "max_tokens": inputs.get("max_tokens"),
    }


def answer_outputs(events: list) -> dict:
    """Collapse the event stream into what the user saw."""
    out: dict = {"answer": "".join(data for kind, data in events if kind == "token")}
    out.update({kind: data for kind, data in events if kind in ("sources", "metrics")})
    return out


def joined_text(tokens: list) -> dict:
    return {"role": "assistant", "content": "".join(tokens)}
