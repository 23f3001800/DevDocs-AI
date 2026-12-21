"""What a LangSmith trace contains, checked against a local fake server.

Tracing is decided at import time, so each case runs in a fresh process. Nothing
leaves the machine: the endpoint is 127.0.0.1 and the LLM is a fake.
"""

import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SECRET_KEY = "byok-secret-key"
SECRET_TEXT = "confidential document text"

SCRIPT = f'''
import asyncio
from types import SimpleNamespace
from app import chain, llm_providers, tracing

class Broken:
    name, model = "gemini", "gemini-2.5-flash"
    async def stream(self, *args):
        raise RuntimeError("overloaded")
        yield

class Works:
    name, model = "openrouter", "gpt-4o-mini"
    async def stream(self, *args):
        yield "Hello "
        yield "world"
        tracing.record_usage(11, 2)

class Retriever:
    def retrieve(self, *args, **kwargs):
        return [{{"id": "1", "content": "{SECRET_TEXT}", "relevance": 0.9,
                 "metadata": {{"file_path": "guide.md"}}}}]

chain.get_retriever = lambda: Retriever()
llm_providers.llm_manager.providers = [Broken(), Works()]

async def main(api_key):
    tracing.request_id_var.set("req12345")
    tracing.conversation_id_var.set("conv-1")
    async for _ in chain.ask_stream("How?", owner="session-secret", api_key=api_key):
        pass

asyncio.run(main(None))
llm_providers.llm_manager._byok_provider = lambda key: Works()
asyncio.run(main("{SECRET_KEY}"))
print(dict(llm_providers.providers_used))
from langsmith.run_trees import get_cached_client
get_cached_client().flush()
'''


@pytest.fixture
def fake_langsmith():
    bodies: list[bytes] = []

    class Handler(BaseHTTPRequestHandler):
        def _reply(self):
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b"{}")

        do_GET = _reply  # noqa: N815

        def do_POST(self):  # noqa: N802
            if self.headers.get("Transfer-Encoding") == "chunked":
                body = b""
                while size := int(self.rfile.readline().strip() or b"0", 16):
                    body += self.rfile.read(size)
                    self.rfile.readline()
                self.rfile.readline()
            else:
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            bodies.append(body)
            self._reply()

        do_PATCH = do_POST  # noqa: N815

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", bodies
    server.shutdown()


def _run(tmp_path, endpoint, script=SCRIPT, **env):
    base = {k: v for k, v in os.environ.items() if not k.startswith(("LANGSMITH", "LANGCHAIN"))}
    base.update(
        GOOGLE_API_KEY="",
        OPENROUTER_API_KEY="",
        DB_PATH=str(tmp_path / "t.db"),
        CHROMA_PATH=str(tmp_path / "chroma"),
        PYTHONPATH=str(ROOT),
        LANGSMITH_ENDPOINT=endpoint,
        LANGSMITH_TRACING="true",
        LANGSMITH_API_KEY="test-key",
        LANGSMITH_AGENT_ID="devdocs-ai",
        LANGSMITH_AGENT_ENVIRONMENT="production",
        LANGSMITH_DISABLE_RUN_COMPRESSION="true",
    )
    base.update(env)
    done = subprocess.run(
        [sys.executable, "-c", script], env=base, cwd=ROOT, capture_output=True, text=True, timeout=110
    )
    assert done.returncode == 0, done.stderr
    return done


def test_trace_has_each_step_and_no_private_data(tmp_path, fake_langsmith):
    endpoint, bodies = fake_langsmith
    done = _run(tmp_path, endpoint)
    sent = b"\n".join(bodies).decode("utf-8", "replace")
    if dump := os.getenv("TRACE_DUMP"):
        Path(dump).write_text(sent)

    for step in ("ask_stream", "retrieve", "llm_stream"):
        assert f'"name":"{step}"' in sent
    assert "Hello world" in sent and "guide.md" in sent
    assert "overloaded" in sent  # the failed provider is visible, not just the fallback
    assert "req12345" in sent and "conv-1" in sent

    for private in (SECRET_KEY, SECRET_TEXT, "session-secret"):
        assert private not in sent
    # The fallback did the work both times; Gemini must not get the credit.
    assert "{'openrouter': 2}" in done.stdout


@pytest.mark.parametrize(
    "env, warning",
    [
        ({"LANGSMITH_TRACING": "false"}, ""),
        ({"LANGSMITH_API_KEY": ""}, "LANGSMITH_API_KEY is empty"),
        ({"LANGCHAIN_PROJECT": "old"}, "Remove the project"),
    ],
)
def test_tracing_stays_off_when_unusable(tmp_path, env, warning):
    script = "from app import tracing; print(tracing.traceable is tracing._noop_traceable)"
    done = _run(tmp_path, "http://127.0.0.1:9", script=script, **env)
    assert done.stdout.strip() == "True"
    assert warning in done.stderr
