---
title: DevDocs AI
emoji: 📚
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 8000
pinned: false
license: mit
short_description: Grounded answers over any GitHub repo or docs site
---

# DevDocs AI

RAG over any GitHub repo or docs site: ingest it, then ask questions and get
answers grounded in your own docs, with sources.

**Open the app directly at https://vikas25s-devdocs-ai.hf.space.** Each browser
session gets a private knowledge base through a session cookie, and browsers
do not send that cookie to the embedded iframe on this page.

- Retrieval: MiniLM dense search over 1,000-char chunks, chosen on benchmarks
  (dev/test split, bootstrap CIs) over hybrid BM25 and cross-encoder reranking.
- Answers: Gemini, with OpenRouter as a fallback.
- Free-tier caveat: the disk resets when the Space restarts, so ingested docs
  and chat history do not persist.
