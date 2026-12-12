# Mini RAG

A small, production-minded RAG app. Users paste text (or load a `.txt`/`.md` file) in the browser; the backend chunks and embeds it, stores it in a **cloud-hosted vector DB (Pinecone)**, and answers questions using a **retriever + reranker** and an LLM, with **inline citations** mapped to source snippets.

- **Live URL:** `<add your deployed URL here>`
- **Resume:** `<add your resume link here>`

## Architecture

```mermaid
flowchart LR
    U[Browser UI<br/>index.html] -->|POST /api/ingest| API[FastAPI<br/>main.py]
    U -->|POST /api/query| API
    API -->|chunk + embed<br/>Cohere embed-english-v3.0| P[(Pinecone<br/>serverless index)]
    API -->|query embedding| P
    P -->|top-20 + vectors| MMR[MMR diversify<br/>keep 12]
    MMR --> RR[Cohere Rerank<br/>rerank-v3.5, top 5]
    RR -->|numbered snippets| LLM[Groq Cloud<br/>llama-3.3-70b-versatile]
    LLM -->|answer with citations| API
    API -->|answer, sources, timings, cost| U
```

```
Ingest : text -> chunk (~1000 tok, 12% overlap) -> Cohere embed -> Pinecone upsert (+metadata)
Query  : question -> embed -> Pinecone top-20 -> MMR (12) -> Cohere Rerank (5)
         -> score filter -> Groq LLM (grounded, [n] citations) -> UI
```

## Providers used

| Role | Provider | Model |
|---|---|---|
| Vector DB | Pinecone (serverless, hosted) | cosine, 1024 dims |
| Embeddings | Cohere | `embed-english-v3.0` |
| Reranker | Cohere | `rerank-v3.5` |
| LLM | Groq Cloud (REST, OpenAI-compatible) | `llama-3.3-70b-versatile` |
| Backend | FastAPI (Python) | |
| Frontend | Plain HTML/CSS/JS served by FastAPI | |

## Index config / schema

- **Index:** `mini-rag` (auto-created on first start if missing), serverless `aws / us-east-1`
- **Dimension:** 1024, **metric:** cosine, **namespace:** `default`
- **Record ID:** `<doc_id>#<position>` where `doc_id = sha1(source)[:12]`
- **Metadata per chunk:** `text`, `source`, `title`, `section` (nearest markdown heading), `position`, `doc_id`
- **Upsert strategy:** deterministic IDs. Re-uploading the same `source` first deletes that document's old chunks (prefix `<doc_id>#`), then upserts the new ones. This avoids duplicates and stale chunks when a document shrinks.

## Chunking

- Paragraph-aware splitting; long paragraphs split on sentence boundaries.
- **Size:** 1000 tokens (~4000 chars, 4 chars/token heuristic). **Overlap:** 12%.
- Embedding batches of 96 (Cohere limit), upserts in batches of 100.

## Retriever / reranker settings

| Setting | Default | Env var |
|---|---|---|
| Candidates from Pinecone | 20 | `RETRIEVE_K` |
| MMR kept / lambda | 12 / 0.7 | `MMR_K`, `MMR_LAMBDA` |
| Reranked chunks sent to LLM | 5 | `RERANK_TOP_N` |
| Minimum rerank score | 0.1 | `MIN_RERANK_SCORE` |

**No-answer handling:** if no chunk passes the rerank score threshold, the LLM is not called and the user sees a friendly "couldn't find it" message. The LLM is also instructed to reply `NO_ANSWER` when the snippets don't contain the answer.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | Web UI |
| GET | `/api/health` | Status, which keys are set, active config |
| POST | `/api/ingest` | `{text, title, source?}` -> chunks and index them |
| POST | `/api/query` | `{query}` -> answer, citations, sources, timings, token/cost estimate |

## Quick start (local)

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                   # then fill in the 3 API keys
uvicorn main:app --reload --port 8000
```

Open http://localhost:8000, click **Load sample**, **Index text**, then **Ask**.

## Deploy (Render, free)

1. Push this repo to GitHub.
2. On Render: **New > Blueprint** (uses `render.yaml`) or **New > Web Service** with build `pip install -r requirements.txt` and start `uvicorn main:app --host 0.0.0.0 --port $PORT`.
3. Add env vars: `PINECONE_API_KEY`, `COHERE_API_KEY`, `GROQ_API_KEY`.
4. Open the URL and check the first screen loads with no console errors.

Keys are only read server-side; the frontend never sees them. `.env` is git-ignored, `.env.example` is provided.

## Evaluation

`eval.py` ingests `sample_doc.txt` (a fictional handbook) and runs `eval_set.json`: **5 gold Q/A pairs + 1 unanswerable question** to check no-answer behaviour.

```bash
python eval.py                                   # local
BASE_URL=https://your-app.onrender.com python eval.py
```

Metrics: **answer success rate** (expected keyword appears in the answer; for the unanswerable question, the system must say no-answer) and **retrieval hit rate** (the gold passage is among the sources sent to the LLM).

**Results:** _fill in after running_, e.g. `answer success 6/6, retrieval hit 5/5`.

## Production-minded details

- Env-based config, `.env.example`, no secrets in code
- Input validation (Pydantic), text size cap, clear HTTP errors (422/413/429/502)
- Provider failures are caught and returned as clean 502s; one retry on Groq 429
- Request logging with latency; per-IP rate limit (default 30 req/min)
- Lazy provider clients and `/api/health` for hosting health checks
- Citations rendered safely (HTML-escaped) and clickable to the source snippet

## Remarks

- **Templates:** no boilerplate repos were copied; built from the official Pinecone, Cohere and Groq docs.
- **Limits:** free tiers are rate limited (Cohere trial keys have low per-minute limits; Groq has token-per-minute caps). The app returns a clear error and retries Groq once on 429. Pinecone serverless is eventually consistent, so there can be a few seconds' delay between indexing and the text being searchable.
- **Trade-offs:** the ingest/query endpoints are unauthenticated and share one namespace (fine for a demo, not for multi-tenant use). Token counts for chunking use a 4 chars/token heuristic rather than a real tokenizer to avoid extra dependencies. Cost numbers are rough list-price estimates.
- **Next steps:** per-user namespaces + auth, PDF/DOCX parsing, hybrid (BM25 + vector) search, streaming answers, caching embeddings, a larger eval set with LLM-as-judge scoring.
