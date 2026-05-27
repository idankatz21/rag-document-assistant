# RAG Document Assistant — Enhancement Design

**Date:** 2026-05-27  
**Status:** Approved  
**Scope:** Multi-document support, streaming responses, conversation memory, RAGAS-style eval, Docker deployment

---

## Goal

Enhance the existing RAG Document Assistant to be a production-grade portfolio project that demonstrates:
- Real engineering depth (multi-doc, streaming, memory)
- Understanding of LLM quality metrics (RAGAS eval)
- Deployment readiness (Docker)

---

## Approach

Option A — thin layer additions. All backend changes stay in `main.py`. New React components bolt onto the existing layout. No refactoring of working code.

---

## Architecture

### Backend endpoints (modified)

| Method | Endpoint | Change |
|--------|----------|--------|
| `POST` | `/upload` | Appends to shared ChromaDB collection instead of wiping. Tags every chunk with `source` filename metadata. |
| `POST` | `/ask` | Becomes SSE streaming endpoint. Accepts `conversation_history[]` in request body. Injects last 6 messages into prompt before context chunks. |

### Backend endpoints (new)

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/documents` | Returns list of all indexed documents with chunk counts by querying distinct `source` metadata values. |
| `DELETE` | `/documents/{name}` | Deletes all ChromaDB chunks where `metadata.source == name`. |
| `POST` | `/eval` | Accepts `{question, answer, sources}`. Fires one structured OpenAI call. Returns `{faithfulness, answer_relevance, context_precision, reasoning}`. |

### Frontend additions

- **Document library panel** — collapsible left sidebar. Lists all indexed docs (from `GET /documents`) with chunk count and a trash icon. Shows empty state when no docs indexed.
- **Streaming answer rendering** — replaces `fetch`+`json` with `fetch`+`ReadableStream`. Tokens appended to assistant bubble in real-time. Sources rendered after `done` event.
- **Conversation history** — `conversation_history` array in React state (`[{role, content}]`). Sent with every `/ask` request. Cleared on page refresh.
- **Eval score card** — "Evaluate" button on each completed assistant message. Calls `/eval`, renders three badges inline (faithfulness, answer relevance, context precision) + one-line reasoning.

---

## Feature Details

### Multi-document support

- ChromaDB collection name: `documents` (persistent, never wiped)
- Every chunk stored with `metadata: { source: filename, page: N }`
- `/upload` uses `add_documents` with deterministic chunk IDs: `{filename}-page{N}-chunk{I}` — re-uploading the same file overwrites existing chunks rather than duplicating them
- `/documents` uses ChromaDB `get()` with `include=["metadatas"]` to extract distinct source values and count chunks per source
- `/documents/{name}` uses ChromaDB `delete(where={"source": name})`
- Similarity search unchanged — retrieves top-4 across the entire collection

### Streaming responses

- Backend: `StreamingResponse` with `media_type="text/event-stream"`
- LangChain `ChatOpenAI` initialized with `streaming=True`
- Each token sent as `data: <token>\n\n`
- Final event: `data: {"done": true, "sources": [...]}\n\n`
- Prompt structure:
  ```
  [System: strict RAG instructions]
  [Conversation history: last 6 messages as Human/Assistant turns]
  [Context: top-4 retrieved chunks]
  [Human: current question]
  ```
- Frontend reads stream via `response.body.getReader()`, decodes chunks, appends to last assistant bubble

### Conversation memory

- React state: `conversationHistory` array of `{role: "user"|"assistant", content: string}`
- Sent in every `/ask` POST body as `conversation_history`
- Backend injects into prompt as prior turns (Human/Assistant format)
- Truncated to last 6 messages (3 turns) to avoid bloating the context window
- Reset to `[]` on page refresh (no persistence by design)

### RAGAS-style LLM-as-judge eval

- `POST /eval` request: `{ question: str, answer: str, sources: [{content, page, source, score}] }`
- Single OpenAI call with JSON response format enforced via `response_format={"type": "json_object"}`
- Prompt instructs the model to score three dimensions 1–5:
  - **Faithfulness** — every claim in the answer is supported by the provided source chunks
  - **Answer Relevance** — the answer directly addresses the question asked
  - **Context Precision** — the retrieved chunks were relevant to answering the question
- Response: `{ faithfulness: int, answer_relevance: int, context_precision: int, reasoning: str }`
- Frontend: "Evaluate" button on each assistant message (visible after streaming completes). Score card shows three colored badges (green ≥4, yellow =3, red ≤2) and one-line reasoning. One API call per click, not automatic.

### Docker deployment

```
backend/
  Dockerfile        python:3.11-slim → installs requirements → uvicorn on :8000

frontend/
  Dockerfile        node:20-slim (build) → nginx:alpine (serve on :80)
  nginx.conf        /api/* proxied to backend:8000 (eliminates CORS in prod)

docker-compose.yml
  services:
    backend:  build: ./backend, ports: 8000:8000, env_file: .env
              volumes: ./backend/data:/app/data (upload persistence)
    frontend: build: ./frontend, ports: 3000:80, depends_on: backend
```

- `nginx.conf` proxies `/api/*` → `backend:8000/*` (strips the `/api` prefix), so the frontend calls `/api/upload` and nginx forwards to `backend:8000/upload`
- `.env` at repo root holds `OPENAI_API_KEY`
- `README.md` gets a new "Quick Start" section: `docker compose up --build`, open `localhost:3000`
- HuggingFace model cache mounted as a named volume so it isn't re-downloaded on container restart

---

## Files Changed

| File | Change type |
|------|-------------|
| `backend/main.py` | Modified — new endpoints, streaming, eval, multi-doc |
| `frontend/src/App.jsx` | Modified — streaming, eval UI, document panel |
| `frontend/src/App.css` | Modified — styles for new UI components |
| `backend/Dockerfile` | New |
| `frontend/Dockerfile` | New |
| `frontend/nginx.conf` | New |
| `docker-compose.yml` | New |
| `.env.example` | New — template for API key |
| `README.md` | Modified — Quick Start section added |

---

## Out of scope

- Persistent conversation history (session IDs, SQLite)
- Document switching / single-doc mode
- Fine-tuning or custom embeddings
- Cloud deployment (Railway, Render, etc.)
- Auth / rate limiting
