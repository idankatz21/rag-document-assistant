# RAG Enhancements Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Enhance the existing RAG Document Assistant with multi-document support, SSE streaming with conversation memory, RAGAS-style LLM-as-judge evaluation, and Docker deployment.

**Architecture:** All backend changes are thin additions to `backend/main.py` — new endpoints and modifications to existing ones. Frontend changes are additions to `frontend/src/App.jsx` and `App.css`. Four new Docker files are added at the repo root and in each service directory.

**Tech Stack:** FastAPI, LangChain (ChatOpenAI streaming + direct message construction), ChromaDB (persistent collection), React 18 (fetch ReadableStream for SSE), Vite (proxy updated), nginx (SSE-safe proxy config), Docker + docker-compose.

---

## File Map

| File | Action | Responsibility |
|------|--------|---------------|
| `backend/main.py` | Modify | Add multi-doc, streaming, eval, eval_llm, new endpoints |
| `backend/Dockerfile` | Create | Python 3.11-slim container for uvicorn |
| `frontend/src/App.jsx` | Modify | Document library, streaming, conversation history, eval UI |
| `frontend/src/App.css` | Modify | Styles for sidebar, eval badges, eval card |
| `frontend/vite.config.js` | Modify | Add `/documents` and `/eval` proxy routes |
| `frontend/Dockerfile` | Create | Node build → nginx serve |
| `frontend/nginx.conf` | Create | SSE-safe proxy from `/api/` to backend |
| `docker-compose.yml` | Create | Wire services, volumes, env |
| `.env.example` | Create | API key template |
| `README.md` | Modify | Add Quick Start section for Docker |

---

## Task 1: Backend — Multi-document support

**Files:**
- Modify: `backend/main.py`

Replace the single-document upload logic with a persistent multi-document ChromaDB collection. Add `GET /documents` and `DELETE /documents/{name}`.

- [ ] **Step 1: Update imports at top of `backend/main.py`**

Replace the existing import block with:

```python
import json
import os
import shutil
import traceback
from collections import Counter
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
```

- [ ] **Step 2: Update globals and startup block**

Replace everything from `load_dotenv()` through the `RAG_PROMPT` definition with:

```python
load_dotenv()

app = FastAPI(title="RAG Document Assistant")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).parent
UPLOAD_DIR = BASE_DIR / "data" / "uploads"
VECTORSTORE_DIR = BASE_DIR / "vectorstore"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

llm = ChatOpenAI(
    model="gpt-4.1-nano",
    temperature=0,
    api_key=os.getenv("OPENAI_API_KEY"),
    streaming=True,
)

vectorstore: Optional[Chroma] = None

# Reload persistent vectorstore on server restart
if VECTORSTORE_DIR.exists() and any(VECTORSTORE_DIR.iterdir()):
    try:
        vectorstore = Chroma(
            collection_name="documents",
            embedding_function=embeddings,
            persist_directory=str(VECTORSTORE_DIR),
        )
    except Exception:
        pass  # corrupted store — fresh start on next upload
```

- [ ] **Step 3: Update Pydantic models**

Replace `class QuestionRequest` with:

```python
class QuestionRequest(BaseModel):
    question: str
    conversation_history: list[dict] = []


class EvalRequest(BaseModel):
    question: str
    answer: str
    sources: list[dict]
```

- [ ] **Step 4: Update `/health` endpoint**

Replace the existing `health()` function:

```python
@app.get("/health")
def health():
    chunk_count = 0
    if vectorstore is not None:
        try:
            chunk_count = vectorstore._collection.count()
        except Exception:
            pass
    return {"status": "ok", "total_chunks": chunk_count}
```

- [ ] **Step 5: Rewrite `/upload` endpoint**

Replace the existing `upload_pdf` function entirely:

```python
@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    global vectorstore

    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    try:
        file_path = UPLOAD_DIR / file.filename
        with open(file_path, "wb") as f:
            shutil.copyfileobj(file.file, f)

        loader = PyPDFLoader(str(file_path))
        documents = loader.load()

        if not documents:
            raise HTTPException(status_code=422, detail="Could not extract any text from the PDF.")

        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = splitter.split_documents(documents)

        # Overwrite source to just the filename (PyPDFLoader stores the full path)
        for chunk in chunks:
            chunk.metadata["source"] = file.filename

        # Deterministic IDs: re-uploading the same file overwrites existing chunks
        ids = [
            f"{file.filename}-page{chunk.metadata.get('page', 0)}-chunk{i}"
            for i, chunk in enumerate(chunks)
        ]

        if vectorstore is None:
            vectorstore = Chroma(
                collection_name="documents",
                embedding_function=embeddings,
                persist_directory=str(VECTORSTORE_DIR),
            )

        vectorstore.add_documents(documents=chunks, ids=ids)

        return {"document": file.filename, "chunks": len(chunks)}

    except HTTPException:
        raise
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc))
```

- [ ] **Step 6: Add `GET /documents` endpoint**

Add after the `/upload` endpoint:

```python
@app.get("/documents")
def list_documents():
    if vectorstore is None:
        return {"documents": []}
    result = vectorstore.get(include=["metadatas"])
    counts = Counter(meta.get("source", "unknown") for meta in result["metadatas"])
    return {"documents": [{"name": k, "chunks": v} for k, v in sorted(counts.items())]}
```

- [ ] **Step 7: Add `DELETE /documents/{name}` endpoint**

Add after `GET /documents`:

```python
@app.delete("/documents/{name}")
def delete_document(name: str):
    if vectorstore is None:
        raise HTTPException(status_code=400, detail="No documents indexed.")
    result = vectorstore.get(where={"source": name}, include=["metadatas"])
    ids_to_delete = result["ids"]
    if not ids_to_delete:
        raise HTTPException(status_code=404, detail=f"Document '{name}' not found.")
    vectorstore.delete(ids=ids_to_delete)
    return {"deleted": name}
```

- [ ] **Step 8: Manually verify — start the backend and test**

```bash
cd backend
.venv\Scripts\activate   # or venv\Scripts\activate
uvicorn main:app --reload --port 8000
```

Then in a new terminal:
```bash
# Upload a PDF
curl -X POST http://localhost:8000/upload -F "file=@yourfile.pdf"
# Expected: {"document":"yourfile.pdf","chunks":N}

# List documents
curl http://localhost:8000/documents
# Expected: {"documents":[{"name":"yourfile.pdf","chunks":N}]}

# Delete document
curl -X DELETE http://localhost:8000/documents/yourfile.pdf
# Expected: {"deleted":"yourfile.pdf"}

# List again — should be empty
curl http://localhost:8000/documents
# Expected: {"documents":[]}
```

- [ ] **Step 9: Commit**

```bash
git add backend/main.py
git commit -m "feat: multi-document support with persistent ChromaDB collection"
```

---

## Task 2: Backend — SSE streaming + conversation memory

**Files:**
- Modify: `backend/main.py` (replace `/ask` endpoint only)

- [ ] **Step 1: Replace the `/ask` endpoint**

Replace the entire existing `ask_question` function with:

```python
@app.post("/ask")
async def ask_question(request: QuestionRequest):
    if vectorstore is None:
        raise HTTPException(status_code=400, detail="No document indexed. Please upload a PDF first.")

    try:
        results = vectorstore.similarity_search_with_score(request.question, k=4)

        sources = []
        context_parts = []
        for doc, score in results:
            context_parts.append(doc.page_content)
            sources.append({
                "content": doc.page_content,
                "page": doc.metadata.get("page", 0) + 1,
                "score": round(float(score), 4),
                "source": doc.metadata.get("source", "unknown"),
            })

        context = "\n\n---\n\n".join(context_parts) if context_parts else "No relevant context found."

        system_content = (
            "You are a RAG assistant.\n"
            "Answer ONLY using the provided context below.\n"
            "Do not use outside knowledge or make assumptions beyond what is written.\n"
            "If the answer is not in the context, say exactly: "
            "'I don't know based on the provided documents.'\n\n"
            f"Context:\n{context}"
        )

        messages = [SystemMessage(content=system_content)]
        for turn in request.conversation_history[-6:]:
            role = turn.get("role", "")
            content = turn.get("content", "")
            if role == "user":
                messages.append(HumanMessage(content=content))
            elif role == "assistant":
                messages.append(AIMessage(content=content))
        messages.append(HumanMessage(content=request.question))

        async def generate():
            try:
                async for chunk in llm.astream(messages):
                    if chunk.content:
                        yield f"data: {json.dumps({'token': chunk.content})}\n\n"
                yield f"data: {json.dumps({'done': True, 'sources': sources})}\n\n"
            except Exception as exc:
                yield f"data: {json.dumps({'error': str(exc)})}\n\n"

        return StreamingResponse(generate(), media_type="text/event-stream")

    except HTTPException:
        raise
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc))
```

- [ ] **Step 2: Manually verify streaming**

With the backend running:
```bash
curl -N -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d "{\"question\": \"What is this document about?\", \"conversation_history\": []}"
```

Expected output: a series of `data: {"token": "..."}` lines followed by `data: {"done": true, "sources": [...]}`.

- [ ] **Step 3: Commit**

```bash
git add backend/main.py
git commit -m "feat: streaming SSE responses with conversation memory on /ask"
```

---

## Task 3: Backend — RAGAS eval endpoint

**Files:**
- Modify: `backend/main.py` (add `/eval` endpoint only)

- [ ] **Step 1: Add `POST /eval` endpoint**

Add after the `/ask` endpoint:

```python
EVAL_SYSTEM = """\
You are an expert evaluator for RAG (Retrieval-Augmented Generation) systems.
Score the response below on three dimensions, each 1–5:

- faithfulness (1-5): Every claim in the answer is supported by the context chunks. 5 = fully grounded, 1 = hallucinations or unsupported claims.
- answer_relevance (1-5): The answer directly addresses the question. 5 = completely on-topic, 1 = off-topic or evasive.
- context_precision (1-5): The retrieved chunks were relevant to answering the question. 5 = all chunks highly relevant, 1 = mostly irrelevant.

Respond with valid JSON only — no markdown, no explanation outside the JSON:
{"faithfulness": <int>, "answer_relevance": <int>, "context_precision": <int>, "reasoning": "<one sentence>"}"""


@app.post("/eval")
async def evaluate_answer(request: EvalRequest):
    try:
        context = "\n---\n".join(s.get("content", "") for s in request.sources)
        user_msg = (
            f"Question: {request.question}\n\n"
            f"Answer: {request.answer}\n\n"
            f"Context chunks:\n{context}"
        )
        response = await llm.ainvoke([
            SystemMessage(content=EVAL_SYSTEM),
            HumanMessage(content=user_msg),
        ])
        scores = json.loads(response.content)
        return scores
    except json.JSONDecodeError:
        raise HTTPException(status_code=500, detail="Eval model returned invalid JSON.")
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc))
```

- [ ] **Step 2: Manually verify eval**

With the backend running and a document indexed:
```bash
curl -X POST http://localhost:8000/eval \
  -H "Content-Type: application/json" \
  -d "{\"question\":\"What is the document about?\",\"answer\":\"It describes machine learning.\",\"sources\":[{\"content\":\"This document covers machine learning fundamentals.\",\"page\":1,\"score\":0.15,\"source\":\"test.pdf\"}]}"
```

Expected: `{"faithfulness": N, "answer_relevance": N, "context_precision": N, "reasoning": "..."}` where each N is 1–5.

- [ ] **Step 3: Commit**

```bash
git add backend/main.py
git commit -m "feat: RAGAS-style LLM-as-judge eval endpoint"
```

---

## Task 4: Frontend — Vite proxy + document library panel

**Files:**
- Modify: `frontend/vite.config.js`
- Modify: `frontend/src/App.jsx`
- Modify: `frontend/src/App.css`

- [ ] **Step 1: Update `frontend/vite.config.js` to proxy new routes**

Replace the proxy block:

```js
import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/upload':    'http://localhost:8000',
      '/ask':       { target: 'http://localhost:8000', changeOrigin: false },
      '/health':    'http://localhost:8000',
      '/documents': 'http://localhost:8000',
      '/eval':      'http://localhost:8000',
    },
  },
})
```

- [ ] **Step 2: Add `VITE_API_BASE` to `App.jsx` top**

Replace `const API_BASE = ''` with:

```js
const API_BASE = import.meta.env.VITE_API_BASE ?? ''
```

- [ ] **Step 3: Replace state declarations in `App.jsx`**

Replace the existing `useState`/`useRef` block (lines 17–26 of App.jsx) with:

```js
const [messages, setMessages] = useState([])
const [question, setQuestion] = useState('')
const [isAsking, setIsAsking] = useState(false)
const [isUploading, setIsUploading] = useState(false)
const [documents, setDocuments] = useState([])        // [{name, chunks}]
const [sources, setSources] = useState([])
const [error, setError] = useState(null)
const [isSidebarOpen, setIsSidebarOpen] = useState(true)
const [conversationHistory, setConversationHistory] = useState([])
const fileInputRef = useRef(null)
const chatEndRef = useRef(null)
```

- [ ] **Step 4: Add `fetchDocuments` helper and mount effect**

Add after the `useEffect` for auto-scroll:

```js
const fetchDocuments = async () => {
  try {
    const res = await fetch(`${API_BASE}/documents`)
    const data = await res.json()
    setDocuments(data.documents || [])
  } catch {
    // silently ignore — documents panel will show empty
  }
}

useEffect(() => { fetchDocuments() }, [])
```

- [ ] **Step 5: Update `handleUpload` — append instead of replace**

Replace the existing `handleUpload` function:

```js
const handleUpload = async (e) => {
  const file = e.target.files[0]
  if (!file) return

  setIsUploading(true)
  setError(null)

  const formData = new FormData()
  formData.append('file', file)

  try {
    const res = await fetch(`${API_BASE}/upload`, { method: 'POST', body: formData })
    const data = await parseResponse(res)
    if (!res.ok) throw new Error(data.detail || 'Upload failed')
    await fetchDocuments()
  } catch (err) {
    setError(err.message)
  } finally {
    setIsUploading(false)
    fileInputRef.current.value = ''
  }
}
```

- [ ] **Step 6: Add `handleDeleteDoc` function**

Add after `handleUpload`:

```js
const handleDeleteDoc = async (name) => {
  try {
    const res = await fetch(`${API_BASE}/documents/${encodeURIComponent(name)}`, { method: 'DELETE' })
    if (!res.ok) {
      const data = await parseResponse(res)
      throw new Error(data.detail || 'Delete failed')
    }
    await fetchDocuments()
  } catch (err) {
    setError(err.message)
  }
}
```

- [ ] **Step 7: Update `clearChat`**

Replace the existing `clearChat` function:

```js
const clearChat = () => {
  setMessages([])
  setSources([])
  setError(null)
  setConversationHistory([])
}
```

- [ ] **Step 8: Update the JSX — replace header + main layout**

Replace the entire `return (...)` block with the following (this adds the sidebar, updates the header, and adjusts input disabled logic):

```jsx
const hasDocuments = documents.length > 0

return (
  <div className="app">
    {/* ── Header ── */}
    <header className="header">
      <div className="header-title">
        <button
          className="btn btn-sidebar-toggle"
          onClick={() => setIsSidebarOpen((o) => !o)}
          title={isSidebarOpen ? 'Hide documents' : 'Show documents'}
        >
          {isSidebarOpen ? '◀' : '▶'}
        </button>
        <span className="logo">📄</span>
        <h1>RAG Document Assistant</h1>
      </div>

      <div className="header-actions">
        <input
          type="file"
          accept=".pdf"
          ref={fileInputRef}
          onChange={handleUpload}
          style={{ display: 'none' }}
        />
        <button
          className="btn btn-upload"
          onClick={() => fileInputRef.current.click()}
          disabled={isUploading}
        >
          {isUploading ? '⏳ Indexing…' : '+ Upload PDF'}
        </button>
        {messages.length > 0 && (
          <button className="btn btn-clear" onClick={clearChat}>
            Clear Chat
          </button>
        )}
      </div>
    </header>

    {/* ── Main ── */}
    <main className="main">
      {/* Left sidebar: document library */}
      {isSidebarOpen && (
        <aside className="doc-sidebar">
          <h3 className="sources-title">Documents</h3>
          {documents.length === 0 ? (
            <p className="sidebar-empty">No documents indexed yet.</p>
          ) : (
            documents.map((doc) => (
              <div key={doc.name} className="doc-item">
                <div className="doc-item-info">
                  <span className="doc-item-name" title={doc.name}>📄 {doc.name}</span>
                  <span className="doc-item-chunks">{doc.chunks} chunks</span>
                </div>
                <button
                  className="btn-delete"
                  onClick={() => handleDeleteDoc(doc.name)}
                  title={`Remove ${doc.name}`}
                >
                  🗑
                </button>
              </div>
            ))
          )}
        </aside>
      )}

      {/* Centre: chat */}
      <div className="chat-panel">
        {messages.length === 0 && !isUploading && (
          <div className="empty-state">
            <div className="empty-icon">{hasDocuments ? '💬' : '📂'}</div>
            <h2>{hasDocuments ? 'Ready to answer questions' : 'Upload a PDF to get started'}</h2>
            <p>
              {hasDocuments
                ? `${documents.length} document${documents.length > 1 ? 's' : ''} indexed — ask anything`
                : 'Your document will be indexed and you can ask questions about it.'}
            </p>
          </div>
        )}

        {isUploading && (
          <div className="empty-state">
            <div className="empty-icon">⚙️</div>
            <h2>Indexing document…</h2>
            <p>Chunking and embedding your PDF. This may take a moment.</p>
          </div>
        )}

        <div className="messages">
          {messages.map((msg, i) => (
            <div key={i} className={`message message-${msg.role}`}>
              <span className="message-avatar">{msg.role === 'user' ? '🧑' : '🤖'}</span>
              <div className="message-bubble-wrap">
                <div className="message-bubble">
                  {msg.streaming && msg.content === '' ? (
                    <span className="typing">
                      <span className="dot" /><span className="dot" /><span className="dot" />
                    </span>
                  ) : (
                    msg.content
                  )}
                </div>
              </div>
            </div>
          ))}
          <div ref={chatEndRef} />
        </div>

        {/* Input */}
        <div className="input-area">
          {error && <div className="error-banner">⚠️ {error}</div>}
          <div className="input-row">
            <textarea
              className="question-input"
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder={hasDocuments ? 'Ask a question… (Enter to send)' : 'Upload a PDF first'}
              disabled={!hasDocuments || isAsking || isUploading}
              rows={2}
            />
            <button
              className="btn btn-ask"
              onClick={handleAsk}
              disabled={!question.trim() || !hasDocuments || isAsking || isUploading}
            >
              {isAsking ? '⏳' : 'Ask'}
            </button>
          </div>
        </div>
      </div>

      {/* Right: sources panel */}
      {sources.length > 0 && (
        <div className="sources-panel">
          <h3 className="sources-title">Retrieved Sources</h3>
          {sources.map((src, i) => (
            <div key={i} className="source-card">
              <div className="source-meta">
                <span className="source-file" title={src.source}>📄 {src.source}</span>
                <span className="source-page">Page {src.page}</span>
                <span className="source-score">Score {src.score.toFixed(4)}</span>
              </div>
              <p className="source-content">{src.content}</p>
            </div>
          ))}
        </div>
      )}
    </main>
  </div>
)
```

- [ ] **Step 10: Add CSS for new components to `App.css`**

Append to the bottom of `frontend/src/App.css`:

```css
/* ── Sidebar toggle button ── */
.btn-sidebar-toggle {
  background: transparent;
  border: 1px solid var(--border);
  color: var(--text-secondary);
  border-radius: 6px;
  padding: 4px 8px;
  font-size: 12px;
  cursor: pointer;
  transition: background 0.15s;
}
.btn-sidebar-toggle:hover { background: var(--bg-card); }

/* ── Document library sidebar ── */
.doc-sidebar {
  width: 240px;
  flex-shrink: 0;
  overflow-y: auto;
  padding: 20px 16px;
  background: var(--bg-secondary);
  border-right: 1px solid var(--border);
}

.sidebar-empty {
  font-size: 12px;
  color: var(--text-muted);
  margin-top: 8px;
}

.doc-item {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding: 8px 10px;
  border-radius: 8px;
  background: var(--bg-card);
  border: 1px solid var(--border);
  margin-bottom: 8px;
}

.doc-item-info {
  display: flex;
  flex-direction: column;
  gap: 2px;
  min-width: 0;
}

.doc-item-name {
  font-size: 12px;
  color: var(--text-primary);
  font-weight: 500;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  max-width: 160px;
}

.doc-item-chunks {
  font-size: 11px;
  color: var(--text-muted);
}

.btn-delete {
  background: transparent;
  border: none;
  cursor: pointer;
  font-size: 14px;
  padding: 2px 4px;
  border-radius: 4px;
  flex-shrink: 0;
  opacity: 0.6;
  transition: opacity 0.15s;
}
.btn-delete:hover { opacity: 1; }

/* ── Message bubble wrap (for eval area below bubble) ── */
.message-bubble-wrap {
  display: flex;
  flex-direction: column;
  gap: 6px;
  max-width: 70%;
}
.message-user .message-bubble-wrap {
  align-items: flex-end;
}

/* Override old max-width on bubble since wrap now controls it */
.message-bubble {
  max-width: 100%;
}

/* ── Eval area ── */
.eval-area {
  display: flex;
  flex-direction: column;
  gap: 6px;
  padding-left: 4px;
}

.btn-eval {
  background: transparent;
  border: 1px solid var(--border);
  color: var(--text-secondary);
  border-radius: 6px;
  padding: 4px 10px;
  font-size: 12px;
  cursor: pointer;
  align-self: flex-start;
  transition: background 0.15s, color 0.15s;
}
.btn-eval:hover:not(:disabled) {
  background: var(--bg-card);
  color: var(--text-primary);
}
.btn-eval:disabled { opacity: 0.45; cursor: not-allowed; }

.eval-card {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  align-items: center;
  padding: 8px 10px;
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: 8px;
}

.eval-badge {
  font-size: 11px;
  font-weight: 600;
  padding: 2px 8px;
  border-radius: 4px;
  border: 1px solid;
  background: transparent;
}

.eval-reasoning {
  width: 100%;
  font-size: 11px;
  color: var(--text-muted);
  margin-top: 2px;
  line-height: 1.5;
}
```

- [ ] **Step 11: Verify frontend starts without errors**

```bash
cd frontend
npm run dev
```

Open `http://localhost:5173` — you should see the sidebar toggle button in the header and an empty document library panel on the left. Upload a PDF and confirm it appears in the sidebar.

- [ ] **Step 12: Commit**


```bash
git add frontend/src/App.jsx frontend/src/App.css frontend/vite.config.js
git commit -m "feat: document library sidebar with upload/delete support"
```

---

## Task 5: Frontend — SSE streaming + conversation history

**Files:**
- Modify: `frontend/src/App.jsx` (replace `handleAsk` only)

- [ ] **Step 1: Replace `handleAsk` with streaming version**

Replace the existing `handleAsk` function:

```js
const handleAsk = async () => {
  if (!question.trim() || isAsking) return

  const userQuestion = question.trim()
  const msgId = Date.now()

  setMessages((prev) => [
    ...prev,
    { role: 'user', content: userQuestion },
    { role: 'assistant', content: '', id: msgId, streaming: true, sources: null, evalScores: null, evalLoading: false },
  ])
  setQuestion('')
  setIsAsking(true)
  setError(null)
  setSources([])

  try {
    const res = await fetch(`${API_BASE}/ask`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        question: userQuestion,
        conversation_history: conversationHistory.slice(-6),
      }),
    })

    if (!res.ok) {
      const data = await parseResponse(res)
      throw new Error(data.detail || 'Something went wrong')
    }

    const reader = res.body.getReader()
    const decoder = new TextDecoder()
    let fullAnswer = ''
    let finalSources = []
    let buffer = ''

    while (true) {
      const { done, value } = await reader.read()
      if (done) break

      buffer += decoder.decode(value, { stream: true })
      const lines = buffer.split('\n\n')
      buffer = lines.pop() // keep incomplete last chunk

      for (const line of lines) {
        if (!line.startsWith('data: ')) continue
        const payload = JSON.parse(line.slice(6))

        if (payload.error) throw new Error(payload.error)

        if (payload.done) {
          finalSources = payload.sources || []
        } else if (payload.token) {
          fullAnswer += payload.token
          setMessages((prev) =>
            prev.map((m) => (m.id === msgId ? { ...m, content: fullAnswer } : m))
          )
        }
      }
    }

    setMessages((prev) =>
      prev.map((m) =>
        m.id === msgId ? { ...m, streaming: false, sources: finalSources } : m
      )
    )
    setSources(finalSources)
    setConversationHistory((prev) => [
      ...prev,
      { role: 'user', content: userQuestion },
      { role: 'assistant', content: fullAnswer },
    ])
  } catch (err) {
    setError(err.message)
    setMessages((prev) =>
      prev.map((m) =>
        m.id === msgId ? { ...m, content: 'Error: ' + err.message, streaming: false } : m
      )
    )
  } finally {
    setIsAsking(false)
  }
}
```

- [ ] **Step 2: Verify streaming in the browser**

Start both backend and frontend. Upload a PDF, ask a question. You should see the assistant's answer appearing token by token instead of all at once. Ask a follow-up like "Can you elaborate on that?" — the model should maintain context.

- [ ] **Step 3: Commit**

```bash
git add frontend/src/App.jsx
git commit -m "feat: SSE streaming responses with conversation history"
```

---

## Task 6: Frontend — Eval handler + eval UI

**Files:**
- Modify: `frontend/src/App.jsx` (add `handleEval`, `EvalBadge`, and update messages JSX)

- [ ] **Step 1: Add `handleEval` function in `App.jsx`**

Add after `handleDeleteDoc`:

```js
const handleEval = async (msgId) => {
  const msgIndex = messages.findIndex((m) => m.id === msgId)
  if (msgIndex === -1) return
  const msg = messages[msgIndex]

  const userMsg = [...messages.slice(0, msgIndex)].reverse().find((m) => m.role === 'user')
  if (!userMsg) return

  setMessages((prev) =>
    prev.map((m) => (m.id === msgId ? { ...m, evalLoading: true } : m))
  )

  try {
    const res = await fetch(`${API_BASE}/eval`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        question: userMsg.content,
        answer: msg.content,
        sources: msg.sources || [],
      }),
    })
    const data = await parseResponse(res)
    if (!res.ok) throw new Error(data.detail || 'Eval failed')

    setMessages((prev) =>
      prev.map((m) =>
        m.id === msgId ? { ...m, evalScores: data, evalLoading: false } : m
      )
    )
  } catch (err) {
    setError(err.message)
    setMessages((prev) =>
      prev.map((m) => (m.id === msgId ? { ...m, evalLoading: false } : m))
    )
  }
}
```

- [ ] **Step 2: Add `EvalBadge` component**

Add directly before the `export default function App()` line:

```jsx
function EvalBadge({ label, score }) {
  const color = score >= 4 ? 'var(--success)' : score === 3 ? '#fbbf24' : 'var(--error-text)'
  return (
    <span className="eval-badge" style={{ color, borderColor: color }}>
      {label}: {score}/5
    </span>
  )
}
```

- [ ] **Step 3: Update messages map in JSX to show eval area**

In the `return` block, replace the existing messages map (the `{messages.map(...)}` block that renders `message-bubble-wrap` with just the bubble) with:

```jsx
{messages.map((msg, i) => (
  <div key={i} className={`message message-${msg.role}`}>
    <span className="message-avatar">{msg.role === 'user' ? '🧑' : '🤖'}</span>
    <div className="message-bubble-wrap">
      <div className="message-bubble">
        {msg.streaming && msg.content === '' ? (
          <span className="typing">
            <span className="dot" /><span className="dot" /><span className="dot" />
          </span>
        ) : (
          msg.content
        )}
      </div>
      {msg.role === 'assistant' && !msg.streaming && msg.content && (
        <div className="eval-area">
          {!msg.evalScores && (
            <button
              className="btn-eval"
              onClick={() => handleEval(msg.id)}
              disabled={msg.evalLoading}
            >
              {msg.evalLoading ? '⏳ Evaluating…' : '📊 Evaluate'}
            </button>
          )}
          {msg.evalScores && (
            <div className="eval-card">
              <EvalBadge label="Faithfulness" score={msg.evalScores.faithfulness} />
              <EvalBadge label="Ans. Relevance" score={msg.evalScores.answer_relevance} />
              <EvalBadge label="Ctx. Precision" score={msg.evalScores.context_precision} />
              <p className="eval-reasoning">{msg.evalScores.reasoning}</p>
            </div>
          )}
        </div>
      )}
    </div>
  </div>
))}
```

- [ ] **Step 4: Verify eval in the browser**

Ask a question. After the answer finishes streaming, click "📊 Evaluate" below the assistant bubble. You should see three colored score badges (Faithfulness, Ans. Relevance, Ctx. Precision) and a one-line reasoning appear. Green = 4–5, yellow = 3, red = 1–2.

- [ ] **Step 5: Commit**

```bash
git add frontend/src/App.jsx
git commit -m "feat: RAGAS-style eval UI with score badges per assistant message"
```

---

## Task 7: Docker deployment

**Files:**
- Create: `backend/Dockerfile`
- Create: `frontend/Dockerfile`
- Create: `frontend/nginx.conf`
- Create: `docker-compose.yml`
- Create: `.env.example`

- [ ] **Step 1: Create `backend/Dockerfile`**

```dockerfile
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

RUN mkdir -p data/uploads vectorstore

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

- [ ] **Step 2: Create `frontend/nginx.conf`**

```nginx
server {
    listen 80;

    # SSE-safe proxy: disable buffering so tokens reach the browser immediately
    location /api/ {
        proxy_pass         http://backend:8000/;
        proxy_set_header   Host $host;
        proxy_set_header   X-Real-IP $remote_addr;
        proxy_buffering    off;
        proxy_cache        off;
        proxy_set_header   Connection '';
        proxy_http_version 1.1;
    }

    # SPA fallback
    location / {
        root       /usr/share/nginx/html;
        index      index.html;
        try_files  $uri $uri/ /index.html;
    }
}
```

- [ ] **Step 3: Create `frontend/Dockerfile`**

```dockerfile
# ── Build ──
FROM node:20-slim AS builder
WORKDIR /app
COPY package*.json ./
RUN npm ci
COPY . .
ARG VITE_API_BASE=/api
RUN VITE_API_BASE=$VITE_API_BASE npm run build

# ── Serve ──
FROM nginx:alpine
COPY --from=builder /app/dist /usr/share/nginx/html
COPY nginx.conf /etc/nginx/conf.d/default.conf
EXPOSE 80
```

- [ ] **Step 4: Create `docker-compose.yml` at repo root**

```yaml
services:
  backend:
    build: ./backend
    ports:
      - "8000:8000"
    env_file: .env
    volumes:
      - ./backend/data:/app/data
      - hf_cache:/root/.cache/huggingface
      - vectorstore_data:/app/vectorstore

  frontend:
    build: ./frontend
    ports:
      - "3000:80"
    depends_on:
      - backend

volumes:
  hf_cache:
  vectorstore_data:
```

- [ ] **Step 5: Create `.env.example` at repo root**

```
OPENAI_API_KEY=sk-...your-key-here...
```

- [ ] **Step 6: Verify Docker build**

```bash
# From repo root — copy .env.example to .env and fill in your key first
copy .env.example .env

docker compose build
```

Expected: both services build successfully with no errors.

- [ ] **Step 7: Verify Docker run**

```bash
docker compose up
```

Open `http://localhost:3000` — the full app should work. Upload a PDF, ask a question, verify streaming, test eval. The vectorstore and uploads persist across `docker compose down` / `up` because they use named volumes.

- [ ] **Step 8: Commit**

```bash
git add backend/Dockerfile frontend/Dockerfile frontend/nginx.conf docker-compose.yml .env.example
git commit -m "feat: Docker deployment with SSE-safe nginx proxy and named volumes"
```

---

## Task 8: README update

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Add Quick Start section to README**

Insert after the `## Architecture` section and before `## RAG Flow`:

```markdown
## Quick Start (Docker)

The fastest way to run the app — no Python or Node setup needed.

**Prerequisites:** Docker Desktop running, an OpenAI API key.

```bash
# 1. Copy the env template and add your key
cp .env.example .env
# Edit .env and set OPENAI_API_KEY=sk-...

# 2. Build and start
docker compose up --build

# 3. Open the app
# http://localhost:3000
```

> **First run:** the HuggingFace embedding model (~90 MB) downloads automatically and is cached in a named Docker volume. Subsequent starts are instant.

---
```

- [ ] **Step 2: Update the feature list in README**

Add to the top of `README.md` (or update the existing description line):

```markdown
**Features:**
- Upload multiple PDFs and query across all of them
- Real-time streaming answers (SSE)
- Conversation memory — ask follow-up questions naturally
- RAGAS-style LLM-as-judge evaluation per answer (faithfulness, relevance, context precision)
- One-command Docker deployment
```

- [ ] **Step 3: Update the Tech Stack table**

Replace the existing Tech Stack table:

```markdown
| Layer      | Technology                              |
|------------|-----------------------------------------|
| Frontend   | React 18, Vite 5                        |
| Backend    | FastAPI, Uvicorn                        |
| LLM        | OpenAI gpt-4.1-nano via LangChain       |
| Embeddings | sentence-transformers/all-MiniLM-L6-v2  |
| Vector DB  | ChromaDB (local, persistent)            |
| PDF loader | PyPDFLoader (LangChain Community)       |
| Deployment | Docker, docker-compose, nginx           |
```

- [ ] **Step 4: Commit**

```bash
git add README.md
git commit -m "docs: update README with Quick Start, features, and updated tech stack"
```

---

## Final checklist

- [ ] Upload 2 PDFs — both appear in the sidebar, queries return results from both
- [ ] Ask a follow-up question ("What did you mean?") — LLM references prior context correctly
- [ ] Click Evaluate on an answer — three score badges appear with reasoning
- [ ] `docker compose up --build` — app runs at `http://localhost:3000`
- [ ] `docker compose down && docker compose up` — documents and vectorstore survive restart
