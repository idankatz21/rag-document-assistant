# RAG Document Assistant

A full-stack Retrieval-Augmented Generation (RAG) application. Upload multiple PDFs and ask natural-language questions across all of them. Answers stream in real time, conversation memory lets you ask follow-ups naturally, and a built-in LLM-as-judge evaluator scores every answer on faithfulness, relevance, and context precision.

**Features:**
- Upload multiple PDFs and query across all of them
- Real-time streaming answers (SSE)
- Conversation memory — ask follow-up questions naturally
- RAGAS-style LLM-as-judge evaluation per answer (faithfulness, relevance, context precision)
- One-command Docker deployment

---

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

## Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                         React (Vite)                             │
│   Upload PDF → chat interface → displays answer + sources        │
└────────────────────────┬─────────────────────────────────────────┘
                         │  HTTP  (localhost:8000)
┌────────────────────────▼─────────────────────────────────────────┐
│                      FastAPI (Python)                            │
│                                                                  │
│  POST /upload   →  PyPDFLoader → RecursiveCharacterTextSplitter  │
│                    → HuggingFace Embeddings → ChromaDB           │
│                                                                  │
│  POST /ask      →  similarity_search_with_score (top-4 chunks)   │
│                    → RAG prompt → ChatOpenAI (gpt-5-nano)        │
│                    → structured JSON response                    │
│                                                                  │
│  GET  /health   →  status + currently indexed document           │
└──────────────────────────────────────────────────────────────────┘
                         │
          ┌──────────────┴──────────────┐
          │                             │
    ChromaDB (local)          HuggingFace (local)
    backend/vectorstore/   all-MiniLM-L6-v2 model
```

---

## RAG Flow

1. **Upload** — The PDF is saved to `backend/data/uploads/`.
2. **Load** — `PyPDFLoader` extracts text from every page, preserving page metadata.
3. **Chunk** — `RecursiveCharacterTextSplitter` splits the text into 1 000-character chunks with 200-character overlap so context is never cut abruptly at a boundary.
4. **Embed** — Each chunk is embedded locally with `sentence-transformers/all-MiniLM-L6-v2` (no API key required). Vectors are stored in **ChromaDB**.
5. **Query** — When the user asks a question, the question is embedded using the same model and the top-4 most similar chunks are retrieved from ChromaDB using cosine similarity.
6. **Generate** — The retrieved chunks are injected into a strict RAG prompt sent to `gpt-5-nano` via LangChain's `ChatOpenAI`. The model is instructed to answer **only** from the context; if the answer is absent it responds: _"I don't know based on the provided documents."_
7. **Return** — The API returns the answer plus structured source metadata (filename, page number, similarity score, chunk content).

---

## Project Structure

```
RAG2/
├── backend/
│   ├── main.py              # FastAPI app — all endpoints
│   ├── requirements.txt     # Python dependencies
│   ├── .env                 # API key (git-ignored)
│   ├── data/
│   │   └── uploads/         # Uploaded PDFs (git-ignored)
│   └── vectorstore/         # ChromaDB on-disk store (git-ignored)
├── frontend/
│   ├── index.html
│   ├── vite.config.js
│   ├── package.json
│   └── src/
│       ├── main.jsx
│       ├── App.jsx          # Main React component
│       └── App.css          # Dark modern styles
├── .gitignore
└── README.md
```

---

## Setup Instructions

### Prerequisites

- Python 3.10+
- Node.js 18+
- An OpenAI API key

---

### 1. Clone the repo

```bash
git clone <your-repo-url>
cd RAG2
```

---

### 2. Backend setup

```bash
cd backend

# Create and activate a virtual environment
python -m venv venv

# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---

### 3. Environment variables

Copy the template and fill in your key:

```bash
# backend/.env
OPENAI_API_KEY=sk-...your-key-here...
```

> The `.env` file is git-ignored. Never commit your API key.

---

### 4. Start the backend

```bash
# from the backend/ directory, with venv active
uvicorn main:app --reload --port 8000
```

The API will be available at `http://localhost:8000`.  
Visit `http://localhost:8000/docs` for the interactive Swagger UI.

---

### 5. Frontend setup & startup

```bash
cd frontend

# Install Node dependencies
npm install

# Start the dev server
npm run dev
```

The React app will open at `http://localhost:5173`.

---

## Using the App

1. Click **+ Upload PDF** and choose a PDF file.
2. Wait for the "Indexing…" state to complete. The document name appears in the header.
3. Type a question and press **Enter** or click **Ask**.
4. The assistant's answer appears in the chat. Retrieved source chunks appear in the right panel with their filename, page number, and similarity score.
5. Upload a new PDF at any time — the chat clears automatically and the vectorstore is rebuilt.

---

## API Reference

| Method | Endpoint  | Description                          |
|--------|-----------|--------------------------------------|
| GET    | /health   | Returns backend status + current doc |
| POST   | /upload   | Upload and index a PDF               |
| POST   | /ask      | Ask a question, get RAG answer       |

### POST /ask — request body

```json
{ "question": "What is the document about?" }
```

### POST /ask — response

```json
{
  "answer": "The document describes...",
  "sources": [
    {
      "content": "...retrieved chunk text...",
      "page": 3,
      "score": 0.2341,
      "source": "my-document.pdf"
    }
  ]
}
```

---

## Tech Stack

| Layer      | Technology                              |
|------------|-----------------------------------------|
| Frontend   | React 18, Vite 5                        |
| Backend    | FastAPI, Uvicorn                        |
| LLM        | OpenAI gpt-4.1-nano via LangChain       |
| Embeddings | sentence-transformers/all-MiniLM-L6-v2  |
| Vector DB  | ChromaDB (local, persistent)            |
| PDF loader | PyPDFLoader (LangChain Community)       |
| Deployment | Docker, docker-compose, nginx           |

---

## Example Screenshots

> _Add screenshots of the upload flow, chat interface, and sources panel here._

---

## Notes

- The embedding model (`all-MiniLM-L6-v2`) is downloaded automatically on first run (~90 MB). Subsequent runs use a local cache.
- The vectorstore is rebuilt from scratch each time a new PDF is uploaded.
- Only one document can be active at a time.
- PDFs and the vectorstore are excluded from git via `.gitignore`.
