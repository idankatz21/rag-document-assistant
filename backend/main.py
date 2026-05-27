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


class QuestionRequest(BaseModel):
    question: str
    conversation_history: list[dict] = []


class EvalRequest(BaseModel):
    question: str
    answer: str
    sources: list[dict]


@app.get("/health")
def health():
    chunk_count = 0
    if vectorstore is not None:
        try:
            chunk_count = vectorstore._collection.count()
        except Exception:
            pass
    return {"status": "ok", "total_chunks": chunk_count}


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


@app.get("/documents")
def list_documents():
    if vectorstore is None:
        return {"documents": []}
    result = vectorstore.get(include=["metadatas"])
    counts = Counter(meta.get("source", "unknown") for meta in result["metadatas"])
    return {"documents": [{"name": k, "chunks": v} for k, v in sorted(counts.items())]}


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


EVAL_SYSTEM = """\
You are an expert evaluator for RAG (Retrieval-Augmented Generation) systems.
Score the response below on three dimensions, each 1-5:

- faithfulness (1-5): Every claim in the answer is supported by the context chunks. 5 = fully grounded, 1 = hallucinations or unsupported claims.
- answer_relevance (1-5): The answer directly addresses the question. 5 = completely on-topic, 1 = off-topic or evasive.
- context_precision (1-5): The retrieved chunks were relevant to answering the question. 5 = all chunks highly relevant, 1 = mostly irrelevant.

Respond with valid JSON only - no markdown, no explanation outside the JSON:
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
