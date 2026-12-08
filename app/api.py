"""
app/api.py
──────────
FastAPI production API — wraps the LangGraph agent.

Endpoints
─────────
  POST /ingest        upload a PDF and index it
  POST /query         ask a question, get an answer + sources
  GET  /health        liveness probe (required for cloud deploy)
  GET  /metrics       RAGAs evaluation scores (if run)

Run locally:
    uvicorn app.api:app --reload --port 8000
"""

from __future__ import annotations
import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from loguru import logger
from pydantic import BaseModel

from app.agent import ask
from ingestion.ingest import load_pdfs
from vectorstore.store import add_to_index


# ── App setup ────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Warm up the models at startup.

    Loading bge-m3 takes ~25 s on CPU. Doing it here means the first /ingest or
    /query does not have to pay that cost inside its own request timeout.
    Disable with WARMUP_ON_START=0.
    """
    if os.getenv("WARMUP_ON_START", "1").lower() in ("1", "true", "yes"):
        from embeddings.embedder import get_embedder, get_reranker

        t0 = time.time()
        logger.info("Warming up models …")
        try:
            get_embedder()
            get_reranker()
            logger.success(f"Models ready in {time.time() - t0:.1f}s")
        except Exception:
            logger.exception("Model warm-up failed — first request will be slow")
    yield


app = FastAPI(
    title="Agentic RAG Document Assistant",
    description=(
        "Production RAG API with hybrid retrieval, "
        "cross-encoder reranking, LangGraph agentic loop, "
        "and Corrective RAG (query rewriting + web fallback)."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DATA_DIR    = Path("data")
METRICS_FILE = Path("evaluation/latest_scores.json")
DATA_DIR.mkdir(exist_ok=True)


# ── Pydantic schemas ─────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    question:   str
    history:    Optional[List[dict]] = None   # [{"role": "user"|"assistant", "content": "..."}]


class SourceItem(BaseModel):
    text:   str
    source: str
    page:   int


class QueryResponse(BaseModel):
    answer:        str
    sources:       List[SourceItem]
    rewrite_count: int
    used_web:      bool
    latency_ms:    int


def _history_to_messages(history: Optional[List[dict]]) -> List[BaseMessage]:
    """
    Rebuild LangChain messages from the frontend's [{"role", "content"}] list.

    Without this the agent only ever sees the current question, so follow-ups
    such as "那第二条呢" have no antecedent to resolve against.
    """
    messages: List[BaseMessage] = []
    for item in history or []:
        if not isinstance(item, dict):
            continue
        content = str(item.get("content") or "").strip()
        if not content:
            continue
        role = str(item.get("role") or "").strip().lower()
        messages.append(
            AIMessage(content=content)
            if role in ("assistant", "ai")
            else HumanMessage(content=content)
        )
    return messages


# ── Routes ───────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    """Liveness probe — required for Docker/cloud deploy."""
    return {"status": "ok", "version": app.version}


@app.post("/ingest")
def ingest(file: UploadFile = File(...)):
    """
    Upload a PDF and add it to the vector index.

    Declared as a sync endpoint on purpose: FastAPI runs sync handlers in a
    worker thread, so a slow ingest does not freeze /health and /query for
    every other client. New chunks are appended incrementally — documents
    already in the index are not re-embedded.
    """
    t0 = time.time()

    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    dest = DATA_DIR / Path(file.filename).name
    content = file.file.read()
    dest.write_bytes(content)
    logger.info(f"Saved uploaded file: {dest} ({len(content) / 1024:.0f} KB)")

    try:
        t = time.time()
        chunks, metas = load_pdfs(DATA_DIR)
        logger.info(f"[ingest] parsed {len(chunks)} chunk(s) in {time.time() - t:.1f}s")

        t = time.time()
        stats = add_to_index(chunks, metas)
        logger.info(f"[ingest] indexed in {time.time() - t:.1f}s → {stats}")
    except Exception as e:
        logger.exception("Ingestion failed with full traceback")
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {e}")

    elapsed = int((time.time() - t0) * 1000)
    logger.success(f"[ingest] {file.filename} done in {elapsed} ms")

    return {
        "status":   "indexed",
        "filename": file.filename,
        "chunks":   stats["total"],
        "added":    stats["added"],
        "skipped":  stats["skipped"],
        "elapsed_ms": elapsed,
    }


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    """
    Ask a question. The LangGraph agent:
    1. Routes (documents vs LLM-only)
    2. Retrieves with hybrid FAISS+BM25
    3. Reranks with cross-encoder
    4. Grades relevance — rewrites query if needed (Corrective RAG)
    5. Falls back to web search if docs fail after max rewrites
    6. Generates a cited answer
    """
    t0 = time.time()
    try:
        result = ask(req.question, _history_to_messages(req.history))
    except FileNotFoundError:
        raise HTTPException(
            status_code=404,
            detail="No index found. Upload a PDF via POST /ingest first."
        )
    except Exception as e:
        logger.exception("Query failed with full traceback")
        raise HTTPException(status_code=500, detail=str(e))

    latency = int((time.time() - t0) * 1000)
    logger.info(f"Query answered in {latency}ms | rewrites={result['rewrite_count']}")

    return QueryResponse(
        answer        = result["answer"],
        sources       = [SourceItem(**s) for s in result["sources"]],
        rewrite_count = result["rewrite_count"],
        used_web      = result["used_web"],
        latency_ms    = latency,
    )


@app.get("/metrics")
def metrics():
    """Return latest RAGAs evaluation scores if available."""
    if METRICS_FILE.exists():
        return json.loads(METRICS_FILE.read_text())
    return {"detail": "No evaluation scores yet. Run: python -m evaluation.evaluate"}
