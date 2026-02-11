from __future__ import annotations

"""FastAPI entrypoint for the private assistant service.

This module wires together ingestion, retrieval (offline/online/hybrid),
model routing, session memory, and the web UI.
"""

from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .config import settings
from .db import Database
from .ingest import chunk_text, extract_from_upload, extract_from_url
from .llm import LLMClient
from .rag_chain import LangChainRAGChain
from .schemas import ChatRequest, IngestSessionRequest, UrlImportRequest

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="Private Knowledge Assistant", version="0.4.0")
db = Database(settings.db_path)
llm = LLMClient(settings)
rag_chain = LangChainRAGChain(db)


@app.on_event("startup")
def startup() -> None:
    """Initialize storage and build offline retrieval index before serving traffic."""
    db.init()
    rag_chain.refresh_offline_index()


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "llm_provider": settings.llm_provider,
        "default_model_id": llm.default_model_id,
        "db_path": settings.db_path,
        "retrieval": rag_chain.offline_status(),
    }


@app.get("/api/models")
def models() -> dict:
    return llm.list_models()


@app.get("/api/retrieval/status")
def retrieval_status() -> dict:
    """Inspect offline retrieval index build status."""
    return rag_chain.offline_status()


@app.post("/api/retrieval/rebuild")
def retrieval_rebuild() -> dict:
    """Manually rebuild offline retrieval index from current knowledge base."""
    return rag_chain.refresh_offline_index()


@app.get("/api/history/sessions")
def history_sessions(limit: int = 40) -> dict:
    """List recent chat sessions for history browsing."""
    return {"items": db.list_chat_sessions(limit=limit)}


@app.get("/api/history/sessions/{session_id}")
def history_session_detail(session_id: str, limit: int = 300) -> dict:
    """Return messages for one chat session."""
    session = db.get_chat_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    messages = db.list_chat_messages(session_id, limit=limit)
    return {
        "session": session,
        "messages": messages,
        "message_count": db.chat_message_count(session_id),
    }


@app.post("/api/history/sessions/{session_id}/ingest")
def history_session_ingest(session_id: str, payload: IngestSessionRequest) -> dict:
    """Convert one chat session into a knowledge document for long-term retrieval."""
    session = db.get_chat_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    messages = db.list_chat_messages(session_id, limit=5000)
    if not messages:
        raise HTTPException(status_code=400, detail="Session has no messages")

    lines: list[str] = []
    for msg in messages:
        created = str(msg.get("created_at", ""))
        role = str(msg.get("role", "")).lower()
        label = "用户" if role == "user" else "助理"
        content = str(msg.get("content", "")).strip()
        if not content:
            continue
        lines.append(f"[{created}] {label}: {content}")

    text = "\n\n".join(lines).strip()
    if not text:
        raise HTTPException(status_code=400, detail="Session messages are empty")

    title = (payload.title or "").strip()
    if not title:
        title = f"会话记录-{session_id}"

    chunks = chunk_text(text, settings.chunk_size, settings.chunk_overlap)
    document_id = db.add_document(
        source_type="chat_session",
        source=session_id,
        title=title,
        chunks=chunks,
    )
    retrieval = rag_chain.refresh_offline_index()

    return {
        "document_id": document_id,
        "title": title,
        "chunk_count": len(chunks),
        "retrieval": retrieval,
    }


@app.post("/api/import/files")
async def import_files(files: list[UploadFile] = File(...)) -> dict:
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded")

    imported: list[dict] = []
    failed: list[dict] = []

    for file in files:
        try:
            title, text = extract_from_upload(file)
            if not text:
                raise ValueError("File content is empty")

            chunks = chunk_text(text, settings.chunk_size, settings.chunk_overlap)
            document_id = db.add_document(
                source_type="file",
                source=file.filename or title,
                title=title,
                chunks=chunks,
            )
            imported.append(
                {
                    "document_id": document_id,
                    "title": title,
                    "chunk_count": len(chunks),
                }
            )
        except Exception as exc:
            failed.append(
                {
                    "filename": file.filename,
                    "error": str(exc),
                }
            )
        finally:
            await file.close()

    retrieval = rag_chain.refresh_offline_index() if imported else rag_chain.offline_status()
    return {"imported": imported, "failed": failed, "retrieval": retrieval}


@app.post("/api/import/url")
def import_url(payload: UrlImportRequest) -> dict:
    url = str(payload.url)
    title, text = extract_from_url(url)
    if payload.title:
        title = payload.title

    if not text:
        raise HTTPException(status_code=400, detail="URL content is empty")

    chunks = chunk_text(text, settings.chunk_size, settings.chunk_overlap)
    document_id = db.add_document(
        source_type="url",
        source=url,
        title=title,
        chunks=chunks,
    )

    retrieval = rag_chain.refresh_offline_index()
    return {
        "document_id": document_id,
        "title": title,
        "chunk_count": len(chunks),
        "retrieval": retrieval,
    }


@app.get("/api/documents")
def list_documents() -> dict:
    return {"items": db.list_documents()}


@app.delete("/api/documents/{document_id}")
def delete_document(document_id: int) -> dict:
    deleted = db.delete_document(document_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Document not found")

    retrieval = rag_chain.refresh_offline_index()
    return {"ok": True, "retrieval": retrieval}


@app.post("/api/chat")
def chat(payload: ChatRequest) -> dict:
    """Chat endpoint with retrieval-augmented generation and session history."""
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    session_id = db.ensure_chat_session(payload.session_id)
    history = db.list_chat_messages(session_id, limit=6)

    top_k = payload.top_k or settings.top_k
    retrieval = rag_chain.retrieve(
        question=question,
        top_k=top_k,
        history=history,
        mode=payload.retrieval_mode,
    )
    contexts = retrieval.get("contexts", [])

    llm_result = llm.answer(
        question,
        contexts,
        model_id=payload.model_id,
        history=history,
    )

    db.add_chat_message(
        session_id,
        "user",
        question,
        model_id=payload.model_id,
        retrieval_mode=payload.retrieval_mode,
    )
    db.add_chat_message(
        session_id,
        "assistant",
        llm_result["answer"],
        model_id=payload.model_id,
        retrieval_mode=payload.retrieval_mode,
    )

    sources = []
    for idx, item in enumerate(contexts, start=1):
        snippet = item["content"].strip().replace("\n", " ")
        if len(snippet) > 260:
            snippet = f"{snippet[:260]}..."
        sources.append(
            {
                "index": idx,
                "document_id": item["document_id"],
                "chunk_id": item["chunk_id"],
                "title": item["title"],
                "source": item["source"],
                "source_type": item["source_type"],
                "snippet": snippet,
            }
        )

    return {
        "session_id": session_id,
        "answer": llm_result["answer"],
        "model": llm_result["model"],
        "sources": sources,
        "matched_chunks": len(contexts),
        "retrieval": {
            "mode": retrieval.get("mode", payload.retrieval_mode),
            "engine": retrieval.get("engine", "unknown"),
            "queries": retrieval.get("queries", []),
            "offline_status": rag_chain.offline_status(),
        },
        "conversation_turns": db.chat_message_count(session_id),
    }


def run() -> None:
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=False,
    )


if __name__ == "__main__":
    run()
