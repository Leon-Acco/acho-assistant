from __future__ import annotations

"""RAG retrieval service with offline and online chains.

Offline chain:
- Prebuild corpus-level BM25 index from local KB chunks.

Online chain:
- Expand user query with conversation context and run multi-query retrieval.

Hybrid chain:
- Fuse offline and online candidates, then rerank.
"""

import re
from dataclasses import dataclass
from threading import Lock
from typing import Any, Literal

from .db import Database

try:
    from langchain_community.retrievers import BM25Retriever
    from langchain_core.documents import Document

    LANGCHAIN_AVAILABLE = True
except Exception:  # pragma: no cover - fallback path when optional deps are missing
    BM25Retriever = None  # type: ignore[assignment]
    Document = Any  # type: ignore[assignment]
    LANGCHAIN_AVAILABLE = False


RetrievalMode = Literal["hybrid", "offline", "online"]


@dataclass
class RankedCandidate:
    item: dict
    fused_score: float


class LangChainRAGChain:
    def __init__(self, db: Database) -> None:
        self.db = db
        self._lock = Lock()
        self._offline_rows: dict[int, dict] = {}
        self._offline_retriever: Any = None
        self.refresh_offline_index()

    @staticmethod
    def _extract_keywords(text: str) -> list[str]:
        tokens = re.findall(r"[a-zA-Z0-9_]{2,}|[\u4e00-\u9fff]{2,}", text)
        seen: set[str] = set()
        deduped: list[str] = []
        for token in tokens:
            lowered = token.lower()
            if lowered in seen:
                continue
            seen.add(lowered)
            deduped.append(token)
        return deduped[:10]

    @staticmethod
    def _rrf_score(rank: int, k: int = 60) -> float:
        return 1.0 / (k + rank)

    @staticmethod
    def _normalize_query(text: str) -> str:
        return re.sub(r"[^\w\u4e00-\u9fff]+", " ", text).strip()

    @staticmethod
    def _dedupe_queries(queries: list[str]) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []
        for query in queries:
            key = query.lower().strip()
            if not key or key in seen:
                continue
            seen.add(key)
            out.append(query.strip())
        return out

    def _expand_queries(self, question: str) -> list[str]:
        base = question.strip()
        if not base:
            return []

        normalized = self._normalize_query(base)
        keywords = self._extract_keywords(base)

        candidates = [base]
        if normalized and normalized != base:
            candidates.append(normalized)
        if keywords:
            candidates.append(" ".join(keywords))
        if len(keywords) >= 3:
            candidates.append(" ".join(keywords[:3]))

        return self._dedupe_queries(candidates)

    def _build_online_queries(self, question: str, history: list[dict]) -> list[str]:
        queries = self._expand_queries(question)

        # Pull the most recent user intents to better resolve follow-up questions.
        recent_user_turns = [
            str(turn.get("content", "")).strip()
            for turn in history
            if str(turn.get("role", "")).lower() == "user"
        ]
        recent_user_turns = [turn for turn in recent_user_turns if turn][-2:]

        for prev in recent_user_turns:
            blended = self._normalize_query(f"{prev} {question}")
            if blended:
                queries.append(blended)

        return self._dedupe_queries(queries)

    def refresh_offline_index(self) -> dict:
        """Rebuild offline BM25 index from all local chunks."""
        try:
            rows = self.db.list_all_chunks()
        except Exception:
            # Startup can run before DB schema init; keep empty index and retry later.
            rows = []
        row_map = {int(row["chunk_id"]): row for row in rows}

        offline_retriever: Any = None
        if LANGCHAIN_AVAILABLE and BM25Retriever is not None and rows:
            documents = [
                Document(
                    page_content=str(row["content"]),
                    metadata={"chunk_id": int(row["chunk_id"]), "document_id": int(row["document_id"])},
                )
                for row in rows
            ]
            offline_retriever = BM25Retriever.from_documents(documents)

        with self._lock:
            self._offline_rows = row_map
            self._offline_retriever = offline_retriever

        return {
            "offline_chunk_count": len(row_map),
            "langchain_ready": LANGCHAIN_AVAILABLE,
            "offline_ready": bool(row_map),
        }

    def offline_status(self) -> dict:
        with self._lock:
            chunk_count = len(self._offline_rows)
            ready = chunk_count > 0
        return {
            "offline_chunk_count": chunk_count,
            "langchain_ready": LANGCHAIN_AVAILABLE,
            "offline_ready": ready,
        }

    def _recall_candidates(self, queries: list[str], per_query_limit: int) -> dict[int, RankedCandidate]:
        merged: dict[int, RankedCandidate] = {}

        for query_index, query in enumerate(queries):
            rows = self.db.search_chunks(query, top_k=per_query_limit)
            for rank, row in enumerate(rows, start=1):
                chunk_id = int(row["chunk_id"])
                weight = 1.0 if query_index == 0 else 0.86
                score = self._rrf_score(rank) * weight

                if chunk_id not in merged:
                    merged[chunk_id] = RankedCandidate(item=row, fused_score=0.0)

                merged[chunk_id].fused_score += score

        return merged

    def _bm25_rerank(self, question: str, candidates: dict[int, RankedCandidate], top_k: int) -> list[dict]:
        if not candidates:
            return []

        ordered = sorted(candidates.values(), key=lambda x: x.fused_score, reverse=True)
        shortlist = ordered[: max(top_k * 4, top_k)]

        if not LANGCHAIN_AVAILABLE or BM25Retriever is None:
            return [candidate.item for candidate in shortlist[:top_k]]

        docs = [
            Document(page_content=str(candidate.item["content"]), metadata={"chunk_id": int(candidate.item["chunk_id"])})
            for candidate in shortlist
        ]
        retriever = BM25Retriever.from_documents(docs)
        retriever.k = min(max(top_k * 2, top_k), len(docs))

        bm25_results = retriever.invoke(question)
        bm25_bonus: dict[int, float] = {}
        for rank, doc in enumerate(bm25_results, start=1):
            chunk_id = int(doc.metadata.get("chunk_id", -1))
            if chunk_id < 0:
                continue
            bm25_bonus[chunk_id] = self._rrf_score(rank, k=28)

        blended: list[tuple[float, dict]] = []
        for candidate in shortlist:
            chunk_id = int(candidate.item["chunk_id"])
            score = candidate.fused_score + bm25_bonus.get(chunk_id, 0.0)
            blended.append((score, candidate.item))

        blended.sort(key=lambda x: x[0], reverse=True)
        return [item for _, item in blended[:top_k]]

    def _retrieve_online(self, question: str, top_k: int, history: list[dict]) -> dict[str, Any]:
        queries = self._build_online_queries(question, history)
        if not queries:
            return {"engine": "online-empty", "queries": [], "contexts": []}

        candidates = self._recall_candidates(queries=queries, per_query_limit=max(top_k * 3, 8))
        contexts = self._bm25_rerank(question=question, candidates=candidates, top_k=top_k)

        return {
            "engine": "online-query-fusion",
            "queries": queries,
            "contexts": contexts,
        }

    def _retrieve_offline(self, question: str, top_k: int) -> dict[str, Any]:
        with self._lock:
            row_map = dict(self._offline_rows)
            retriever = self._offline_retriever

        if not row_map:
            return {
                "engine": "offline-empty",
                "queries": [question],
                "contexts": [],
            }

        # Fallback path when LangChain BM25 retriever is unavailable.
        if not LANGCHAIN_AVAILABLE or BM25Retriever is None or retriever is None:
            contexts = self.db.search_chunks(question, top_k=top_k)
            return {
                "engine": "offline-db-fallback",
                "queries": [question],
                "contexts": contexts,
            }

        retriever.k = min(max(top_k * 3, top_k), len(row_map))
        docs = retriever.invoke(question)

        contexts: list[dict] = []
        seen: set[int] = set()
        for doc in docs:
            chunk_id = int(doc.metadata.get("chunk_id", -1))
            if chunk_id < 0 or chunk_id in seen:
                continue
            row = row_map.get(chunk_id)
            if not row:
                continue
            seen.add(chunk_id)
            contexts.append(row)
            if len(contexts) >= top_k:
                break

        return {
            "engine": "offline-corpus-bm25",
            "queries": [question],
            "contexts": contexts,
        }

    def _merge_rank_lists(self, offline_rows: list[dict], online_rows: list[dict]) -> dict[int, RankedCandidate]:
        merged: dict[int, RankedCandidate] = {}

        for rank, row in enumerate(online_rows, start=1):
            chunk_id = int(row["chunk_id"])
            if chunk_id not in merged:
                merged[chunk_id] = RankedCandidate(item=row, fused_score=0.0)
            merged[chunk_id].fused_score += self._rrf_score(rank, k=45) * 1.0

        for rank, row in enumerate(offline_rows, start=1):
            chunk_id = int(row["chunk_id"])
            if chunk_id not in merged:
                merged[chunk_id] = RankedCandidate(item=row, fused_score=0.0)
            merged[chunk_id].fused_score += self._rrf_score(rank, k=45) * 0.82

        return merged

    def retrieve(
        self,
        question: str,
        top_k: int,
        *,
        history: list[dict] | None = None,
        mode: RetrievalMode = "hybrid",
    ) -> dict[str, Any]:
        question = question.strip()
        top_k = max(top_k, 1)
        history = history or []

        if mode == "offline":
            offline = self._retrieve_offline(question=question, top_k=top_k)
            return {
                "question": question,
                "top_k": top_k,
                "queries": offline.get("queries", []),
                "contexts": offline.get("contexts", []),
                "engine": offline.get("engine", "offline"),
                "mode": "offline",
            }

        if mode == "online":
            online = self._retrieve_online(question=question, top_k=top_k, history=history)
            return {
                "question": question,
                "top_k": top_k,
                "queries": online.get("queries", []),
                "contexts": online.get("contexts", []),
                "engine": online.get("engine", "online"),
                "mode": "online",
            }

        # Hybrid by default: combine offline and online evidence for better stability.
        offline = self._retrieve_offline(question=question, top_k=max(top_k * 2, top_k))
        online = self._retrieve_online(question=question, top_k=max(top_k * 2, top_k), history=history)

        merged = self._merge_rank_lists(
            offline_rows=offline.get("contexts", []),
            online_rows=online.get("contexts", []),
        )
        contexts = self._bm25_rerank(question=question, candidates=merged, top_k=top_k)

        queries = self._dedupe_queries([*(online.get("queries", []) or []), *(offline.get("queries", []) or [])])

        return {
            "question": question,
            "top_k": top_k,
            "queries": queries,
            "contexts": contexts,
            "engine": "hybrid-offline-online",
            "mode": "hybrid",
        }
