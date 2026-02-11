from __future__ import annotations

"""SQLite storage and lexical retrieval layer for knowledge chunks."""

import os
import re
import sqlite3
from datetime import datetime, timezone
from typing import Iterable
from uuid import uuid4


class Database:
    def __init__(self, path: str) -> None:
        self.path = path

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def init(self) -> None:
        """Create tables and FTS index if they do not exist."""
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_type TEXT NOT NULL,
                    source TEXT NOT NULL,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    document_id INTEGER NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS chunk_fts USING fts5(
                    content,
                    tokenize='unicode61'
                );

                CREATE TABLE IF NOT EXISTS chat_sessions (
                    session_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chat_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    model_id TEXT,
                    retrieval_mode TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES chat_sessions(session_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_chat_messages_session_id
                ON chat_messages(session_id, id);
                """
            )

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _new_session_id() -> str:
        return uuid4().hex[:16]

    def add_document(
        self,
        source_type: str,
        source: str,
        title: str,
        chunks: Iterable[str],
    ) -> int:
        """Persist one document and all its text chunks."""
        created_at = datetime.now(timezone.utc).isoformat()
        chunk_list = [chunk.strip() for chunk in chunks if chunk and chunk.strip()]
        if not chunk_list:
            raise ValueError("No text chunks to insert.")

        with self._connect() as conn:
            cursor = conn.execute(
                "INSERT INTO documents (source_type, source, title, created_at) VALUES (?, ?, ?, ?)",
                (source_type, source, title, created_at),
            )
            document_id = int(cursor.lastrowid)

            for index, chunk in enumerate(chunk_list):
                chunk_cursor = conn.execute(
                    "INSERT INTO chunks (document_id, chunk_index, content) VALUES (?, ?, ?)",
                    (document_id, index, chunk),
                )
                chunk_id = int(chunk_cursor.lastrowid)
                conn.execute(
                    "INSERT INTO chunk_fts(rowid, content) VALUES (?, ?)",
                    (chunk_id, chunk),
                )

            conn.commit()
        return document_id

    def list_documents(self) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT d.id, d.title, d.source_type, d.source, d.created_at, COUNT(c.id) AS chunk_count
                FROM documents d
                LEFT JOIN chunks c ON c.document_id = d.id
                GROUP BY d.id
                ORDER BY d.id DESC
                """
            ).fetchall()

        return [dict(row) for row in rows]

    def list_all_chunks(self) -> list[dict]:
        """Return all chunks with document metadata for offline indexing."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    c.id AS chunk_id,
                    c.content AS content,
                    c.chunk_index AS chunk_index,
                    d.id AS document_id,
                    d.title AS title,
                    d.source AS source,
                    d.source_type AS source_type
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                ORDER BY c.id ASC
                """
            ).fetchall()

        return [dict(row) for row in rows]

    def ensure_chat_session(self, session_id: str | None, title: str = "新会话") -> str:
        key = (session_id or "").strip() or self._new_session_id()
        now = self._now_iso()

        with self._connect() as conn:
            existing = conn.execute(
                "SELECT session_id FROM chat_sessions WHERE session_id = ?",
                (key,),
            ).fetchone()
            if existing:
                conn.execute(
                    "UPDATE chat_sessions SET updated_at = ? WHERE session_id = ?",
                    (now, key),
                )
            else:
                conn.execute(
                    "INSERT INTO chat_sessions (session_id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
                    (key, title, now, now),
                )
            conn.commit()
        return key

    def add_chat_message(
        self,
        session_id: str,
        role: str,
        content: str,
        *,
        model_id: str | None = None,
        retrieval_mode: str | None = None,
    ) -> int:
        text = (content or "").strip()
        if not text:
            return 0

        key = self.ensure_chat_session(session_id)
        now = self._now_iso()

        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO chat_messages (session_id, role, content, model_id, retrieval_mode, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (key, role, text, model_id, retrieval_mode, now),
            )
            conn.execute(
                "UPDATE chat_sessions SET updated_at = ? WHERE session_id = ?",
                (now, key),
            )
            conn.commit()
            return int(cursor.lastrowid)

    def list_chat_sessions(self, limit: int = 30) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    s.session_id,
                    s.title,
                    s.created_at,
                    s.updated_at,
                    COUNT(m.id) AS message_count,
                    (
                        SELECT cm.content
                        FROM chat_messages cm
                        WHERE cm.session_id = s.session_id
                        ORDER BY cm.id DESC
                        LIMIT 1
                    ) AS last_preview,
                    (
                        SELECT cm.created_at
                        FROM chat_messages cm
                        WHERE cm.session_id = s.session_id
                        ORDER BY cm.id DESC
                        LIMIT 1
                    ) AS last_message_at
                FROM chat_sessions s
                LEFT JOIN chat_messages m ON m.session_id = s.session_id
                GROUP BY s.session_id
                ORDER BY COALESCE(last_message_at, s.updated_at) DESC
                LIMIT ?
                """,
                (max(limit, 1),),
            ).fetchall()

        return [dict(row) for row in rows]

    def list_chat_messages(self, session_id: str, limit: int = 100) -> list[dict]:
        key = (session_id or "").strip()
        if not key:
            return []

        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, session_id, role, content, model_id, retrieval_mode, created_at
                FROM chat_messages
                WHERE session_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (key, max(limit, 1)),
            ).fetchall()

        messages = [dict(row) for row in rows]
        messages.reverse()
        return messages

    def chat_message_count(self, session_id: str) -> int:
        key = (session_id or "").strip()
        if not key:
            return 0

        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(1) AS total FROM chat_messages WHERE session_id = ?",
                (key,),
            ).fetchone()

        if not row:
            return 0
        return int(row["total"])

    def get_chat_session(self, session_id: str) -> dict | None:
        key = (session_id or "").strip()
        if not key:
            return None

        with self._connect() as conn:
            row = conn.execute(
                "SELECT session_id, title, created_at, updated_at FROM chat_sessions WHERE session_id = ?",
                (key,),
            ).fetchone()

        return dict(row) if row else None

    def delete_document(self, document_id: int) -> bool:
        """Delete one document and clean its FTS rows."""
        with self._connect() as conn:
            chunk_ids = conn.execute(
                "SELECT id FROM chunks WHERE document_id = ?",
                (document_id,),
            ).fetchall()
            for row in chunk_ids:
                conn.execute("DELETE FROM chunk_fts WHERE rowid = ?", (row["id"],))

            cursor = conn.execute("DELETE FROM documents WHERE id = ?", (document_id,))
            conn.commit()
            return cursor.rowcount > 0

    @staticmethod
    def _tokenize_query(query: str) -> list[str]:
        """Tokenize for mixed Chinese/English matching."""
        tokens = [token for token in re.findall(r"[a-zA-Z0-9_]+", query.lower()) if len(token) >= 2]

        for block in re.findall(r"[\u4e00-\u9fff]+", query):
            if len(block) <= 2:
                tokens.append(block)
            else:
                # Overlapping 2-char windows improve Chinese recall with unicode61 tokenizer.
                tokens.extend(block[idx : idx + 2] for idx in range(len(block) - 1))

        deduped: list[str] = []
        seen: set[str] = set()
        for token in tokens:
            if token not in seen:
                seen.add(token)
                deduped.append(token)
        return deduped

    def search_chunks(self, query: str, top_k: int = 5) -> list[dict]:
        """Search chunks with FTS first, then LIKE fallback for resilience."""
        query = (query or "").strip()
        if not query:
            return []

        with self._connect() as conn:
            tokens = self._tokenize_query(query)
            fts_rows: list[sqlite3.Row] = []

            if tokens:
                fts_query = " OR ".join(tokens[:12])
                try:
                    fts_rows = conn.execute(
                        """
                        SELECT
                            c.id AS chunk_id,
                            c.content AS content,
                            c.chunk_index AS chunk_index,
                            d.id AS document_id,
                            d.title AS title,
                            d.source AS source,
                            d.source_type AS source_type,
                            bm25(chunk_fts) AS score
                        FROM chunk_fts
                        JOIN chunks c ON c.id = chunk_fts.rowid
                        JOIN documents d ON d.id = c.document_id
                        WHERE chunk_fts MATCH ?
                        ORDER BY score
                        LIMIT ?
                        """,
                        (fts_query, top_k),
                    ).fetchall()
                except sqlite3.OperationalError:
                    fts_rows = []

            if not fts_rows:
                if tokens:
                    like_clauses = " OR ".join(["c.content LIKE ?"] * len(tokens))
                    like_params = [f"%{token}%" for token in tokens]
                    fts_rows = conn.execute(
                        f"""
                        SELECT
                            c.id AS chunk_id,
                            c.content AS content,
                            c.chunk_index AS chunk_index,
                            d.id AS document_id,
                            d.title AS title,
                            d.source AS source,
                            d.source_type AS source_type,
                            0.0 AS score
                        FROM chunks c
                        JOIN documents d ON d.id = c.document_id
                        WHERE {like_clauses}
                        ORDER BY c.id DESC
                        LIMIT ?
                        """,
                        (*like_params, top_k),
                    ).fetchall()
                else:
                    fts_rows = conn.execute(
                        """
                        SELECT
                            c.id AS chunk_id,
                            c.content AS content,
                            c.chunk_index AS chunk_index,
                            d.id AS document_id,
                            d.title AS title,
                            d.source AS source,
                            d.source_type AS source_type,
                            0.0 AS score
                        FROM chunks c
                        JOIN documents d ON d.id = c.document_id
                        WHERE c.content LIKE ?
                        ORDER BY c.id DESC
                        LIMIT ?
                        """,
                        (f"%{query}%", top_k),
                    ).fetchall()

        return [dict(row) for row in fts_rows]
