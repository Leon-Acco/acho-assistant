from __future__ import annotations

"""In-memory chat session store for online interaction context.

This keeps recent turns per session so retrieval/answering can use conversation history.
"""

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from threading import Lock
from uuid import uuid4


@dataclass(frozen=True)
class ChatTurn:
    role: str
    content: str
    created_at: str


class ConversationStore:
    def __init__(self, max_turns: int = 20) -> None:
        self.max_turns = max(max_turns, 4)
        self._sessions: dict[str, deque[ChatTurn]] = {}
        self._lock = Lock()

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _new_session_id() -> str:
        return uuid4().hex[:16]

    def ensure_session(self, session_id: str | None) -> str:
        key = (session_id or "").strip()
        if not key:
            key = self._new_session_id()

        with self._lock:
            if key not in self._sessions:
                self._sessions[key] = deque(maxlen=self.max_turns)

        return key

    def add_turn(self, session_id: str, role: str, content: str) -> None:
        if not content:
            return

        key = self.ensure_session(session_id)
        turn = ChatTurn(role=role, content=content.strip(), created_at=self._now_iso())

        with self._lock:
            self._sessions[key].append(turn)

    def recent_turns(self, session_id: str, limit: int = 6) -> list[dict]:
        key = self.ensure_session(session_id)

        with self._lock:
            turns = list(self._sessions.get(key, deque()))

        sliced = turns[-max(limit, 1) :]
        return [
            {
                "role": turn.role,
                "content": turn.content,
                "created_at": turn.created_at,
            }
            for turn in sliced
        ]

    def session_size(self, session_id: str) -> int:
        key = self.ensure_session(session_id)
        with self._lock:
            return len(self._sessions.get(key, deque()))
