from __future__ import annotations

"""API request schema definitions."""

from typing import Literal

from pydantic import BaseModel, Field, HttpUrl


class UrlImportRequest(BaseModel):
    url: HttpUrl
    title: str | None = None


class ChatRequest(BaseModel):
    # top_k controls retrieval breadth; model_id controls runtime model routing.
    question: str = Field(min_length=1, max_length=4000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    model_id: str | None = Field(default=None, max_length=80)
    session_id: str | None = Field(default=None, max_length=80)
    retrieval_mode: Literal["hybrid", "offline", "online"] = "hybrid"


class IngestSessionRequest(BaseModel):
    title: str | None = Field(default=None, max_length=120)
