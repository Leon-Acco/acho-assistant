from __future__ import annotations

"""Runtime configuration loader.

Environment values come from process env first; `.env` fills gaps for local runs.
"""

import os
from dataclasses import dataclass
from pathlib import Path


def _load_env_file() -> None:
    """Load `.env` keys only when they are not already present in os.environ."""
    env_path = Path(".env")
    if not env_path.exists():
        return

    for line in env_path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw or raw.startswith("#") or "=" not in raw:
            continue
        key, value = raw.split("=", 1)
        key = key.strip()
        value = value.strip().strip("\"'")
        if key and key not in os.environ:
            os.environ[key] = value


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    host: str
    port: int
    db_path: str
    chunk_size: int
    chunk_overlap: int
    top_k: int
    max_context_chars: int
    llm_provider: str
    default_model_id: str
    deepseek_base_url: str
    deepseek_api_key: str
    deepseek_model_chat: str
    deepseek_model_reasoner: str
    openai_base_url: str
    openai_api_key: str
    openai_model: str
    ollama_base_url: str
    ollama_model: str


def load_settings() -> Settings:
    _load_env_file()

    db_path = os.path.abspath(os.getenv("DB_PATH", "./data/kb.db"))
    chunk_size = max(_int_env("CHUNK_SIZE", 800), 200)
    chunk_overlap = max(min(_int_env("CHUNK_OVERLAP", 120), chunk_size - 1), 0)

    # DeepSeek key can intentionally reuse OPENAI_API_KEY for compatibility tooling.
    deepseek_api_key = os.getenv("DEEPSEEK_API_KEY", os.getenv("OPENAI_API_KEY", ""))

    return Settings(
        host=os.getenv("APP_HOST", "127.0.0.1"),
        port=_int_env("APP_PORT", 8000),
        db_path=db_path,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        top_k=max(_int_env("TOP_K", 5), 1),
        max_context_chars=max(_int_env("MAX_CONTEXT_CHARS", 6000), 1000),
        llm_provider=os.getenv("LLM_PROVIDER", "openai").strip().lower(),
        default_model_id=os.getenv("DEFAULT_MODEL_ID", "deepseek-chat").strip().lower(),
        deepseek_base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1").rstrip("/"),
        deepseek_api_key=deepseek_api_key,
        deepseek_model_chat=os.getenv("DEEPSEEK_MODEL_CHAT", "deepseek-chat"),
        deepseek_model_reasoner=os.getenv("DEEPSEEK_MODEL_REASONER", "deepseek-reasoner"),
        openai_base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/"),
        openai_api_key=os.getenv("OPENAI_API_KEY", ""),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/"),
        ollama_model=os.getenv("OLLAMA_MODEL", "qwen2.5:7b"),
    )


settings = load_settings()
