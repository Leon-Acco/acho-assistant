from __future__ import annotations

"""Ingestion utilities: parse files/URLs and split content into chunks."""

import io
import re
from pathlib import Path

import requests
from bs4 import BeautifulSoup
from fastapi import UploadFile
from pypdf import PdfReader

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    LANGCHAIN_SPLITTER_AVAILABLE = True
except Exception:  # pragma: no cover - fallback splitter path
    RecursiveCharacterTextSplitter = None  # type: ignore[assignment]
    LANGCHAIN_SPLITTER_AVAILABLE = False

TEXT_EXTENSIONS = {
    ".txt",
    ".md",
    ".markdown",
    ".log",
    ".csv",
    ".json",
    ".yaml",
    ".yml",
}


def normalize_text(text: str) -> str:
    if not text:
        return ""

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[\t\f\v]+", " ", text)
    text = re.sub(r"[ ]{2,}", " ", text)
    return text.strip()


def decode_text(data: bytes) -> str:
    # Cover common UTF and CJK encodings for personal notes.
    for encoding in ("utf-8", "utf-8-sig", "gb18030", "big5"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="ignore")


def extract_text_from_pdf(data: bytes) -> str:
    reader = PdfReader(io.BytesIO(data))
    pages: list[str] = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")
    return "\n".join(pages)


def extract_from_upload(upload_file: UploadFile) -> tuple[str, str]:
    filename = upload_file.filename or "uploaded.txt"
    suffix = Path(filename).suffix.lower()
    data = upload_file.file.read()

    if suffix in TEXT_EXTENSIONS:
        text = decode_text(data)
    elif suffix == ".pdf":
        text = extract_text_from_pdf(data)
    else:
        raise ValueError(f"Unsupported file type: {suffix}")

    title = Path(filename).name
    return title, normalize_text(text)


def extract_from_url(url: str) -> tuple[str, str]:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/121.0.0.0 Safari/537.36"
        )
    }
    response = requests.get(url, timeout=20, headers=headers)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")
    for node in soup(["script", "style", "noscript"]):
        node.extract()

    title = (soup.title.string or "").strip() if soup.title else ""
    if not title:
        title = url

    content = normalize_text(soup.get_text("\n", strip=True))
    return title, content


def _fallback_chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """Simple fixed-window splitter used when LangChain is unavailable."""
    if len(text) <= size:
        return [text]

    chunks: list[str] = []
    start = 0
    step = max(size - overlap, 1)

    while start < len(text):
        end = min(start + size, len(text))
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start += step

    return chunks


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """Chunk text with structure-aware splitting for better retrieval quality."""
    text = normalize_text(text)
    if not text:
        return []

    if LANGCHAIN_SPLITTER_AVAILABLE and RecursiveCharacterTextSplitter is not None:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=size,
            chunk_overlap=overlap,
            separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
            length_function=len,
            is_separator_regex=False,
        )
        parts = splitter.split_text(text)
        return [normalize_text(part) for part in parts if part and part.strip()]

    return _fallback_chunk_text(text, size, overlap)
