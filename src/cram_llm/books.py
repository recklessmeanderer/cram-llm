"""Book & Document Library + Zero-VRAM BM25 Retrieval for Grounded Research Chat.

Ingests `.txt`, `.md`, `.py`, and `.pdf` (via optional `pypdf`) files from a
local folder, chunks them with source/page citations, and retrieves the top-k
relevant passages using BM25 so your local Hybrid CRAM LLM can reference books
and codebases without consuming extra GPU VRAM.
"""

from __future__ import annotations

import json
import math
import re
import threading
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

_WORD_RE = re.compile(r"[a-zA-Z0-9_]+")


def _tokenize_bm25(text: str) -> list[str]:
    return [w.lower() for w in _WORD_RE.findall(text)]


@dataclass
class BookChunk:
    source: str
    location: str
    text: str
    tokens: list[str]


def _read_file_sections(path: Path) -> list[tuple[str, str]]:
    """Return list of (location_label, text) sections from a text, markdown, code, or PDF file."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise ImportError(
                "Reading PDF books requires `pypdf`. Install it with: uv add pypdf"
            ) from exc
        reader = PdfReader(str(path))
        sections: list[tuple[str, str]] = []
        for idx, page in enumerate(reader.pages, start=1):
            page_text = (page.extract_text() or "").strip()
            if page_text:
                # Strip lone UTF-16 surrogates (e.g. \ud835 from math/patent PDFs)
                page_text = page_text.encode("utf-8", errors="replace").decode("utf-8")
                sections.append((f"p.{idx}", page_text))
        return sections

    text = path.read_text(encoding="utf-8", errors="replace").strip()
    return [("full", text)] if text else []


def _split_words(text: str, chunk_words: int = 160, overlap_words: int = 32) -> list[str]:
    words = text.split()
    if not words:
        return []
    if len(words) <= chunk_words:
        return [" ".join(words)]
    step = max(1, chunk_words - overlap_words)
    chunks: list[str] = []
    for start in range(0, len(words), step):
        piece = words[start : start + chunk_words]
        if piece:
            chunks.append(" ".join(piece))
        if start + chunk_words >= len(words):
            break
    return chunks


class BookLibrary:
    """In-memory BM25 book/code retriever for grounded research chat."""

    SUPPORTED_EXTS = {".txt", ".md", ".py", ".pdf", ".rst", ".json"}

    def __init__(self, chunk_words: int = 160, overlap_words: int = 32) -> None:
        self.chunk_words = chunk_words
        self.overlap_words = overlap_words
        self.chunks: list[BookChunk] = []
        self._chunk_lens: list[int] = []
        self._postings: dict[str, list[tuple[int, int]]] = {}  # term -> [(chunk_idx, tf), ...]
        self._total_tokens: int = 0
        self._indexed_files: dict[str, tuple[int, int]] = {}  # str(path) -> (size, mtime_ns)
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self.chunks)

    def list_sources(self) -> list[tuple[str, int]]:
        """Return sorted list of (filename, chunk_count) across all indexed books."""
        with self._lock:
            counts = Counter(ch.source for ch in self.chunks)
        return sorted(counts.items(), key=lambda kv: kv[0].lower())

    def _index_chunks_locked(self, new_chunks: list[BookChunk]) -> None:
        """Incrementally add chunks to the inverted BM25 index in O(new_tokens) time."""
        base_idx = len(self.chunks)
        self.chunks.extend(new_chunks)
        for offset, ch in enumerate(new_chunks):
            c_idx = base_idx + offset
            dl = len(ch.tokens)
            self._chunk_lens.append(dl)
            self._total_tokens += dl
            for term, tf in Counter(ch.tokens).items():
                self._postings.setdefault(term, []).append((c_idx, tf))

    def save_cache(self, cache_path: str | Path) -> None:
        """Persist parsed book chunks and file signatures to disk for instant restarts."""
        out = Path(cache_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            payload = {
                "indexed_files": {k: list(v) for k, v in self._indexed_files.items()},
                "chunks": [
                    {"source": c.source, "location": c.location, "text": c.text}
                    for c in self.chunks
                ],
            }
        tmp = out.with_suffix(".tmp.json")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8", errors="replace")
        tmp.replace(out)

    def load_cache(self, cache_path: str | Path) -> int:
        """Restore cached book chunks from disk and build inverted index."""
        path = Path(cache_path)
        if not path.exists():
            return 0
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return 0
        loaded = [
            BookChunk(
                source=str(c["source"]),
                location=str(c["location"]),
                text=str(c["text"]),
                tokens=_tokenize_bm25(str(c["text"])),
            )
            for c in payload.get("chunks", [])
        ]
        with self._lock:
            self.chunks = []
            self._chunk_lens = []
            self._postings = {}
            self._total_tokens = 0
            self._indexed_files = {
                k: (int(v[0]), int(v[1])) for k, v in payload.get("indexed_files", {}).items()
            }
            self._index_chunks_locked(loaded)
            return len(self.chunks)

    def add_file(self, path: str | Path) -> int:
        """Ingest a single book/code/markdown file and return chunks added."""
        file_path = Path(path)
        if not file_path.exists():
            raise FileNotFoundError(f"Book file not found: {file_path}")
        sections = _read_file_sections(file_path)
        new_chunks: list[BookChunk] = []
        for loc, sec_text in sections:
            for idx, piece in enumerate(_split_words(sec_text, self.chunk_words, self.overlap_words)):
                label = loc if idx == 0 else f"{loc}#{idx + 1}"
                new_chunks.append(
                    BookChunk(
                        source=file_path.name,
                        location=label,
                        text=piece,
                        tokens=_tokenize_bm25(piece),
                    )
                )
        st = file_path.stat()
        with self._lock:
            self._index_chunks_locked(new_chunks)
            self._indexed_files[str(file_path)] = (st.st_size, st.st_mtime_ns)
        return len(new_chunks)

    def add_directory(
        self,
        directory: str | Path,
        max_file_mb: float = 25.0,
        cache_path: str | Path | None = None,
        progress_cb: Callable[[str], None] | None = None,
        on_new_file: Callable[[Path, int], None] | None = None,
    ) -> int:
        """Recursively ingest supported files, skipping oversized/corrupt PDFs and cached files."""
        root = Path(directory)
        if not root.exists():
            return 0
        max_bytes = int(max_file_mb * 1024 * 1024)
        candidates = [
            p
            for p in sorted(root.rglob("*"))
            if p.is_file() and p.suffix.lower() in self.SUPPORTED_EXTS
        ]
        total_added = 0
        skipped_large = 0
        failed = 0
        newly_parsed = 0

        for idx, path in enumerate(candidates, start=1):
            try:
                st = path.stat()
            except OSError:
                continue
            key = str(path)
            sig = (st.st_size, st.st_mtime_ns)
            if self._indexed_files.get(key) == sig:
                continue
            if max_bytes > 0 and st.st_size > max_bytes:
                skipped_large += 1
                with self._lock:
                    self._indexed_files[key] = sig
                continue
            try:
                added = self.add_file(path)
                total_added += added
                newly_parsed += 1
                if on_new_file and added > 0:
                    on_new_file(path, added)
                if progress_cb and (newly_parsed <= 5 or newly_parsed % 15 == 0):
                    progress_cb(
                        f"Indexed {idx}/{len(candidates)} ({path.name}: +{added} chunks | total={len(self.chunks)})"
                    )
                if cache_path and newly_parsed % 20 == 0:
                    self.save_cache(cache_path)
            except Exception as exc:
                failed += 1
                # Record failed file signature so we never repeatedly stall on corrupt/encrypted PDFs
                with self._lock:
                    self._indexed_files[key] = sig
                if progress_cb:
                    progress_cb(f"Skipped {idx}/{len(candidates)} {path.name} ({type(exc).__name__})")

        if cache_path and (newly_parsed > 0 or failed > 0 or skipped_large > 0):
            self.save_cache(cache_path)
        if progress_cb and (newly_parsed > 0 or failed > 0):
            progress_cb(
                f"Done: {len(self.chunks)} total chunks (+{total_added} new, "
                f"{skipped_large} skipped >{max_file_mb:.0f}MB, {failed} unreadable)"
            )
        return total_added

    def search(self, query: str, top_k: int = 3, k1: float = 1.5, b: float = 0.75) -> list[BookChunk]:
        """Return top-k chunks via filename match + Okapi BM25 (<5ms over 70K+ chunks)."""
        q_low = query.lower()
        q_terms = _tokenize_bm25(query)
        if not q_terms:
            return []

        scores: dict[int, float] = {}
        with self._lock:
            n_docs = len(self.chunks)
            if n_docs == 0:
                return []

            # 1. Direct filename match: if user names a specific book/file, pull its chunks directly
            direct_hits: list[BookChunk] = []
            seen_sources = {ch.source for ch in self.chunks}
            matched_sources = [
                src for src in seen_sources
                if len(src) >= 6 and (src.lower() in q_low or Path(src).stem.lower() in q_low)
            ]
            if matched_sources:
                matched_set = set(matched_sources)
                for ch in self.chunks:
                    if ch.source in matched_set:
                        direct_hits.append(ch)
                        if len(direct_hits) >= top_k:
                            return direct_hits

            # 2. Okapi BM25 over inverted index
            avg_dl = max(self._total_tokens / n_docs, 1.0)
            for term in set(q_terms):
                postings = self._postings.get(term)
                if not postings:
                    continue
                df = len(postings)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                for c_idx, tf in postings:
                    dl = self._chunk_lens[c_idx]
                    denom = tf + k1 * (1.0 - b + b * dl / avg_dl)
                    scores[c_idx] = scores.get(c_idx, 0.0) + idf * (tf * (k1 + 1.0)) / denom

            if not scores:
                return direct_hits
            top_ids = sorted(scores, key=lambda idx: scores[idx], reverse=True)[:top_k]
            return [self.chunks[idx] for idx in top_ids]

    def format_context(self, query: str, top_k: int = 3) -> str:
        """Retrieve top-k passages and format them as a `<|context|>` reference block."""
        hits = self.search(query, top_k=top_k)
        if not hits:
            return ""
        lines = ["<|context|>"]
        for ch in hits:
            lines.append(f"[{ch.source} | {ch.location}] {ch.text}")
        lines.append("")
        return "\n".join(lines)
