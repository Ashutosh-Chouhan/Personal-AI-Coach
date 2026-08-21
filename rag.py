"""PDF ingestion and retrieval.

Pipeline: PDF -> per-page text -> page-aware chunks -> fastembed vectors ->
ChromaDB (on disk). Retrieval returns the page range for every passage so the
tutor can cite honestly.

Re-indexing the same file is a no-op: we key on the SHA-256 of the file bytes
and keep a manifest, so a 150-page PDF is embedded exactly once.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Sequence

import chromadb
import pymupdf
from chromadb.config import Settings as ChromaSettings

from config import ensure_dirs, settings

log = logging.getLogger(__name__)

MANIFEST_NAME = "index_manifest.json"

_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_name(name: str) -> str:
    """Filesystem-safe version of an uploaded filename."""
    cleaned = _UNSAFE.sub("_", Path(name).name).strip("_") or "document"
    if not cleaned.lower().endswith(".pdf"):
        cleaned += ".pdf"
    return cleaned[:80]


@dataclass
class IndexResult:
    name: str
    pages: int
    chunks: int
    skipped: bool = False
    error: str | None = None


@dataclass
class Passage:
    text: str
    source: str
    page_start: int
    page_end: int
    score: float
    doc_id: str = ""  # SHA-256 of the file; the viewer needs it to open the PDF

    def as_dict(self) -> dict:
        return {
            "text": self.text,
            "source": self.source,
            "page_start": self.page_start,
            "page_end": self.page_end,
            "score": self.score,
            "doc_id": self.doc_id,
        }


# --------------------------------------------------------------------------
# Chunking
# --------------------------------------------------------------------------

def _hard_split(text: str, limit: int) -> list[str]:
    """Break an oversized paragraph on sentence boundaries, then on length."""
    if len(text) <= limit:
        return [text]
    sentences = re.split(r"(?<=[.!?])\s+", text)
    out: list[str] = []
    buf = ""
    for s in sentences:
        while len(s) > limit:  # a single monster "sentence" (tables, code)
            if buf:
                out.append(buf)
                buf = ""
            out.append(s[:limit])
            s = s[limit:]
        if len(buf) + len(s) + 1 > limit and buf:
            out.append(buf)
            buf = s
        else:
            buf = f"{buf} {s}".strip()
    if buf:
        out.append(buf)
    return out


def _highlight_fragments(texts: Sequence[str], limit: int = 8) -> list[str]:
    """Short search strings for `page.search_for`.

    Chunks are stored with whitespace collapsed, so searching a whole chunk
    against the raw page almost never matches. Sentence-sized fragments do.
    """
    fragments: list[str] = []
    for text in texts:
        for sentence in re.split(r"(?<=[.!?])\s+", text):
            sentence = sentence.strip()
            if len(sentence) < 30:
                continue
            fragments.append(sentence[:70])
            if len(fragments) >= limit:
                return fragments
    return fragments


def chunk_pages(
    pages: Sequence[tuple[int, str]],
    size: int | None = None,
    overlap: int | None = None,
) -> list[tuple[str, int, int]]:
    """Pack page text into (chunk, first_page, last_page) triples."""
    size = size or settings.chunk_size
    overlap = overlap or settings.chunk_overlap

    units: list[tuple[int, str]] = []
    for page_no, text in pages:
        for para in re.split(r"\n\s*\n", text):
            para = " ".join(para.split())
            if len(para) < 3:
                continue
            for piece in _hard_split(para, size):
                units.append((page_no, piece))

    chunks: list[tuple[str, int, int]] = []
    buf = ""
    first = last = 0

    for page_no, piece in units:
        if not buf:
            buf, first, last = piece, page_no, page_no
            continue
        if len(buf) + len(piece) + 1 > size:
            chunks.append((buf, first, last))
            tail = buf[-overlap:] if overlap else ""
            # The carried tail belongs to the page the buffer ended on.
            buf = f"{tail} {piece}".strip()
            first, last = last, page_no
        else:
            buf = f"{buf} {piece}"
            last = page_no

    if buf.strip():
        chunks.append((buf, first, last))
    return chunks


# --------------------------------------------------------------------------
# Store
# --------------------------------------------------------------------------

class DocumentStore:
    """Thin wrapper over ChromaDB + fastembed. One instance per app run."""

    def __init__(self, collection: str = "documents") -> None:
        ensure_dirs()
        self.collection_name = collection
        self._client = chromadb.PersistentClient(
            path=str(settings.chroma_dir),
            settings=ChromaSettings(anonymized_telemetry=False, allow_reset=True),
        )
        self._col = self._client.get_or_create_collection(
            name=collection, metadata={"hnsw:space": "cosine"}
        )
        self._embedder = None  # loaded on first use (downloads ~130 MB once)
        self._manifest_path = settings.cache_dir / f"{collection}_{MANIFEST_NAME}"

    # -- embedder ----------------------------------------------------------

    @property
    def embedder(self):
        if self._embedder is None:
            from fastembed import TextEmbedding  # local import: slow to load

            log.info("Loading embedding model %s", settings.embed_model)
            # Pin the cache into the project. fastembed defaults to the Windows
            # Temp dir, which gets cleared and forces a 130 MB re-download.
            model_dir = settings.cache_dir / "embed_model"
            model_dir.mkdir(parents=True, exist_ok=True)
            self._embedder = TextEmbedding(
                model_name=settings.embed_model, cache_dir=str(model_dir)
            )
        return self._embedder

    def _embed_docs(
        self,
        texts: Sequence[str],
        on_step: Callable[[int, int], None] | None = None,
        batch: int = 32,
    ) -> list[list[float]]:
        """Embed in batches so a 200-page book reports progress and never
        holds every intermediate array in RAM at once (8 GB machine)."""
        vectors: list[list[float]] = []
        total = len(texts)
        for start in range(0, total, batch):
            window = list(texts[start : start + batch])
            vectors.extend(v.tolist() for v in self.embedder.embed(window))
            if on_step:
                on_step(min(start + batch, total), total)
        return vectors

    def _embed_query(self, text: str) -> list[float]:
        # bge models want a retrieval prefix on queries; query_embed adds it.
        try:
            return next(iter(self.embedder.query_embed(text))).tolist()
        except AttributeError:
            return next(iter(self.embedder.embed([text]))).tolist()

    # -- manifest ----------------------------------------------------------

    def _manifest(self) -> dict:
        if self._manifest_path.exists():
            try:
                return json.loads(self._manifest_path.read_text("utf-8"))
            except json.JSONDecodeError:
                log.warning("Manifest corrupt, starting fresh")
        return {}

    def _save_manifest(self, data: dict) -> None:
        self._manifest_path.write_text(json.dumps(data, indent=2), "utf-8")

    def documents(self) -> list[dict]:
        return [{"hash": h, **meta} for h, meta in self._manifest().items()]

    # -- indexing ----------------------------------------------------------

    def index_pdf(
        self,
        data: bytes,
        name: str,
        on_progress: Callable[[str, float], None] | None = None,
    ) -> IndexResult:
        if not data:
            return IndexResult(
                name, 0, 0,
                error="File khaali aayi (0 bytes). Dobara upload karo.",
            )

        digest = hashlib.sha256(data).hexdigest()
        manifest = self._manifest()

        if digest in manifest:
            entry = manifest[digest]
            return IndexResult(name, entry["pages"], entry["chunks"], skipped=True)

        def note(msg: str, frac: float = 0.0) -> None:
            if on_progress:
                on_progress(msg, frac)

        try:
            note(f"Reading {name}…")
            with pymupdf.open(stream=data, filetype="pdf") as doc:
                pages = [(i + 1, page.get_text()) for i, page in enumerate(doc)]
        except Exception as exc:  # noqa: BLE001
            log.exception("PDF read failed for %s", name)
            return IndexResult(name, 0, 0, error=f"PDF padha nahi ja saka: {exc}")

        text_pages = [(n, t) for n, t in pages if t.strip()]
        if not text_pages:
            return IndexResult(
                name, len(pages), 0,
                error="Is PDF me koi selectable text nahi hai (scanned image "
                      "lagta hai). OCR wali PDF chahiye.",
            )

        note(f"Chunking {len(text_pages)} pages…", 0.05)
        chunks = chunk_pages(text_pages)
        if not chunks:
            return IndexResult(name, len(pages), 0, error="Koi chunk nahi bana.")

        texts = [c[0] for c in chunks]
        try:
            vectors = self._embed_docs(
                texts,
                on_step=lambda done, total: note(
                    f"Embedding {done}/{total} chunks…", 0.05 + 0.9 * done / total
                ),
            )
        except Exception as exc:  # noqa: BLE001
            log.exception("Embedding failed")
            return IndexResult(name, len(pages), 0, error=f"Embedding fail: {exc}")

        note("Saving to the vector store…", 0.97)

        self._col.add(
            ids=[f"{digest[:12]}-{i}" for i in range(len(chunks))],
            embeddings=vectors,
            documents=texts,
            metadatas=[
                {
                    "doc_id": digest,
                    "source": name,
                    "page_start": c[1],
                    "page_end": c[2],
                }
                for c in chunks
            ],
        )

        # Keep the original file: the side-by-side viewer renders pages from
        # it, so indexing alone is not enough.
        stored = settings.documents_dir / f"{digest[:12]}_{_safe_name(name)}"
        try:
            stored.write_bytes(data)
        except OSError as exc:
            log.warning("Could not store %s for the viewer: %s", name, exc)
            stored = None

        manifest[digest] = {
            "name": name,
            "pages": len(pages),
            "chunks": len(chunks),
            "path": str(stored) if stored else None,
            "indexed_at": datetime.now().isoformat(timespec="seconds"),
        }
        self._save_manifest(manifest)
        note("Done.", 1.0)
        return IndexResult(name, len(pages), len(chunks))

    # -- retrieval ---------------------------------------------------------

    def search(self, query: str, k: int | None = None) -> list[Passage]:
        k = k or settings.top_k
        if self._col.count() == 0:
            return []

        result = self._col.query(
            query_embeddings=[self._embed_query(query)],
            n_results=min(k, self._col.count()),
            include=["documents", "metadatas", "distances"],
        )

        docs = (result.get("documents") or [[]])[0]
        metas = (result.get("metadatas") or [[]])[0]
        dists = (result.get("distances") or [[]])[0]

        passages = []
        for text, meta, dist in zip(docs, metas, dists):
            passages.append(
                Passage(
                    text=text,
                    source=meta.get("source", "?"),
                    page_start=int(meta.get("page_start", 0)),
                    page_end=int(meta.get("page_end", 0)),
                    score=round(1.0 - float(dist), 3),  # cosine distance -> similarity
                    doc_id=meta.get("doc_id", ""),
                )
            )
        return passages

    # -- page rendering (for the side-by-side viewer) ----------------------

    def stored_path(self, doc_hash: str) -> Path | None:
        entry = self._manifest().get(doc_hash) or {}
        raw = entry.get("path")
        if not raw:
            return None
        path = Path(raw)
        return path if path.exists() else None

    def render_page(
        self,
        doc_hash: str,
        page_no: int,
        highlights: Sequence[str] = (),
        dpi: int = 110,
    ) -> tuple[bytes, int] | None:
        """Render one page to PNG. Returns (png bytes, total page count)."""
        path = self.stored_path(doc_hash)
        if path is None:
            return None
        try:
            with pymupdf.open(path) as doc:
                total = doc.page_count
                page_no = max(1, min(page_no, total))
                page = doc[page_no - 1]
                for fragment in _highlight_fragments(highlights):
                    for rect in page.search_for(fragment)[:6]:
                        page.add_highlight_annot(rect)
                png = page.get_pixmap(dpi=dpi).tobytes("png")
            return png, total
        except Exception as exc:  # noqa: BLE001
            log.warning("Page render failed for %s p.%s: %s", doc_hash, page_no, exc)
            return None

    # -- maintenance -------------------------------------------------------

    def delete(self, doc_hash: str) -> None:
        self._col.delete(where={"doc_id": doc_hash})
        manifest = self._manifest()
        entry = manifest.pop(doc_hash, None) or {}
        if entry.get("path"):
            Path(entry["path"]).unlink(missing_ok=True)
        self._save_manifest(manifest)

    def reset(self) -> None:
        for entry in self._manifest().values():
            if entry.get("path"):
                Path(entry["path"]).unlink(missing_ok=True)
        self._client.delete_collection(self.collection_name)
        self._col = self._client.get_or_create_collection(
            name=self.collection_name, metadata={"hnsw:space": "cosine"}
        )
        self._save_manifest({})

    def count(self) -> int:
        return self._col.count()
