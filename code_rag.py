"""Read-only understanding of the student's own Python project.

Files are parsed with `ast`, never imported and never executed — a project
folder can contain anything, and importing it to introspect it would run it.
Nothing here writes to the scanned folder either.

Each function, class and module becomes one indexed document carrying its
path and line number, so answers can point at `rag.py → DocumentStore.search`
instead of describing code in the abstract.
"""

from __future__ import annotations

import ast
import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator, Sequence

import chromadb
from chromadb.config import Settings as ChromaSettings

import prompts
from config import ensure_dirs, settings
from language import Language
from llm import LocalLLMInterface, Message

log = logging.getLogger(__name__)

SKIP_DIRS = {
    ".venv", "venv", "env", "__pycache__", ".git", ".idea", ".vscode",
    "node_modules", "build", "dist", ".mypy_cache", ".pytest_cache", "site-packages",
}
MAX_FILE_BYTES = 400_000


@dataclass
class Symbol:
    kind: str            # "module" | "function" | "class"
    name: str
    path: str            # relative to the project root
    lineno: int
    signature: str = ""
    doc: str = ""
    calls: list[str] = field(default_factory=list)
    body: str = ""

    @property
    def qualified(self) -> str:
        return f"{self.path} → {self.name}" if self.name else self.path

    def as_document(self) -> str:
        parts = [f"{self.kind} {self.name}".strip(), f"in {self.path}:{self.lineno}"]
        if self.signature:
            parts.append(self.signature)
        if self.doc:
            parts.append(self.doc)
        if self.calls:
            parts.append("calls: " + ", ".join(self.calls[:12]))
        # The body matters most for "where is X implemented" questions. Without
        # it, logic that lives inside an undocumented method is invisible to
        # retrieval — the SHA-256 dedupe in DocumentStore.index_pdf was.
        if self.body:
            parts.append(self.body)
        return "\n".join(parts)


@dataclass
class ScanResult:
    files: int = 0
    symbols: int = 0
    skipped: list[str] = field(default_factory=list)
    error: str | None = None


# --------------------------------------------------------------------------
# AST extraction
# --------------------------------------------------------------------------

def _signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    args = [a.arg for a in node.args.args]
    if node.args.vararg:
        args.append("*" + node.args.vararg.arg)
    args.extend(a.arg for a in node.args.kwonlyargs)
    if node.args.kwarg:
        args.append("**" + node.args.kwarg.arg)
    return f"{node.name}({', '.join(args)})"


def _body(source: str, node: ast.AST, limit: int = 900) -> str:
    """Source text of a node, minus its docstring (already indexed separately)."""
    try:
        segment = ast.get_source_segment(source, node) or ""
    except (ValueError, TypeError):
        return ""
    lines = [ln for ln in segment.splitlines() if ln.strip()]
    return "\n".join(lines)[:limit]


def _calls_in(node: ast.AST) -> list[str]:
    names: list[str] = []
    for child in ast.walk(node):
        if not isinstance(child, ast.Call):
            continue
        func = child.func
        if isinstance(func, ast.Name):
            names.append(func.id)
        elif isinstance(func, ast.Attribute):
            names.append(func.attr)
    # Preserve order, drop duplicates.
    return list(dict.fromkeys(names))


def parse_file(path: Path, root: Path) -> list[Symbol]:
    """Extract symbols from one file. Returns [] if it cannot be parsed."""
    try:
        source = path.read_text("utf-8", errors="replace")
        tree = ast.parse(source, filename=str(path))
    except (SyntaxError, OSError, ValueError) as exc:
        log.info("Skipping %s: %s", path, exc)
        return []

    relative = path.relative_to(root).as_posix()
    imports: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            imports.extend(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.append(node.module)

    symbols: list[Symbol] = [
        Symbol(
            kind="module", name=relative, path=relative, lineno=1,
            doc=(ast.get_docstring(tree) or "").strip()[:600],
            calls=imports[:20],
        )
    ]

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            symbols.append(Symbol(
                kind="function", name=node.name, path=relative, lineno=node.lineno,
                signature=_signature(node),
                doc=(ast.get_docstring(node) or "").strip()[:600],
                calls=_calls_in(node), body=_body(source, node),
            ))
        elif isinstance(node, ast.ClassDef):
            bases = [b.id for b in node.bases if isinstance(b, ast.Name)]
            methods = [
                m.name for m in node.body
                if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
            ]
            signature = f"class {node.name}({', '.join(bases)})" if bases \
                else f"class {node.name}"
            symbols.append(Symbol(
                kind="class", name=node.name, path=relative, lineno=node.lineno,
                signature=signature,
                doc=(ast.get_docstring(node) or "").strip()[:600],
                calls=methods, body=_body(source, node, limit=500),
            ))
            for method in node.body:
                if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    symbols.append(Symbol(
                        kind="function", name=f"{node.name}.{method.name}",
                        path=relative, lineno=method.lineno,
                        signature=_signature(method),
                        doc=(ast.get_docstring(method) or "").strip()[:400],
                        calls=_calls_in(method), body=_body(source, method),
                    ))
    return symbols


def walk_python_files(root: Path) -> Iterator[Path]:
    for path in sorted(root.rglob("*.py")):
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        try:
            if path.stat().st_size > MAX_FILE_BYTES:
                continue
        except OSError:
            continue
        yield path


# --------------------------------------------------------------------------
# Index + query
# --------------------------------------------------------------------------

class CodeIndex:
    """A separate Chroma collection so code never pollutes study-note search."""

    def __init__(self, embedder_source) -> None:
        ensure_dirs()
        self._embedder_source = embedder_source  # reuse the DocumentStore's model
        self._client = chromadb.PersistentClient(
            path=str(settings.chroma_dir),
            settings=ChromaSettings(anonymized_telemetry=False, allow_reset=True),
        )
        self._col = self._client.get_or_create_collection(
            name="code", metadata={"hnsw:space": "cosine"}
        )
        self.root: Path | None = None

    def count(self) -> int:
        return self._col.count()

    def scan(
        self,
        folder: str | Path,
        on_progress: Callable[[str, float], None] | None = None,
    ) -> ScanResult:
        root = Path(folder).expanduser().resolve()
        if not root.is_dir():
            return ScanResult(error=f"Folder nahi mila: {root}")

        def note(msg: str, frac: float = 0.0) -> None:
            if on_progress:
                on_progress(msg, frac)

        note("Finding Python files…", 0.02)
        files = list(walk_python_files(root))
        if not files:
            return ScanResult(error=f"{root} me koi .py file nahi mili.")

        symbols: list[Symbol] = []
        for i, path in enumerate(files):
            symbols.extend(parse_file(path, root))
            note(f"Parsing {path.name}", 0.02 + 0.28 * (i + 1) / len(files))

        if not symbols:
            return ScanResult(files=len(files), error="Koi symbol extract nahi hua.")

        self.reset()
        texts = [s.as_document() for s in symbols]
        note(f"Embedding {len(texts)} symbols…", 0.32)

        vectors: list[list[float]] = []
        embedder = self._embedder_source()
        batch = 32
        for start in range(0, len(texts), batch):
            vectors.extend(
                v.tolist() for v in embedder.embed(texts[start : start + batch])
            )
            note(
                f"Embedding {min(start + batch, len(texts))}/{len(texts)} symbols…",
                0.32 + 0.65 * min(start + batch, len(texts)) / len(texts),
            )

        digest = hashlib.sha1(str(root).encode()).hexdigest()[:10]
        self._col.add(
            ids=[f"{digest}-{i}" for i in range(len(symbols))],
            embeddings=vectors,
            documents=texts,
            metadatas=[
                {"path": s.path, "name": s.name, "kind": s.kind, "lineno": s.lineno}
                for s in symbols
            ],
        )
        self.root = root
        note("Done.", 1.0)
        return ScanResult(files=len(files), symbols=len(symbols))

    def search(self, query: str, k: int = 5) -> list[dict]:
        if self._col.count() == 0:
            return []
        embedder = self._embedder_source()
        try:
            vector = next(iter(embedder.query_embed(query))).tolist()
        except AttributeError:
            vector = next(iter(embedder.embed([query]))).tolist()

        result = self._col.query(
            query_embeddings=[vector],
            n_results=min(k, self._col.count()),
            include=["documents", "metadatas", "distances"],
        )
        docs = (result.get("documents") or [[]])[0]
        metas = (result.get("metadatas") or [[]])[0]
        dists = (result.get("distances") or [[]])[0]
        return [
            {**meta, "text": text, "score": round(1.0 - float(dist), 3)}
            for text, meta, dist in zip(docs, metas, dists)
        ]

    def reset(self) -> None:
        self._client.delete_collection("code")
        self._col = self._client.get_or_create_collection(
            name="code", metadata={"hnsw:space": "cosine"}
        )


class CodeExplainer:
    def __init__(self, llm: LocalLLMInterface, index: CodeIndex) -> None:
        self.llm = llm
        self.index = index

    def ask(
        self, question: str, lang: Language = Language.AUTO, k: int = 5
    ) -> tuple[list[dict], Iterator[str]]:
        hits = self.index.search(question, k=k)
        messages: list[Message] = [
            {"role": "system", "content": prompts.code_system(lang)},
            {"role": "user", "content": prompts.code_turn(question, hits)},
        ]
        return hits, self.llm.stream(messages)
