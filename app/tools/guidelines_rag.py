"""Optional RAG store for indexing and querying repository CONTRIBUTING.md guidelines.

Uses ChromaDB when installed, with a lightweight pure-Python keyword-overlap fallback.
"""

import logging
import re

logger = logging.getLogger(__name__)

_WORD_RE = re.compile(r"[a-zA-Z0-9_]{3,}")


def chunk_markdown(text: str, max_chars: int = 800) -> list[str]:
    """Split markdown text by headings first, then pack/split paragraphs under max_chars."""
    if not text or not text.strip():
        return []

    sections = [
        s.strip()
        for s in re.split(r"(?=^#{1,3}\s)", text.strip(), flags=re.MULTILINE)
        if s.strip()
    ]
    chunks: list[str] = []

    for section in sections:
        if len(section) <= max_chars:
            chunks.append(section)
            continue

        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", section) if p.strip()]
        current: list[str] = []
        current_len = 0
        for para in paragraphs:
            if current and current_len + len(para) > max_chars:
                chunks.append("\n\n".join(current))
                current = [para]
                current_len = len(para)
            else:
                current.append(para)
                current_len += len(para)
        if current:
            chunks.append("\n\n".join(current))

    return chunks


class GuidelinesStore:
    """Indexes repository coding guidelines and retrieves relevant chunks."""

    def __init__(self) -> None:
        self._fallback_docs: dict[str, list[str]] = {}
        self._chroma_client = None
        try:
            import chromadb  # type: ignore[import-not-found]

            self._chroma_client = chromadb.Client()
        except Exception:
            logger.debug("ChromaDB unavailable; using in-memory keyword fallback for RAG.")

    @staticmethod
    def _collection_name(repo: str) -> str:
        safe = re.sub(r"[^a-zA-Z0-9_-]", "_", repo)
        return f"guidelines_{safe}"[:63]

    def index_text(self, repo: str, markdown_text: str) -> int:
        """Index CONTRIBUTING.md text for a repo and return the number of chunks."""
        chunks = chunk_markdown(markdown_text)
        if not chunks:
            return 0

        if self._chroma_client is not None:
            col = self._chroma_client.get_or_create_collection(self._collection_name(repo))
            ids = [f"{repo}_{idx}" for idx in range(len(chunks))]
            col.upsert(ids=ids, documents=chunks)
        else:
            self._fallback_docs[repo] = chunks

        return len(chunks)

    def query(self, repo: str, query_text: str, top_k: int = 3) -> list[str]:
        """Return up to top_k guideline chunks relevant to query_text."""
        if self._chroma_client is not None:
            try:
                col = self._chroma_client.get_collection(self._collection_name(repo))
                result = col.query(query_texts=[query_text[:1000]], n_results=top_k)
                docs = result.get("documents") or [[]]
                return list(docs[0])
            except Exception:
                return []

        chunks = self._fallback_docs.get(repo) or []
        if not chunks:
            return []

        query_terms = set(_WORD_RE.findall(query_text.lower()))
        scored = []
        for chunk in chunks:
            chunk_terms = set(_WORD_RE.findall(chunk.lower()))
            overlap = len(query_terms & chunk_terms)
            scored.append((overlap, chunk))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [chunk for _, chunk in scored[:top_k]]


guidelines_store = GuidelinesStore()
