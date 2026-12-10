"""Paragraph-aware chunking with character overlap."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .corpus import Document
from .queries import LabeledQuery


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    text: str
    index: int

    @property
    def embed_text(self) -> str:
        return f"{self.title}\n{self.text}"


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def chunk_documents(
    documents: list[Document],
    *,
    chunk_size: int = 420,
    overlap: int = 60,
) -> list[Chunk]:
    """Greedy sentence packing into windows of roughly chunk_size characters."""
    chunks: list[Chunk] = []
    for doc in documents:
        sentences = _split_sentences(doc.text)
        if not sentences:
            continue
        buf: list[str] = []
        buf_len = 0
        index = 0

        for sent in sentences:
            extra = len(sent) + (1 if buf else 0)
            if buf and buf_len + extra > chunk_size:
                body = " ".join(buf).strip()
                if body:
                    chunks.append(
                        Chunk(
                            chunk_id=f"{doc.doc_id}#c{index}",
                            doc_id=doc.doc_id,
                            title=doc.title,
                            text=f"[SYNTHETIC] {body}",
                            index=index,
                        )
                    )
                    index += 1
                # overlap: keep trailing text from previous buffer
                joined = " ".join(buf)
                if overlap > 0 and len(joined) > overlap:
                    tail = joined[-overlap:]
                    # start at word boundary if possible
                    sp = tail.find(" ")
                    tail = tail[sp + 1 :] if sp >= 0 else tail
                    buf = [tail, sent] if tail else [sent]
                    buf_len = sum(len(x) for x in buf) + max(0, len(buf) - 1)
                else:
                    buf = [sent]
                    buf_len = len(sent)
            else:
                buf.append(sent)
                buf_len += extra
        if buf:
            body = " ".join(buf).strip()
            if body:
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc.doc_id}#c{index}",
                        doc_id=doc.doc_id,
                        title=doc.title,
                        text=f"[SYNTHETIC] {body}",
                        index=index,
                    )
                )
    return chunks


def resolve_relevance(
    queries: list[LabeledQuery],
    chunks: list[Chunk],
) -> dict[str, dict[str, int]]:
    """Map each query_id -> {chunk_id: grade} using expected docs and must_contain."""
    by_doc: dict[str, list[Chunk]] = {}
    for c in chunks:
        by_doc.setdefault(c.doc_id, []).append(c)

    out: dict[str, dict[str, int]] = {}
    for q in queries:
        if q.failure_case or not q.expected_docs:
            out[q.query_id] = {}
            continue
        rel: dict[str, int] = {}
        phrases = tuple(p.lower() for p in q.must_contain)
        for doc_id in q.expected_docs:
            candidates = by_doc.get(doc_id, [])
            matched = [
                c for c in candidates if not phrases or any(p in c.text.lower() for p in phrases)
            ]
            # If phrase filter emptied the list, fall back to all chunks of the doc
            # so recall labels stay tied to the intended document.
            use = matched or candidates
            for i, c in enumerate(use):
                # First matching chunk keeps full grade; others get grade-1 (min 1).
                g = q.grade if i == 0 else max(1, q.grade - 1)
                rel[c.chunk_id] = max(rel.get(c.chunk_id, 0), g)
        out[q.query_id] = rel
    return out
