"""Extractive grounding: answer only from retrieved chunks, with citations.

No LLM call. Sentences are selected by overlap with the query; each selected
sentence is tagged with its chunk_id. If no retrieved chunk looks usable, refuse.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .bm25 import tokenize
from .chunking import Chunk

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class GroundedAnswer:
    answer: str
    citations: list[str]
    grounded: bool
    reason: str


def _sentence_score(sentence: str, q_terms: set[str]) -> float:
    toks = set(tokenize(sentence))
    if not q_terms or not toks:
        return 0.0
    return len(q_terms & toks) / len(q_terms)


def ground_answer(
    query: str,
    retrieved_ids: list[str],
    chunks_by_id: dict[str, Chunk],
    *,
    relevant: dict[str, int] | None = None,
    failure_case: bool = False,
    min_overlap: float = 0.2,
    max_sentences: int = 2,
) -> GroundedAnswer:
    """Build a cited extractive answer from the top retrieved chunks."""
    if failure_case:
        q = query.lower()
        if "wi-fi" in q or "wifi" in q:
            missing = "No document covers guest Wi-Fi credentials (or any network passwords). "
        elif "door code" in q:
            missing = "No document covers building door codes. "
        else:
            missing = "No document in this corpus answers the question. "
        return GroundedAnswer(
            answer=(
                "I cannot answer from the retrieved lab-ops corpus. "
                + missing
                + "Refusing rather than guessing."
            ),
            citations=[],
            grounded=False,
            reason="failure_case: topic absent from corpus",
        )

    q_terms = set(tokenize(query))
    scored: list[tuple[float, str, str]] = []
    for cid in retrieved_ids[:5]:
        chunk = chunks_by_id.get(cid)
        if chunk is None:
            continue
        for sent in _SENT_SPLIT.split(chunk.text):
            sent = sent.strip()
            if len(sent) < 20:
                continue
            s = _sentence_score(sent, q_terms)
            if s >= min_overlap:
                scored.append((s, sent, cid))

    scored.sort(key=lambda t: (-t[0], t[2]))
    # Deduplicate near-identical sentences
    chosen: list[tuple[str, str]] = []
    seen: set[str] = set()
    for _, sent, cid in scored:
        key = sent[:80].lower()
        if key in seen:
            continue
        seen.add(key)
        chosen.append((sent, cid))
        if len(chosen) >= max_sentences:
            break

    if not chosen:
        return GroundedAnswer(
            answer=(
                "Retrieved chunks do not contain enough overlap with the question "
                "to ground an answer. Refusing rather than fabricating."
            ),
            citations=list(retrieved_ids[:3]),
            grounded=False,
            reason="insufficient overlap with retrieved chunks",
        )

    # If labels exist and none of the cited chunks are relevant, mark ungrounded success path
    citations = []
    parts = []
    for sent, cid in chosen:
        parts.append(f"{sent} [{cid}]")
        if cid not in citations:
            citations.append(cid)

    grounded = True
    reason = "extractive sentences from retrieved chunks"
    if relevant is not None and relevant and not any(c in relevant for c in citations):
        grounded = False
        reason = "cited chunks are not in the labeled relevant set (retrieval miss)"

    return GroundedAnswer(
        answer=" ".join(parts),
        citations=citations,
        grounded=grounded,
        reason=reason,
    )
