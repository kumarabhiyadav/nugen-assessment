"""Grounded Q&A: BM25 recall -> Nugen rerank (aligned model) -> aligned-model generation.

The aligned model already "thinks in" the Act; retrieval pins it to the exact statutory text
so every answer carries section-level citations, and the answer includes the model's
confidence score so the caller can route low-confidence answers to a human.
"""

from __future__ import annotations

import re
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import structlog

from itax.nugen.client import NugenAPIError, NugenClient
from itax.rag.index import ActIndex, Passage

log = structlog.get_logger(__name__)

SYSTEM_PROMPT = """You are an expert on India's Income-tax Act, 2025 (Act No. 30 of 2025), \
in force from 1 April 2026. It replaced the Income-tax Act, 1961; it uses a single "tax year" \
instead of "previous year"/"assessment year".

Rules:
- Answer from the statutory extracts provided. Cite sections as "section 156(2)".
- If the extracts do not cover the question, say so plainly; never invent section numbers, \
rates or limits.
- When the user cites a 1961 Act section (e.g. 80C, 143(1)), name the 2025 Act equivalent if \
the extracts show it.
- Show the arithmetic for any tax computation.
- Be concise. End with one line: "Not tax advice — verify against the Act and later Finance Acts."
"""


# Small aligned models can fall into repetition loops at low temperature; a little
# nucleus sampling plus a hard cap on answer length keeps them on track.
SAMPLING: dict[str, Any] = {"temperature": 0.4, "top_p": 0.9, "prompt_truncate_len": 6000}
_SENTENCE = re.compile(r"(?<=[.!?])\s+")
# Symbol stutter such as "—?—?—?—?—?"; must start with punctuation so "₹2400000" is safe.
_STUTTER = re.compile(r"([^\w\s][^\n]{0,7}?)\1{4,}")
_WINDOW = 40  # chars; normal prose and tables are >= ~60% letters/digits


def trim_repetition(text: str) -> str:
    """Cut degenerate output: symbol stutter, a run that is mostly punctuation, or a
    repeated sentence. Small aligned models sometimes collapse into "— (A)— (B)— (B)?"."""
    if m := _STUTTER.search(text):
        text = text[: m.start()]
    for i in range(0, max(0, len(text) - _WINDOW), 5):
        window = text[i : i + _WINDOW]
        if sum(c.isalnum() for c in window) / _WINDOW < 0.35:
            text = text[:i].rstrip(" -(?:;,\u2013\u2014")  # incl. en/em dashes
            break
    seen: set[str] = set()
    kept: list[str] = []
    for sentence in _SENTENCE.split(text.strip()):
        key = re.sub(r"\W+", " ", sentence.lower()).strip()
        if key and key in seen:
            break
        seen.add(key)
        kept.append(sentence)
    return " ".join(kept)


@dataclass
class Answer:
    answer: str
    sources: list[Passage] = field(default_factory=list)
    confidence: float | None = None
    usage: dict[str, int] | None = None


class TaxQA:
    def __init__(
        self,
        client: NugenClient,
        model_id: str,
        index: ActIndex,
        top_k: int = 4,
        recall_k: int = 20,
    ) -> None:
        self.client, self.model_id, self.index = client, model_id, index
        self.top_k, self.recall_k = top_k, recall_k

    @classmethod
    def from_corpus(cls, client: NugenClient, model_id: str, corpus_dir: Path) -> TaxQA:
        return cls(client, model_id, ActIndex.from_dir(corpus_dir))

    async def retrieve(self, question: str) -> list[Passage]:
        """BM25 recall, then reciprocal-rank fusion of BM25 order and the model's rerank.

        Fusion rather than "rerank wins": on a small aligned model the reranker is noisy, and
        a strong lexical hit (exact section/amount tokens) should not be discarded by it.
        """
        candidates = self.index.search(question, k=self.recall_k)
        pinned = self.index.pinned(question)[: self.top_k]
        # BM25 gets double weight: measured on the curated set, the aligned model's reranker
        # is noisy and was displacing exact statutory hits (e.g. s.156 for "12 lakh").
        fused = {i: 2 / (60 + i) for i in range(len(candidates))}
        try:
            ranked = await self.client.rerank(
                self.model_id, question, [p.text for p in candidates], top_n=len(candidates)
            )
            for rank, r in enumerate(ranked.results):
                fused[r.index] = fused.get(r.index, 0) + 1 / (60 + rank)
        except (NugenAPIError, TimeoutError) as exc:
            # Rerank is an optimisation, not a dependency: degrade to BM25 order.
            log.warning("rerank.fallback", error=str(exc))
        order = [candidates[i] for i in sorted(fused, key=fused.__getitem__, reverse=True)]
        # Sections the user named explicitly always survive.
        return list(dict.fromkeys([*pinned, *order]))[: self.top_k]

    def _messages(self, question: str, passages: list[Passage]) -> list[dict[str, Any]]:
        if not passages:
            return [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": question},
            ]
        context = "\n\n".join(f"[{i}] {p.citation}\n{p.text}" for i, p in enumerate(passages, 1))
        user = f"Statutory extracts:\n{context}\n\nQuestion: {question}"
        return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]

    async def answer(
        self, question: str, use_retrieval: bool = True, max_tokens: int = 450
    ) -> Answer:
        passages = await self.retrieve(question) if use_retrieval else []
        resp = await self.client.chat(
            self.model_id,
            self._messages(question, passages),
            max_tokens=max_tokens,
            **SAMPLING,
        )
        return Answer(
            answer=trim_repetition(resp.text),
            sources=passages,
            confidence=resp.confidence_score,
            usage=resp.usage.model_dump() if resp.usage else None,
        )

    async def stream(
        self, question: str, use_retrieval: bool = True, max_tokens: int = 450
    ) -> AsyncIterator[dict[str, Any]]:
        passages = await self.retrieve(question) if use_retrieval else []
        yield {
            "type": "sources",
            "sources": [{"id": p.id, "citation": p.citation} for p in passages],
        }
        async for event in self.client.chat_stream(
            self.model_id,
            self._messages(question, passages),
            max_tokens=max_tokens,
            **SAMPLING,
        ):
            if event.get("object") == "confidence":
                yield {"type": "confidence", **{k: v for k, v in event.items() if k != "object"}}
                continue
            for choice in event.get("choices") or []:
                if delta := (choice.get("delta") or {}).get("content"):
                    yield {"type": "token", "text": delta}
            if usage := event.get("usage"):
                yield {"type": "usage", "usage": usage}
        yield {"type": "done"}
