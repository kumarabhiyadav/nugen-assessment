"""Section-level lexical index over the Act.

Why BM25 first: legal questions are full of exact tokens ("section 156", "₹ 60000",
"Schedule XV") that dense embeddings blur. BM25 gets cheap, high-recall candidates locally;
the aligned model's reranker then orders them semantically (see service.py).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from rank_bm25 import BM25Okapi

# A section starts at a line like "156. (1) An assesse..." or "123. An individual...".
_SECTION_START = re.compile(r"^(\d{1,3})\. (?=\(1\)|[A-Z“\"(])", re.M)
_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_MAX_WORDS = 450


@dataclass(frozen=True)
class Passage:
    id: str
    section: str | None
    location: str
    text: str

    @property
    def citation(self) -> str:
        sec = f"s.{self.section}" if self.section else "preamble"
        return f"Income-tax Act, 2025 {sec} ({self.location})"


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower().replace("₹", " rs "))


def _windows(words: list[str]) -> list[str]:
    if len(words) <= _MAX_WORDS:
        return [" ".join(words)]
    step = _MAX_WORDS - 50  # 50-word overlap so a proviso is never cut from its clause
    return [" ".join(words[i : i + _MAX_WORDS]) for i in range(0, len(words) - 50, step)]


def split_file(path: Path) -> list[Passage]:
    raw = path.read_text(encoding="utf-8")
    header, _, body = raw.partition("\n\n")
    location = next(
        (ln.split(": ", 1)[1] for ln in header.splitlines() if ln.startswith("Location:")),
        path.stem,
    )
    starts = [(m.start(), m.group(1)) for m in _SECTION_START.finditer(body)]
    spans: list[tuple[int, str | None]] = [(0, None), *starts]
    passages: list[Passage] = []
    for idx, (start, sec) in enumerate(spans):
        end = spans[idx + 1][0] if idx + 1 < len(spans) else len(body)
        words = body[start:end].split()
        if len(words) < 15:
            continue
        for w, chunk in enumerate(_windows(words)):
            passages.append(Passage(f"{path.stem}#{sec or 0}.{w}", sec, location, chunk))
    return passages


class ActIndex:
    def __init__(self, passages: list[Passage]) -> None:
        if not passages:
            raise ValueError("no passages to index")
        self.passages = passages
        self._bm25 = BM25Okapi([tokenize(p.text) for p in passages])
        self._by_section: dict[str, list[Passage]] = {}
        for p in passages:
            if p.section:
                self._by_section.setdefault(p.section, []).append(p)

    @classmethod
    def from_dir(cls, corpus_dir: Path) -> ActIndex:
        return cls([p for f in sorted(corpus_dir.glob("*.txt")) for p in split_file(f)])

    def search(self, query: str, k: int = 20) -> list[Passage]:
        scores = self._bm25.get_scores(tokenize(query))
        # Explicit "section 156" / "s. 156" mentions are pinned to the top.
        pinned = [
            p
            for n in re.findall(r"\b(?:section|sec\.?|s\.)\s*(\d{1,3})\b", query, re.I)
            for p in self._by_section.get(n, [])[:2]
        ]
        ranked = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
        out = list(dict.fromkeys(pinned))
        for i in ranked:
            if len(out) >= k:
                break
            if self.passages[i] not in out:
                out.append(self.passages[i])
        return out
