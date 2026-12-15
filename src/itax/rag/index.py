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
        sec = f" s.{self.section}" if self.section else ""
        return f"Income-tax Act, 2025{sec} ({self.location})"


# Words in nearly every question ("under the Income-tax Act, 2025 ...") that otherwise drag
# the long repeal-and-savings section (s.536) to the top of every result list.
QUERY_STOPWORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "of",
        "to",
        "in",
        "on",
        "for",
        "under",
        "is",
        "are",
        "what",
        "which",
        "how",
        "does",
        "do",
        "my",
        "i",
        "and",
        "or",
        "as",
        "by",
        "with",
        "income",
        "tax",
        "act",
        "2025",
        "1961",
        "section",
        "sections",
    }
)


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower().replace("₹", " rs "))


_NUM_WORDS = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
    "twenty",
]
# Lay phrasing -> the Act's vocabulary.
_SYNONYMS = {
    r"\btax[- ]?free\b|\bno tax\b|\bzero tax\b": "rebate",
    r"\bhome[- ]?loan\b|\bhousing loan\b": "borrowed capital interest",
    r"\bitr\b": "return of income",
    r"\bmediclaim\b": "health insurance",
}


def expand_query(text: str) -> str:
    """'12 lakh' -> also 'twelve lakh 1200000' (the Act writes both); lay terms -> statute terms."""
    extra: list[str] = []
    for num in re.findall(r"(\d+(?:\.\d+)?)\s*(?:lakh|lac|l)\b", text, re.I):
        n = float(num)
        extra.append(str(int(n * 100_000)))
        if n.is_integer() and int(n) < len(_NUM_WORDS):
            extra.append(f"{_NUM_WORDS[int(n)]} lakh")
    for pattern, replacement in _SYNONYMS.items():
        if re.search(pattern, text, re.I):
            extra.append(replacement)
    return " ".join([text, *extra])


def query_tokens(text: str) -> list[str]:
    toks = tokenize(expand_query(text))
    return [t for t in toks if t not in QUERY_STOPWORDS] or toks


def _windows(words: list[str]) -> list[str]:
    if len(words) <= _MAX_WORDS:
        return [" ".join(words)]
    step = _MAX_WORDS - 50  # 50-word overlap so a proviso is never cut from its clause
    return [" ".join(words[i : i + _MAX_WORDS]) for i in range(0, len(words) - 50, step)]


_MAX_SECTION_GAP = 15

# 1961 Act -> 2025 Act, for the provisions individuals ask about most. Each pair was checked
# against the Gazette text (subject matter and limits), not copied from a secondary table.
OLD_TO_NEW: dict[str, str] = {
    "80C": "123",  # Schedule XV savings, ₹1.5 lakh
    "80D": "126",  # health insurance
    "80U": "154",  # disability
    "87A": "156",  # rebate
    "143(1)": "270",  # processing of return / intimation
    "139": "263",  # return of income
    "16": "19",  # deductions from salary (standard deduction)
    "24": "22",  # deductions from house property
    "112A": "198",  # LTCG on listed equity
    "112": "197",  # LTCG
    "115BAC": "202",  # new tax regime
}


def split_file(path: Path, after: int = 0) -> list[Passage]:
    """Split one corpus file at section starts.

    `after` is the last section number seen in earlier files. Sections run 1..536 in order,
    so a candidate is only accepted if it moves forward by a small step; this rejects table
    rows ("8. Nil") and Schedule item numbers that also look like "NNN. ".
    """
    raw = path.read_text(encoding="utf-8")
    header, _, body = raw.partition("\n\n")
    location = next(
        (ln.split(": ", 1)[1] for ln in header.splitlines() if ln.startswith("Location:")),
        path.stem,
    )
    starts: list[tuple[int, str]] = []
    for m in _SECTION_START.finditer(body):
        n = int(m.group(1))
        if (after == 0 and not starts) or after < n <= after + _MAX_SECTION_GAP:
            starts.append((m.start(), m.group(1)))
            after = n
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
        passages: list[Passage] = []
        last = 0
        for f in sorted(corpus_dir.glob("*.txt")):
            file_passages = split_file(f, after=last)
            passages.extend(file_passages)
            last = max([last, *(int(p.section) for p in file_passages if p.section)])
        return cls(passages)

    def pinned(self, query: str) -> list[Passage]:
        """Passages for sections the query names: "section 156", "s. 123", or a 1961 number."""
        found = [
            new
            for old, new in OLD_TO_NEW.items()
            if re.search(rf"(?<![\w(]){re.escape(old)}(?![\w])", query, re.I)
        ]
        found += re.findall(r"\b(?:section|sec\.?|s\.)\s*(\d{1,3})\b(?![A-Z(])", query)
        return list(dict.fromkeys(p for n in found for p in self._by_section.get(n, [])[:2]))

    def search(self, query: str, k: int = 20) -> list[Passage]:
        scores = self._bm25.get_scores(query_tokens(query))
        pinned = self.pinned(query)
        ranked = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
        out = list(dict.fromkeys(pinned))
        for i in ranked:
            if len(out) >= k:
                break
            if self.passages[i] not in out:
                out.append(self.passages[i])
        return out
