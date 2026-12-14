"""Turn the Gazette PDF of the Income-tax Act, 2025 into clean plain-text knowledge files.

The Nugen developer edition only ingests plain text (>= 500 words per file), so we:
  1. extract text with `pdftotext` (falls back to pypdf),
  2. strip Gazette furniture (running headers, page numbers, Hindi masthead),
  3. split on CHAPTER / SCHEDULE boundaries, then on Part headings ("A.—Heads of income"),
  4. pack oversized parts into <= MAX_WORDS files on paragraph boundaries.

Every file starts with a provenance header so both the aligned model and the RAG layer
can cite "Income-tax Act, 2025 — Chapter IV, Part B (Salaries)".
"""

from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

MIN_WORDS = 500  # Nugen developer-edition floor
MAX_WORDS = 12_000

_NOISE = [
    re.compile(r"^\s*Sec\. 1\]\s*$"),
    re.compile(r"^\s*THE GAZETTE OF INDIA(\s+EXTRAORDINARY)?\s*$"),
    re.compile(r"^\s*\d*\s*EXTRAORDINARY\s*\d*\s*$"),
    re.compile(r"^\s*\d{1,3}\s*$"),  # page numbers
    re.compile(r"[ऀ-ॿ]"),  # Devanagari masthead lines
]
_DIVISION = re.compile(r"^(CHAPTER [IVXLC]+(?:-[A-Z])?|SCHEDULE [IVXLC]+)\s*$")
_PART = re.compile(r"^([A-H])\.—(.+)$")


@dataclass
class Section:
    division: str
    title: str
    part: str | None = None
    lines: list[str] = field(default_factory=list)

    @property
    def words(self) -> int:
        return sum(len(line.split()) for line in self.lines)


def extract_text(pdf: Path) -> str:
    if shutil.which("pdftotext"):
        out = subprocess.run(["pdftotext", str(pdf), "-"], capture_output=True, check=True)
        return out.stdout.decode("utf-8", "replace")
    from pypdf import PdfReader

    return "\n".join(page.extract_text() or "" for page in PdfReader(pdf).pages)


def clean_lines(text: str) -> list[str]:
    lines = [ln.rstrip() for ln in text.replace("\f", "\n").splitlines()]
    return [ln for ln in lines if not any(p.search(ln) for p in _NOISE)]


def split_divisions(lines: list[str]) -> list[Section]:
    preamble = Section("PRELIMINARY", "Enactment and arrangement")
    sections: list[Section] = [preamble]
    current = preamble
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if m := _DIVISION.match(line):
            title = next(
                (ln.strip() for ln in lines[i + 1 : i + 6] if ln.strip() and ln.strip()[0] != "("),
                "",
            )
            current = Section(m.group(1), title.title())
            sections.append(current)
        if (m := _PART.match(line)) and current is not preamble:
            current = Section(current.division, current.title, f"{m.group(1)}. {m.group(2)}")
            sections.append(current)
        current.lines.append(lines[i])
        i += 1
    return [s for s in sections if s.words]


def pack(section: Section) -> list[list[str]]:
    """Split a section into chunks of <= MAX_WORDS on blank-line boundaries."""
    chunks: list[list[str]] = [[]]
    count = 0
    for line in section.lines:
        n = len(line.split())
        if count + n > MAX_WORDS and not line.strip():
            chunks.append([])
            count = 0
        chunks[-1].append(line)
        count += n
    chunks = [c for c in chunks if c]
    if len(chunks) > 1 and sum(len(ln.split()) for ln in chunks[-1]) < MIN_WORDS:
        chunks[-2].extend(chunks.pop())
    return chunks


def merge_small(sections: list[Section]) -> list[Section]:
    """Fold sections below the 500-word floor into the preceding one (or the next, at the start)."""
    merged: list[Section] = []
    for s in sections:
        prev = merged[-1] if merged else None
        if prev and (s.words < MIN_WORDS or prev.words < MIN_WORDS):
            if prev.division == s.division:
                prev.part = " + ".join(p for p in (prev.part, s.part) if p) or None
            else:
                prev.title = f"{prev.title} + {s.division} ({s.title})"
                prev.part = None
            prev.lines.extend(s.lines)
            continue
        merged.append(s)
    return merged


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60]


def build(pdf: Path, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.txt"):
        old.unlink()

    sections = merge_small(split_divisions(clean_lines(extract_text(pdf))))
    written: list[Path] = []
    for idx, sec in enumerate(sections, 1):
        chunks = pack(sec)
        for part_no, chunk in enumerate(chunks, 1):
            label = f"{sec.division} — {sec.title}" + (f" — Part {sec.part}" if sec.part else "")
            if len(chunks) > 1:
                label += f" (segment {part_no}/{len(chunks)})"
            header = (
                f"Source: Income-tax Act, 2025 (Act No. 30 of 2025), in force from 1 April 2026\n"
                f"Location: {label}\n\n"
            )
            body = re.sub(r"\n{3,}", "\n\n", "\n".join(chunk)).strip()
            name = f"{idx:03d}-{slug(sec.division)}-{slug(sec.part or sec.title)}"
            if len(chunks) > 1:
                name += f"-{part_no}"
            path = out_dir / f"{name}.txt"
            path.write_text(header + body + "\n", encoding="utf-8")
            written.append(path)
    return written
