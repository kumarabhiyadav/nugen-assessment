"""System-level evaluation: does the *product* (retrieval + model) get the facts right?

Nugen's evaluation API scores a bare model on a benchmark. What we ship is retrieval +
model, so this scores the whole pipeline on the curated benchmark by key-fact recall:
the share of the reference answer's checkable facts (₹ amounts, percentages, section
numbers) that appear in the generated answer. It's crude but transparent and reproducible,
and it needs no LLM judge whose own errors would have to be audited.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from itax.nugen.client import NugenAPIError, NugenClient
from itax.rag.index import ActIndex
from itax.rag.service import TaxQA

_AMOUNT = re.compile(r"₹\s?([\d,]+)")
_PERCENT = re.compile(r"\b(\d+(?:\.\d+)?)\s?%")
_SECTION = re.compile(r"\bsections?\s+(\d{1,3})(?:\(\d+\))?", re.I)


def key_facts(reference: str) -> set[str]:
    facts = {f"₹{int(a.replace(',', ''))}" for a in _AMOUNT.findall(reference)}
    facts |= {f"{p}%" for p in _PERCENT.findall(reference)}
    facts |= {f"s{n}" for n in _SECTION.findall(reference)}
    return facts


def facts_in(answer: str) -> set[str]:
    norm = answer.replace("Rs.", "₹").replace("Rs ", "₹").replace("INR", "₹")
    found = {f"₹{int(a.replace(',', ''))}" for a in _AMOUNT.findall(norm)}
    # Bare numbers count as amounts too ("12,500" without the ₹ sign).
    found |= {
        f"₹{int(n.replace(',', ''))}"
        for n in re.findall(r"\b\d{1,3}(?:,\d{2,3})+\b|\b\d{4,}\b", norm)
    }
    found |= {f"{p}%" for p in _PERCENT.findall(norm)}
    found |= {f"s{n}" for n in _SECTION.findall(norm)}
    found |= {f"s{n}" for n in re.findall(r"\bs\.\s?(\d{1,3})\b", norm)}
    return found


@dataclass
class Row:
    sample: int
    question: str
    expected: list[str]
    found: list[str]
    recall: float
    confidence: float | None
    latency_ms: int
    answer: str


async def run(
    client: NugenClient,
    index: ActIndex,
    model_id: str,
    benchmark: Path,
    use_retrieval: bool,
) -> list[Row]:
    qa = TaxQA(client, model_id, index)
    rows: list[Row] = []
    for item in json.loads(await asyncio.to_thread(benchmark.read_text)):
        expected = key_facts(item["response"])
        if not expected:
            continue
        start = time.perf_counter()
        try:
            ans = await qa.answer(item["instruction"], use_retrieval=use_retrieval)
            text, conf = ans.answer, ans.confidence
        except NugenAPIError as exc:
            text, conf = f"<error {exc.status}>", None
        hit = expected & facts_in(text)
        rows.append(
            Row(
                sample=item["sample_num"],
                question=item["instruction"],
                expected=sorted(expected),
                found=sorted(hit),
                recall=len(hit) / len(expected),
                confidence=conf,
                latency_ms=round((time.perf_counter() - start) * 1000),
                answer=text,
            )
        )
    return rows


def summarise(rows: list[Row]) -> dict[str, float]:
    if not rows:
        return {"n": 0}
    confs = [r.confidence for r in rows if r.confidence is not None]
    return {
        "n": len(rows),
        "fact_recall": round(sum(r.recall for r in rows) / len(rows), 3),
        "fully_correct": round(sum(r.recall == 1.0 for r in rows) / len(rows), 3),
        "mean_confidence": round(sum(confs) / len(confs), 1) if confs else float("nan"),
        "p50_latency_ms": sorted(r.latency_ms for r in rows)[len(rows) // 2],
    }


def save(rows: list[Row], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([asdict(r) for r in rows], indent=2, ensure_ascii=False))
