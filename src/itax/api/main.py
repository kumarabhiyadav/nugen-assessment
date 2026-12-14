"""HTTP API over the Income-tax Act, 2025 expert model.

POST /v1/ask              grounded Q&A with citations (JSON, or SSE when stream=true)
POST /v1/notices/explain  paste a notice/intimation -> structured, cited explanation
POST /v1/tax/compare      deterministic old-vs-new regime maths + model explanation
GET  /healthz /readyz     liveness / readiness (readiness = model is DEPLOYED)
"""

from __future__ import annotations

import json
import re
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any

import structlog
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from itax.config import get_settings
from itax.logging import configure_logging
from itax.nugen.client import NugenAPIError, NugenClient
from itax.nugen.models import DeploymentStatus
from itax.pipeline.state import PipelineState
from itax.rag.service import TaxQA
from itax.tax.regime import TaxInput, compare

log = structlog.get_logger(__name__)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2_000)
    use_retrieval: bool = True
    stream: bool = False


class Source(BaseModel):
    id: str
    citation: str
    excerpt: str


class AskResponse(BaseModel):
    answer: str
    confidence: float | None
    sources: list[Source]
    model_id: str
    latency_ms: int


class NoticeRequest(BaseModel):
    notice_text: str = Field(min_length=20, max_length=8_000)


class NoticeExplanation(BaseModel):
    notice_type: str | None = None
    governing_section: str | None = None
    plain_english_summary: str | None = None
    response_deadline: str | None = None
    documents_needed: list[str] = []
    next_steps: list[str] = []
    raw: str | None = None
    confidence: float | None = None
    sources: list[Source] = []


class CompareRequest(TaxInput):
    explain: bool = True


def _resolve_model_id() -> str:
    s = get_settings()
    if s.model_id:
        return s.model_id
    st = PipelineState.load(s.state_file)
    for rec in st.alignments.values():
        if rec.model_id:
            return rec.model_id
    raise RuntimeError("No model id: set ITAX_MODEL_ID or run `itax deploy`")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    s = get_settings()
    configure_logging(s.log_level)
    client = NugenClient(
        s.nugen_api_key.get_secret_value(), s.nugen_base_url, s.nugen_timeout_s, s.nugen_max_retries
    )
    model_id = _resolve_model_id()
    app.state.client = client
    app.state.qa = TaxQA.from_corpus(client, model_id, s.corpus_dir)
    app.state.ready_cache = (0.0, False)
    log.info("startup", model_id=model_id, passages=len(app.state.qa.index.passages))
    yield
    await client.aclose()


app = FastAPI(title="itax-copilot", version="0.1.0", lifespan=lifespan)


@app.middleware("http")
async def request_context(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
    structlog.contextvars.bind_contextvars(request_id=rid)
    start = time.perf_counter()
    try:
        response = await call_next(request)
    finally:
        log.info(
            "http",
            method=request.method,
            path=request.url.path,
            ms=round((time.perf_counter() - start) * 1000),
        )
        structlog.contextvars.clear_contextvars()
    response.headers["x-request-id"] = rid
    return response


@app.exception_handler(NugenAPIError)
async def nugen_error(_: Request, exc: NugenAPIError) -> JSONResponse:
    # Surface upstream rate limits as 429 so clients back off; everything else is a 502.
    status = 429 if exc.status == 429 else 503 if exc.status == 400 else 502
    return JSONResponse(
        status_code=status,
        content={"error": "upstream", "upstream_status": exc.status, "detail": exc.detail},
    )


def _sources(passages: list[Any]) -> list[Source]:
    return [Source(id=p.id, citation=p.citation, excerpt=p.text[:400]) for p in passages]


@app.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/readyz")
async def readyz(request: Request) -> JSONResponse:
    checked_at, ok = request.app.state.ready_cache
    if time.monotonic() - checked_at > 30:
        qa: TaxQA = request.app.state.qa
        try:
            st = await qa.client.deployment_status(qa.model_id)
            ok = st.status is DeploymentStatus.DEPLOYED
        except NugenAPIError:
            ok = False
        request.app.state.ready_cache = (time.monotonic(), ok)
    return JSONResponse({"ready": ok}, status_code=200 if ok else 503)


@app.post("/v1/ask", response_model=AskResponse)
async def ask(body: AskRequest, request: Request) -> Any:
    qa: TaxQA = request.app.state.qa
    if body.stream:

        async def sse() -> AsyncIterator[str]:
            async for event in qa.stream(body.question, body.use_retrieval):
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"

        return StreamingResponse(
            sse(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"}
        )

    start = time.perf_counter()
    ans = await qa.answer(body.question, body.use_retrieval)
    return AskResponse(
        answer=ans.answer,
        confidence=ans.confidence,
        sources=_sources(ans.sources),
        model_id=qa.model_id,
        latency_ms=round((time.perf_counter() - start) * 1000),
    )


NOTICE_PROMPT = """A taxpayer received the notice below. Using the statutory extracts, \
return ONLY a JSON object with keys: notice_type, governing_section (Income-tax Act, 2025 \
section; mention the 1961 Act equivalent if the notice cites it), plain_english_summary, \
response_deadline, \
documents_needed (list), next_steps (list). Use null where the notice and extracts are silent.

Notice:
\"\"\"{notice}\"\"\""""


def _parse_json_object(text: str) -> dict[str, Any] | None:
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        return None
    try:
        obj = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


@app.post("/v1/notices/explain", response_model=NoticeExplanation)
async def explain_notice(body: NoticeRequest, request: Request) -> NoticeExplanation:
    qa: TaxQA = request.app.state.qa
    passages = await qa.retrieve(body.notice_text[:1_500])
    messages = qa._messages(NOTICE_PROMPT.format(notice=body.notice_text), passages)
    resp = await qa.client.chat(
        qa.model_id, messages, max_tokens=800, temperature=0.1, prompt_truncate_len=6000
    )
    parsed = _parse_json_object(resp.text)
    if parsed is None:
        return NoticeExplanation(
            raw=resp.text, confidence=resp.confidence_score, sources=_sources(passages)
        )
    fields = {k: v for k, v in parsed.items() if k in NoticeExplanation.model_fields}
    for key in ("documents_needed", "next_steps"):
        if isinstance(fields.get(key), str):
            fields[key] = [fields[key]]
        elif fields.get(key) is None:
            fields.pop(key, None)
    return NoticeExplanation(**fields, confidence=resp.confidence_score, sources=_sources(passages))


@app.post("/v1/tax/compare")
async def tax_compare(body: CompareRequest, request: Request) -> dict[str, Any]:
    result = compare(body)
    if not body.explain:
        return result
    qa: TaxQA = request.app.state.qa
    prompt = (
        "Explain this old-vs-new regime comparison to the taxpayer in under 150 words. "
        "Do not recompute numbers; cite the sections named in the deduction labels.\n"
        + json.dumps(result, ensure_ascii=False)
    )
    try:
        resp = await qa.client.chat(
            qa.model_id, [{"role": "user", "content": prompt}], max_tokens=350, temperature=0.2
        )
        result["explanation"] = resp.text.strip()
    except NugenAPIError as exc:  # numbers are still correct without the narrative
        log.warning("compare.explain_failed", error=str(exc))
        result["explanation"] = None
    return result
