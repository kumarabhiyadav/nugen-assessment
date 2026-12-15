"""HTTP API over the Income-tax Act, 2025 expert model.

POST /v1/ask              grounded Q&A with citations (JSON, or SSE when stream=true)
POST /v1/notices/explain  paste a notice/intimation -> structured, cited explanation
POST /v1/tax/compare      deterministic old-vs-new regime maths + model explanation
GET  /v1/history          this browser session's past exchanges (MongoDB); DELETE clears
GET  /healthz /readyz     liveness / readiness (readiness = model is DEPLOYED)
GET  /                    single-page web app (static/index.html)

Every POST /v1/* call is rate limited per client IP (ITAX_RATE_LIMIT_PER_MIN, default 20/min)
because each one spends Nugen credits.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal

import structlog
from fastapi import FastAPI, Header, Query, Request, Response
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from itax.config import get_settings
from itax.logging import configure_logging
from itax.nugen.client import NugenAPIError, NugenClient
from itax.nugen.models import DeploymentStatus
from itax.pipeline.state import PipelineState
from itax.rag.service import TaxQA, trim_repetition
from itax.ratelimit import SlidingWindowLimiter, client_ip
from itax.store import HistoryStore, MemoryHistory, MongoHistory
from itax.tax.regime import TaxInput, compare

log = structlog.get_logger(__name__)
STATIC = Path(__file__).parent / "static"
SessionId = Annotated[str | None, Header(alias="x-session-id", max_length=64)]


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2_000)
    use_retrieval: bool = True
    stream: bool = False
    # "base" exists so reviewers can compare the aligned model with its base side by side.
    model: Literal["aligned", "base"] = "aligned"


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
    app.state.qa_base = TaxQA(client, s.base_model_id, app.state.qa.index)
    app.state.ready_cache = (0.0, False)
    app.state.limiter = SlidingWindowLimiter(s.rate_limit_per_min, 60.0)
    mongo_uri = s.mongodb_uri.get_secret_value() if s.mongodb_uri else ""
    store: HistoryStore = MongoHistory(mongo_uri, s.mongodb_db) if mongo_uri else MemoryHistory()
    await store.start()
    app.state.store = store
    log.info(
        "startup",
        model_id=model_id,
        passages=len(app.state.qa.index.passages),
        history=type(store).__name__,
        rate_limit_per_min=s.rate_limit_per_min,
    )
    yield
    await store.close()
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
            client=client_ip(request),
            ms=round((time.perf_counter() - start) * 1000),
        )
        structlog.contextvars.clear_contextvars()
    response.headers["x-request-id"] = rid
    return response


@app.middleware("http")
async def rate_limit(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    # Only calls that spend Nugen credits (POST /v1/*) count; history reads are free.
    if not request.url.path.startswith("/v1/") or request.method != "POST":
        return await call_next(request)
    limiter: SlidingWindowLimiter = request.app.state.limiter
    allowed, remaining, retry_after = limiter.check(client_ip(request))
    if not allowed:
        return JSONResponse(
            status_code=429,
            content={
                "error": "rate_limited",
                "detail": f"Limit is {limiter.limit} requests per minute. "
                f"Try again in {retry_after:.0f}s.",
            },
            headers={"Retry-After": str(max(1, round(retry_after)))},
        )
    response = await call_next(request)
    response.headers["x-ratelimit-limit"] = str(limiter.limit)
    response.headers["x-ratelimit-remaining"] = str(remaining)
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


async def _remember(
    request: Request,
    session_id: str | None,
    kind: str,
    req: dict[str, Any],
    resp: dict[str, Any],
) -> None:
    if session_id:
        store: HistoryStore = request.app.state.store
        await store.save(session_id, kind, req, resp, client_ip(request))


@app.post("/v1/ask", response_model=AskResponse)
async def ask(body: AskRequest, request: Request, session_id: SessionId = None) -> Any:
    qa: TaxQA = request.app.state.qa if body.model == "aligned" else request.app.state.qa_base
    if body.stream:

        async def sse() -> AsyncIterator[str]:
            start, tokens, final = time.perf_counter(), [], {}
            async for event in qa.stream(body.question, body.use_retrieval):
                if event["type"] == "token":
                    tokens.append(event["text"])
                elif event["type"] == "sources":
                    final["sources"] = event["sources"]
                elif event["type"] == "confidence":  # running score; keep the latest
                    final["confidence"] = event.get("confidence_score")
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
            await _remember(
                request,
                session_id,
                "ask",
                {"question": body.question, "model": body.model},
                {
                    "answer": trim_repetition("".join(tokens)),
                    "sources": final.get("sources", []),
                    "confidence": final.get("confidence"),
                    "model_id": qa.model_id,
                    "latency_ms": round((time.perf_counter() - start) * 1000),
                },
            )

        return StreamingResponse(
            sse(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"}
        )

    start = time.perf_counter()
    ans = await qa.answer(body.question, body.use_retrieval)
    out = AskResponse(
        answer=ans.answer,
        confidence=ans.confidence,
        sources=_sources(ans.sources),
        model_id=qa.model_id,
        latency_ms=round((time.perf_counter() - start) * 1000),
    )
    await _remember(
        request,
        session_id,
        "ask",
        {"question": body.question, "model": body.model},
        out.model_dump(mode="json"),
    )
    return out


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
async def explain_notice(
    body: NoticeRequest, request: Request, session_id: SessionId = None
) -> NoticeExplanation:
    qa: TaxQA = request.app.state.qa
    passages = await qa.retrieve(body.notice_text[:1_500])
    messages = qa._messages(NOTICE_PROMPT.format(notice=body.notice_text), passages)
    resp = await qa.client.chat(
        qa.model_id, messages, max_tokens=800, temperature=0.1, prompt_truncate_len=6000
    )
    parsed = _parse_json_object(resp.text)
    if parsed is None:
        out = NoticeExplanation(
            raw=trim_repetition(resp.text),
            confidence=resp.confidence_score,
            sources=_sources(passages),
        )
    else:
        fields = {k: v for k, v in parsed.items() if k in NoticeExplanation.model_fields}
        for key in ("documents_needed", "next_steps"):
            if isinstance(fields.get(key), str):
                fields[key] = [fields[key]]
            elif fields.get(key) is None:
                fields.pop(key, None)
        out = NoticeExplanation(
            **fields, confidence=resp.confidence_score, sources=_sources(passages)
        )
    await _remember(
        request,
        session_id,
        "notice",
        {"notice_text": body.notice_text},
        out.model_dump(mode="json"),
    )
    return out


@app.post("/v1/tax/compare")
async def tax_compare(
    body: CompareRequest, request: Request, session_id: SessionId = None
) -> dict[str, Any]:
    result = compare(body)
    if not body.explain:
        await _remember(request, session_id, "compare", body.model_dump(), result)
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
        result["explanation"] = trim_repetition(resp.text)
    except NugenAPIError as exc:  # numbers are still correct without the narrative
        log.warning("compare.explain_failed", error=str(exc))
        result["explanation"] = None
    await _remember(request, session_id, "compare", body.model_dump(), result)
    return result


@app.get("/v1/history")
async def history(
    request: Request,
    session_id: SessionId = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 30,
) -> dict[str, Any]:
    if not session_id:
        return {"items": []}
    store: HistoryStore = request.app.state.store
    items = await store.list(session_id, limit)
    for item in items:
        item["created_at"] = item["created_at"].isoformat()
    return {"items": items}


@app.delete("/v1/history")
async def clear_history(request: Request, session_id: SessionId = None) -> dict[str, int]:
    if not session_id:
        return {"deleted": 0}
    store: HistoryStore = request.app.state.store
    return {"deleted": await store.clear(session_id)}


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")
