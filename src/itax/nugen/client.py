"""Async client for the Nugen v3 API.

Design notes
- One pooled `httpx.AsyncClient` per process; callers use it as an async context manager.
- Retries with exponential backoff + full jitter on 429 / 5xx / transport errors, and
  honours `Retry-After` (base models are rate limited to 10 req/min).
- Non-retryable errors surface as `NugenAPIError` carrying status and the server's `detail`,
  so the pipeline can branch on e.g. 409 "already deployed" instead of string matching.
- Long-running jobs (knowledge, benchmark, alignment, deployment, evaluation) are polled by
  `wait_for`, which stops on terminal states and enforces a wall-clock timeout.
"""

from __future__ import annotations

import asyncio
import json
import random
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any

import httpx
import structlog

from itax.nugen.models import (
    AlignedModel,
    AlignmentCreateResponse,
    AlignmentProject,
    BaseModelInfo,
    BenchmarkCreateResponse,
    ChatCompletion,
    DeploymentStatus,
    DeploymentStatusResponse,
    EvaluationCreateResponse,
    KnowledgeUploadResponse,
    RerankResponse,
    ResourceStatus,
    StatusResponse,
)

log = structlog.get_logger(__name__)

RETRYABLE_STATUS = {408, 425, 429, 500, 502, 503, 504}
TERMINAL = {ResourceStatus.READY, ResourceStatus.FAILED, ResourceStatus.STOPPED}


class NugenAPIError(Exception):
    def __init__(self, status: int, detail: Any, method: str, path: str) -> None:
        self.status, self.detail, self.method, self.path = status, detail, method, path
        super().__init__(f"{method} {path} -> {status}: {detail}")


class JobFailedError(Exception):
    pass


class NugenClient:
    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.nugen.in",
        timeout_s: float = 60.0,
        max_retries: int = 5,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._max_retries = max_retries
        self._http = httpx.AsyncClient(
            base_url=base_url,
            headers={"Authorization": f"Bearer {api_key}", "User-Agent": "itax-copilot/0.1"},
            timeout=httpx.Timeout(timeout_s, connect=10.0),
            limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
            transport=transport,
        )

    async def __aenter__(self) -> NugenClient:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._http.aclose()

    # ------------------------------------------------------------------ transport

    async def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        for attempt in range(self._max_retries + 1):
            try:
                resp = await self._http.request(method, path, **kwargs)
            except httpx.TransportError as exc:
                if attempt == self._max_retries:
                    raise
                await self._backoff(attempt, None, f"transport: {exc!r}", path)
                continue

            if resp.status_code in RETRYABLE_STATUS and attempt < self._max_retries:
                await self._backoff(
                    attempt, resp.headers.get("Retry-After"), resp.status_code, path
                )
                continue
            if resp.is_error:
                try:
                    detail = resp.json().get("detail", resp.text)
                except ValueError:
                    detail = resp.text
                raise NugenAPIError(resp.status_code, detail, method, path)
            return resp.json() if resp.content else None
        raise AssertionError("unreachable")

    @staticmethod
    async def _backoff(attempt: int, retry_after: str | None, reason: object, path: str) -> None:
        if retry_after and retry_after.isdigit():
            delay = float(retry_after)
        else:
            delay = random.uniform(0, min(30.0, 1.0 * 2**attempt))
        log.warning(
            "nugen.retry", path=path, attempt=attempt + 1, reason=reason, delay_s=round(delay, 2)
        )
        await asyncio.sleep(delay)

    # ------------------------------------------------------------------ models

    async def list_base_models(self, **filters: Any) -> list[BaseModelInfo]:
        data = await self._request("GET", "/api/v3/models/base", params=filters)
        return [BaseModelInfo.model_validate(m) for m in data["models"]]

    async def list_aligned_models(self, **filters: Any) -> list[AlignedModel]:
        try:
            data = await self._request(
                "GET", "/api/v3/models/aligned", params={"limit": 100, **filters}
            )
        except NugenAPIError as e:
            if e.status == 404:  # API answers 404 for "no aligned models yet"
                return []
            raise
        return [AlignedModel.model_validate(m) for m in data["domain_aligned_models"]]

    async def deploy(self, model_id: str, early: bool = False) -> dict[str, Any]:
        params = {"early": "true"} if early else None
        result: dict[str, Any] = await self._request(
            "POST", f"/api/v3/models/{model_id}/deployment", params=params
        )
        return result

    async def undeploy(self, model_id: str) -> None:
        await self._request("DELETE", f"/api/v3/models/{model_id}/deployment")

    async def deployment_status(self, model_id: str) -> DeploymentStatusResponse:
        data = await self._request("GET", f"/api/v3/models/{model_id}/deployment/status")
        return DeploymentStatusResponse.model_validate(data)

    # ------------------------------------------------------------------ knowledge

    async def upload_knowledge(
        self, files: Sequence[Path], category: str | None = None
    ) -> KnowledgeUploadResponse:
        handles = [p.open("rb") for p in files]
        try:
            multipart = [
                ("files", (p.name, h, "text/plain")) for p, h in zip(files, handles, strict=True)
            ]
            data: dict[str, Any] = {"names": [p.stem for p in files]}
            if category:
                data["categories"] = [category] * len(files)
            # Uploads are not idempotent from our side, so no automatic retry on 5xx.
            resp = await self._http.post("/api/v3/knowledge/upload", files=multipart, data=data)
        finally:
            for h in handles:
                h.close()
        if resp.is_error:
            raise NugenAPIError(resp.status_code, resp.text, "POST", "/api/v3/knowledge/upload")
        return KnowledgeUploadResponse.model_validate(resp.json())

    async def list_knowledge(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        offset = 0
        while True:
            page = await self._request(
                "GET", "/api/v3/knowledge/list", params={"limit": 100, "offset": offset}
            )
            batch = page.get("knowledge") or page.get("documents") or page.get("items") or []
            items.extend(batch)
            offset += len(batch)
            if not batch or offset >= page.get("total", 0):
                return items

    async def knowledge_status(self, document_id: str) -> StatusResponse:
        data = await self._request("GET", f"/api/v3/knowledge/{document_id}/status")
        return StatusResponse.model_validate(data)

    # ------------------------------------------------------------------ benchmarks

    async def create_benchmark(
        self, document_ids: list[str], name: str, n_samples: int
    ) -> BenchmarkCreateResponse:
        body = {"document_ids": document_ids, "benchmark_name": name, "n_samples": n_samples}
        data = await self._request("POST", "/api/v3/benchmarks/create", json=body)
        return BenchmarkCreateResponse.model_validate(data)

    async def upload_benchmark(
        self, path: Path, name: str, document_id: str, description: str | None = None
    ) -> dict[str, Any]:
        form = {"name": name, "benchmark_name": name, "document_id": document_id}
        if description:
            form["description"] = description
        with path.open("rb") as fh:
            result: dict[str, Any] = await self._request(
                "POST",
                "/api/v3/benchmarks/upload",
                files={"file": (path.name, fh, "application/json")},
                data=form,
            )
        return result

    async def benchmark_status(self, benchmark_id: str) -> StatusResponse:
        data = await self._request("GET", f"/api/v3/benchmarks/{benchmark_id}/status")
        return StatusResponse.model_validate(data)

    async def benchmark_data(self, benchmark_id: str) -> dict[str, Any]:
        result: dict[str, Any] = await self._request(
            "GET", f"/api/v3/benchmarks/{benchmark_id}/data"
        )
        return result

    # ------------------------------------------------------------------ alignment

    async def create_alignment(
        self,
        name: str,
        base_model_id: str,
        document_ids: list[str],
        benchmark_id: str | None = None,
        description: str | None = None,
    ) -> AlignmentCreateResponse:
        body = {
            "alignment_name": name,
            "base_model_id": base_model_id,
            "document_ids": document_ids,
            "benchmark_id": benchmark_id,
            "description": description,
        }
        data = await self._request("POST", "/api/v3/alignment-projects/create", json=body)
        return AlignmentCreateResponse.model_validate(data)

    async def alignment_status(self, alignment_id: str) -> StatusResponse:
        data = await self._request("GET", f"/api/v3/alignment-projects/{alignment_id}/status")
        return StatusResponse.model_validate(data)

    async def get_alignment(self, alignment_id: str) -> AlignmentProject:
        data = await self._request("GET", f"/api/v3/alignment-projects/{alignment_id}")
        return AlignmentProject.model_validate(data)

    # ------------------------------------------------------------------ evaluation

    async def create_evaluation(
        self, model_id: str, benchmark_id: str, name: str, baseline_model_id: str | None = None
    ) -> EvaluationCreateResponse:
        body = {
            "model_id": model_id,
            "benchmark_id": benchmark_id,
            "evaluation_name": name,
            "baseline_model_id": baseline_model_id,
        }
        data = await self._request("POST", "/api/v3/evaluations/create", json=body)
        return EvaluationCreateResponse.model_validate(data)

    async def evaluation_status(self, evaluation_id: str) -> StatusResponse:
        data = await self._request("GET", f"/api/v3/evaluations/{evaluation_id}/status")
        return StatusResponse.model_validate(data)

    async def evaluation_results(self, evaluation_id: str) -> dict[str, Any]:
        result: dict[str, Any] = await self._request(
            "GET", f"/api/v3/evaluations/{evaluation_id}/results"
        )
        return result

    # ------------------------------------------------------------------ inference

    async def chat(
        self, model: str, messages: list[dict[str, Any]], **params: Any
    ) -> ChatCompletion:
        body = {"model": model, "messages": messages, "stream": False, **params}
        data = await self._request("POST", "/api/v3/inference/chat/completions", json=body)
        return ChatCompletion.model_validate(data)

    async def chat_stream(
        self, model: str, messages: list[dict[str, Any]], **params: Any
    ) -> AsyncIterator[dict[str, Any]]:
        """Yield parsed SSE events: OpenAI chunks plus Nugen `{"object": "confidence"}` events."""
        body = {
            "model": model,
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
            **params,
        }
        async with self._http.stream(
            "POST", "/api/v3/inference/chat/completions", json=body, timeout=None
        ) as resp:
            if resp.is_error:
                await resp.aread()
                raise NugenAPIError(resp.status_code, resp.text, "POST", "chat/completions(stream)")
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    return
                try:
                    yield json.loads(payload)
                except json.JSONDecodeError:
                    log.warning("nugen.stream.bad_event", payload=payload[:200])

    async def rerank(
        self, model: str, query: str, documents: list[str], top_n: int | None = None
    ) -> RerankResponse:
        body = {"model": model, "query": query, "documents": documents, "top_n": top_n}
        data = await self._request("POST", "/api/v3/inference/reranker", json=body)
        return RerankResponse.model_validate(data)

    async def embed(self, model: str, inputs: list[str]) -> list[list[float]]:
        data = await self._request(
            "POST", "/api/v3/inference/embeddings", json={"model": model, "input": inputs}
        )
        return [d["embedding"] for d in sorted(data["data"], key=lambda d: d["index"])]


async def wait_for[T](
    probe: Callable[[], Awaitable[T]],
    is_done: Callable[[T], bool],
    *,
    label: str,
    timeout_s: float,
    interval_s: float = 15.0,
    max_interval_s: float = 120.0,
    on_tick: Callable[[T], None] | None = None,
) -> T:
    """Poll `probe` until `is_done`, backing off gently; raise TimeoutError past `timeout_s`."""
    deadline = time.monotonic() + timeout_s
    interval = interval_s
    while True:
        result = await probe()
        if on_tick:
            on_tick(result)
        if is_done(result):
            return result
        if time.monotonic() > deadline:
            raise TimeoutError(f"{label} not finished after {timeout_s:.0f}s (last: {result!r})")
        await asyncio.sleep(interval)
        interval = min(max_interval_s, interval * 1.25)


def job_done(status: StatusResponse) -> bool:
    if status.status in (ResourceStatus.FAILED, ResourceStatus.STOPPED):
        raise JobFailedError(f"job ended in {status.status}: {status.model_dump()}")
    return status.status is ResourceStatus.READY


def deployment_done(status: DeploymentStatusResponse) -> bool:
    if status.status is DeploymentStatus.UNDEPLOYED and status.error:
        raise JobFailedError(f"deployment failed: {status.error}")
    return status.status is DeploymentStatus.DEPLOYED
