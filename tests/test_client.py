import httpx
import pytest
import respx

from itax.nugen.client import JobFailedError, NugenAPIError, NugenClient, job_done, wait_for
from itax.nugen.models import ResourceStatus, StatusResponse

BASE = "https://api.test"


@pytest.fixture
async def client():
    async with NugenClient("k", BASE, max_retries=3) as c:
        yield c


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    async def instant(_: float) -> None:
        return None

    monkeypatch.setattr("itax.nugen.client.asyncio.sleep", instant)


@respx.mock
async def test_retries_429_then_succeeds(client: NugenClient) -> None:
    route = respx.get(f"{BASE}/api/v3/models/base").mock(
        side_effect=[
            httpx.Response(429, headers={"Retry-After": "1"}, json={"detail": "rate limited"}),
            httpx.Response(503),
            httpx.Response(200, json={"models": [{"model_id": "m", "inference_ready": True}]}),
        ]
    )
    models = await client.list_base_models()
    assert route.call_count == 3
    assert models[0].model_id == "m"
    assert route.calls[0].request.headers["authorization"] == "Bearer k"


@respx.mock
async def test_non_retryable_error_is_typed(client: NugenClient) -> None:
    respx.post(f"{BASE}/api/v3/alignment-projects/create").mock(
        return_value=httpx.Response(409, json={"detail": "already has 10 alignment projects"})
    )
    with pytest.raises(NugenAPIError) as err:
        await client.create_alignment("a", "base", ["d"])
    assert err.value.status == 409
    assert "10 alignment" in str(err.value.detail)


@respx.mock
async def test_gives_up_after_max_retries(client: NugenClient) -> None:
    route = respx.get(f"{BASE}/api/v3/models/base").mock(return_value=httpx.Response(502))
    with pytest.raises(NugenAPIError):
        await client.list_base_models()
    assert route.call_count == 4  # first try + 3 retries


@respx.mock
async def test_aligned_models_404_means_empty(client: NugenClient) -> None:
    respx.get(f"{BASE}/api/v3/models/aligned").mock(
        return_value=httpx.Response(404, json={"detail": "No aligned models found"})
    )
    assert await client.list_aligned_models() == []


@respx.mock
async def test_chat_stream_parses_tokens_and_confidence(client: NugenClient) -> None:
    sse = (
        'data: {"choices":[{"index":0,"delta":{"content":"Sec"}}]}\n\n'
        'data: {"object":"confidence","score":91}\n\n'
        'data: {"choices":[{"index":0,"delta":{"content":"tion 156"}}],'
        '"usage":{"total_tokens":9}}\n\n'
        "data: [DONE]\n\n"
    )
    respx.post(f"{BASE}/api/v3/inference/chat/completions").mock(
        return_value=httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})
    )
    events = [e async for e in client.chat_stream("m", [{"role": "user", "content": "q"}])]
    assert len(events) == 3
    assert events[1]["object"] == "confidence"


async def test_wait_for_polls_until_ready() -> None:
    states = iter([ResourceStatus.QUEUED, ResourceStatus.PROCESSING, ResourceStatus.READY])

    async def probe() -> StatusResponse:
        return StatusResponse(status=next(states))

    result = await wait_for(probe, job_done, label="t", timeout_s=60, interval_s=0)
    assert result.status is ResourceStatus.READY


async def test_wait_for_raises_on_failure() -> None:
    async def probe() -> StatusResponse:
        return StatusResponse(status=ResourceStatus.FAILED)

    with pytest.raises(JobFailedError):
        await wait_for(probe, job_done, label="t", timeout_s=60, interval_s=0)
