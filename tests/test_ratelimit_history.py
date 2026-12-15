from pathlib import Path

import httpx
import pytest
import respx
from fastapi.testclient import TestClient

from itax.ratelimit import SlidingWindowLimiter
from tests.test_rag_and_api import SAMPLE


def test_sliding_window_blocks_21st_request_and_recovers() -> None:
    lim = SlidingWindowLimiter(limit=20, window_s=60)
    assert all(lim.check("ip", now=float(i))[0] for i in range(20))
    allowed, remaining, retry = lim.check("ip", now=30.0)
    assert (allowed, remaining) == (False, 0)
    assert retry == pytest.approx(30.0)
    assert lim.check("other-ip", now=30.0)[0]  # limits are per client
    assert lim.check("ip", now=60.0)[0]  # first hit (t=0) has left the window


@pytest.fixture
def app_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    (tmp_path / "016-chapter-ix.txt").write_text(SAMPLE)
    for k, v in {
        "NUGEN_API_KEY": "k",
        "NUGEN_BASE_URL": "https://api.test",
        "ITAX_MODEL_ID": "m",
        "MONGODB_URI": "",
        "ITAX_RATE_LIMIT_PER_MIN": "3",
    }.items():
        monkeypatch.setenv(k, v)
    from itax import config

    config.get_settings.cache_clear()
    monkeypatch.setattr(config.Settings, "corpus_dir", property(lambda self: tmp_path))
    from itax.api.main import app

    with respx.mock, TestClient(app) as http:
        yield http
    config.get_settings.cache_clear()


def test_rate_limit_returns_429_with_retry_after(app_client: TestClient) -> None:
    body = {"salary": 1000000, "explain": False}
    codes = [app_client.post("/v1/tax/compare", json=body).status_code for _ in range(4)]
    assert codes == [200, 200, 200, 429]
    r = app_client.post("/v1/tax/compare", json=body)
    assert int(r.headers["retry-after"]) > 0
    assert app_client.get("/healthz").status_code == 200  # non-/v1 routes are not limited


def test_history_is_saved_per_session_and_clearable(app_client: TestClient) -> None:
    respx.post("https://api.test/api/v3/inference/reranker").mock(
        return_value=httpx.Response(200, json={"results": []})
    )
    respx.post("https://api.test/api/v3/inference/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "c",
                "model": "m",
                "confidence_score": 71.0,
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": "Rebate is ₹60,000."}}
                ],
            },
        )
    )
    me, other = {"x-session-id": "s-me"}, {"x-session-id": "s-other"}
    assert (
        app_client.post("/v1/ask", json={"question": "rebate under s.156?"}, headers=me).status_code
        == 200
    )

    items = app_client.get("/v1/history", headers=me).json()["items"]
    assert len(items) == 1
    assert items[0]["kind"] == "ask"
    assert items[0]["response"]["answer"] == "Rebate is ₹60,000."
    assert app_client.get("/v1/history", headers=other).json()["items"] == []

    assert app_client.request("DELETE", "/v1/history", headers=me).json() == {"deleted": 1}
    assert app_client.get("/", headers=me).status_code == 200  # frontend is served


def test_client_ip_trusts_headers_only_from_local_proxy() -> None:
    from starlette.requests import Request

    from itax.ratelimit import client_ip

    def req(peer: str, headers: dict[str, str]) -> Request:
        raw = [(k.lower().encode(), v.encode()) for k, v in headers.items()]
        return Request({"type": "http", "client": (peer, 1234), "headers": raw})

    assert client_ip(req("127.0.0.1", {"X-Real-IP": "103.59.212.70"})) == "103.59.212.70"
    assert client_ip(req("127.0.0.1", {"X-Forwarded-For": "1.2.3.4, 172.70.1.1"})) == "1.2.3.4"
    assert client_ip(req("9.9.9.9", {"X-Real-IP": "1.1.1.1"})) == "9.9.9.9"  # spoof ignored
