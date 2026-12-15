from pathlib import Path

import httpx
import pytest
import respx
from fastapi.testclient import TestClient

from itax.rag.index import ActIndex, split_file

SAMPLE = """Source: Income-tax Act, 2025 (Act No. 30 of 2025), in force from 1 April 2026
Location: CHAPTER IX — Rebates And Reliefs

A.—Rebates and reliefs
156. (1) An assesse, being an individual resident in India, shall be entitled to a deduction
of 100% of income-tax payable or ₹ 12500, whichever is less, from the income-tax chargeable on
the total income for any tax year if such total income does not exceed ₹ 500000. (2) Where the
total income is chargeable to tax under section 202(1), the deduction is ₹ 60000 if the income
does not exceed twelve lakh rupees.
157. (1) Where the total income of an assessee is assessed at a rate higher than the rate at
which it would otherwise have been assessed, due to a sum in the nature of arrear or advance
salary, relief shall be granted on an application made to the Assessing Officer.
"""


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    (tmp_path / "016-chapter-ix.txt").write_text(SAMPLE)
    return tmp_path


def test_split_file_finds_sections(corpus: Path) -> None:
    passages = split_file(corpus / "016-chapter-ix.txt")
    assert [p.section for p in passages] == ["156", "157"]
    assert passages[0].citation.startswith("Income-tax Act, 2025 s.156 (CHAPTER IX")


def test_explicit_section_reference_is_pinned(corpus: Path) -> None:
    ix = ActIndex.from_dir(corpus)
    assert ix.search("what does section 157 say about arrears?", k=1)[0].section == "157"
    assert ix.search("rebate twelve lakh new regime", k=1)[0].section == "156"


@respx.mock
def test_ask_endpoint_end_to_end(corpus: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NUGEN_API_KEY", "k")
    monkeypatch.setenv("NUGEN_BASE_URL", "https://api.test")
    monkeypatch.setenv("ITAX_MODEL_ID", "model_test")
    monkeypatch.setenv("MONGODB_URI", "")  # never touch a real database from tests
    from itax import config

    config.get_settings.cache_clear()
    monkeypatch.setattr(config.Settings, "corpus_dir", property(lambda self: corpus))

    respx.post("https://api.test/api/v3/inference/reranker").mock(
        return_value=httpx.Response(200, json={"results": [{"index": 0, "relevance_score": 0.9}]})
    )
    chat = respx.post("https://api.test/api/v3/inference/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "c1",
                "object": "chat.completion",
                "created": 0,
                "model": "model_test",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Under section 156(2) ..."},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                "confidence_score": 87.5,
            },
        )
    )

    from itax.api.main import app

    with TestClient(app) as http:
        r = http.post("/v1/ask", json={"question": "What is the rebate under section 156?"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["confidence"] == 87.5
    assert body["sources"][0]["citation"].startswith("Income-tax Act, 2025 s.156")
    assert "x-request-id" in r.headers
    sent = chat.calls[0].request.content.decode()
    assert "Statutory extracts" in sent and "model_test" in sent
    config.get_settings.cache_clear()


@respx.mock
def test_upstream_rate_limit_maps_to_429(corpus: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NUGEN_API_KEY", "k")
    monkeypatch.setenv("NUGEN_BASE_URL", "https://api.test")
    monkeypatch.setenv("ITAX_MODEL_ID", "model_test")
    monkeypatch.setenv("MONGODB_URI", "")  # never touch a real database from tests
    from itax import config

    config.get_settings.cache_clear()
    monkeypatch.setattr(config.Settings, "corpus_dir", property(lambda self: corpus))
    monkeypatch.setenv("NUGEN_MAX_RETRIES", "0")
    respx.post("https://api.test/api/v3/inference/chat/completions").mock(
        return_value=httpx.Response(429, json={"detail": "Base model rate limit"})
    )

    from itax.api.main import app

    with TestClient(app) as http:
        r = http.post("/v1/ask", json={"question": "rebate?", "use_retrieval": False})
    assert r.status_code == 429
    config.get_settings.cache_clear()


def test_trim_repetition_cuts_loops() -> None:
    from itax.rag.service import trim_repetition

    looped = "Rebate is ₹60,000. The answer is A. The answer is A. The answer is A."
    assert trim_repetition(looped) == "Rebate is ₹60,000. The answer is A."
    assert trim_repetition("One. Two. Three.") == "One. Two. Three."
    junk = "Replaced by section 123, for— (a)— (i) the— (A)— (A)? (B)— (B)— (B)? (C)— (C)? (D— (D—"
    cleaned = trim_repetition(junk)
    assert cleaned.startswith("Replaced by section 123")
    assert "(A)" not in cleaned
    slabs = (
        "1. Upto ₹400,000: 0 2. From ₹400,001 to ₹800,000: 5% 3. From ₹800,001 to ₹1,200,000: 10%"
    )
    assert trim_repetition(slabs) == slabs
    assert (
        trim_repetition("Above ₹2400000 — 30. Not— 25—?—?—?—?—?—?")
        == "Above ₹2400000 — 30. Not— 25"
    )


def test_old_1961_section_numbers_map_to_2025_sections(corpus: Path) -> None:
    ix = ActIndex.from_dir(corpus)
    assert [p.section for p in ix.pinned("Is the 87A rebate still available?")] == ["156"]
    assert ix.pinned("what about section 157?")[0].section == "157"


def test_query_expansion_speaks_the_acts_language() -> None:
    from itax.rag.index import expand_query

    q = expand_query("Is income up to 12 lakh tax-free?")
    assert "1200000" in q and "twelve lakh" in q and "rebate" in q
