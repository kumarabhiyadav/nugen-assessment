# itax-copilot

**A domain-aligned expert on India's Income-tax Act, 2025, built on the Nugen API.**

The Income-tax Act, 2025 replaced the 1961 Act on 1 April 2026. It renumbered roughly 700 sections into 536, collapsed "previous year/assessment year" into a single *tax year*, and moved most thresholds into tables and schedules. General-purpose LLMs were trained on the 1961 Act, so they confidently cite sections that no longer exist (80C, 143(1), 87A). This project aligns an open-weight model on the **full Gazette text of the new Act** and serves it behind a small, production-shaped API.

```mermaid
flowchart LR
  PDF[Gazette PDF<br/>572 pages] -->|itax corpus| TXT[62 plain-text files<br/>~271k words]
  TXT -->|itax upload| K[(Nugen knowledge)]
  K -->|benchmarks/create| BG[Generated benchmark]
  CUR[Curated benchmark<br/>22 Q&A verified vs Act] -->|benchmarks/upload| BC[(Curated benchmark)]
  K --> A[Alignment project<br/>Llama-3.2-3B-Instruct]
  BG --> A
  A -->|deploy| M[Aligned model]
  M -->|evaluations: aligned vs base| R[Eval reports]
  subgraph API [FastAPI service]
    Q[/v1/ask/] --> BM25[BM25 section index] --> RR[Nugen rerank<br/>aligned model] --> GEN[Chat completion<br/>aligned model]
    N[/v1/notices/explain/] --> RR
    C[/v1/tax/compare/] --> CALC[Deterministic calculator] --> GEN
  end
  M --- API
```

## What's here

| Path | What it does |
|---|---|
| `src/itax/corpus/build.py` | Gazette PDF → clean text. Strips running headers, page numbers and the Hindi masthead; splits on Chapter/Schedule/Part boundaries; enforces Nugen's 500-word floor and caps files at 12k words; stamps provenance on every file. |
| `src/itax/nugen/client.py` | Async, typed Nugen v3 client: pooled `httpx`, retries with exponential backoff and jitter on 429/5xx (honours `Retry-After`; base models are limited to 10 req/min), typed `NugenAPIError`, SSE streaming including Nugen's `confidence` events, and a generic `wait_for` poller with terminal-state detection. |
| `src/itax/pipeline/` | `itax` CLI: `corpus → upload → benchmark → align → deploy → evaluate`. Every remote id is persisted atomically to `.state/pipeline.json`, so `itax run` is **resumable**: a crash halfway through a multi-hour alignment never re-uploads or re-trains. |
| `src/itax/rag/` | Section-aware retrieval. The Act is split at `NNN. (1)` boundaries (533 of 536 sections detected). BM25 gives high recall on exact legal tokens ("section 156", "₹ 60000"), explicit section mentions are pinned, and the **aligned model's own reranker** orders candidates before generation. Rerank degrades gracefully to BM25 order. |
| `src/itax/tax/regime.py` | Deterministic old-vs-new regime calculator (s.202 slabs, s.156 rebate with marginal relief at ₹12 lakh, surcharge with marginal relief, cess). The LLM **explains** these numbers but never computes them. |
| `src/itax/api/main.py` | FastAPI: `/v1/ask` (JSON or SSE), `/v1/notices/explain` (structured JSON), `/v1/tax/compare`, `/healthz`, `/readyz` (readiness means the model is `DEPLOYED`, cached for 30s). Request-id middleware, structured JSON logs, and upstream errors mapped to meaningful statuses (429 passes through as 429, "model not deployed" becomes 503). |
| `data/benchmark/itax_curated.json` | 22 hand-written Q&As. **Every answer was checked line-by-line against the Gazette text** (s.3, 13, 19, 22, 123, 126, 154, 156, 197–200, 202, 263, 270, …). |
| `tests/` | 22 tests: slab and rebate maths, retry/backoff, typed errors, SSE parsing, the poller, section splitting, and the API end to end with the Nugen API mocked (`respx`). |

## Run it

```bash
cp .env.example .env            # add NUGEN_API_KEY
make install check              # ruff + mypy --strict + pytest
make corpus                     # needs data/raw/income-tax-act-2025.pdf (egazette.gov.in/WriteReadData/2025/265620.pdf)
make pipeline                   # upload → benchmark → align → deploy → evaluate (resumable)
uv run itax status              # live status of every remote resource
uv run itax ask "What replaced section 80C and what is the limit?"
make serve && make demo         # or: docker compose up --build
```

## Design decisions

- **Align on the statute, not on summaries.** Blog summaries of the 2025 Act disagree with each other on section mappings. The only source of truth is the Gazette text, so that is the knowledge base. Every chunk carries its Chapter/Part location, so citations are traceable.
- **Alignment and retrieval do different jobs.** Alignment teaches the model the Act's vocabulary and structure ("tax year", Schedule XV, s.202(1)). Retrieval pins each answer to the exact provision. The service can turn retrieval off (`use_retrieval=false`) to measure what alignment alone contributes.
- **Two benchmarks.** Nugen's generated benchmark gives breadth across the chapters individuals use. The curated benchmark gives a small set with **known-correct** answers, including a marginal-relief calculation. Both are run as *aligned vs base* comparisons through Nugen's evaluation API.
- **Don't trust a benchmark you haven't read.** The 60 auto-generated samples (saved in `data/benchmark/itax_generated.json`) are useful for broad coverage. Many of them, though, are context-free reading-comprehension items such as "In sub-section (5), what does the remaining period relate to…?", which no taxpayer would ask. That is why the curated set is the headline metric and the generated set is the secondary one.
- **Never let the LLM do arithmetic.** Tax maths is deterministic code with unit tests at the statutory boundaries (₹4L, ₹12L, ₹12.1L marginal relief, ₹50L surcharge relief).
- **Confidence is surfaced, not hidden.** Nugen returns a 0–100 `confidence_score` for aligned models. The API passes it through so a product can route low-confidence answers to a CA.
- **Operational hygiene.** Idempotent and resumable pipeline, atomic state writes, bounded polling with backoff, no retries on non-idempotent uploads, a non-root Docker image with a healthcheck, and CI running ruff, `mypy --strict` and pytest.

## Results

_Filled in by `itax evaluate`; raw reports are in `data/evaluations/`._

| Benchmark | Base Llama-3.2-3B | Aligned | Δ |
|---|---|---|---|
| Curated (22, verified) | – | – | – |
| Generated | – | – | – |

## Limitations

- Old-regime slabs, surcharge and cess come from the annual Finance Act, not the 2025 Act itself. They are constants in `regime.py` and must be refreshed every budget.
- Return due dates and other figures are quoted *as enacted* (Gazette, 21 Aug 2025). Later Finance Acts may amend them.
- The Income-tax Rules, 2026 (forms, prescribed limits) are not in the knowledge base yet. They are the obvious next corpus to add.
- Not tax advice.
