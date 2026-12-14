.PHONY: install check test lint corpus pipeline serve demo

install:
	uv sync

lint:
	uv run ruff check src tests
	uv run ruff format --check src tests
	uv run mypy src

test:
	uv run pytest -q

check: lint test

corpus:
	uv run itax corpus

pipeline:            ## upload -> benchmark -> align -> deploy -> evaluate (resumable)
	uv run itax run

serve:
	uv run uvicorn itax.api.main:app --reload --port 8000

demo:                ## hit the running API with sample requests
	./scripts/demo.sh
