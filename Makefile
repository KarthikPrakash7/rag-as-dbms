.PHONY: dev-up dev-down obs-up obs-down logs fetch-corpus ingest lint test unit-test integration-test eval chaos-test

dev-up:
	docker compose -f infra/docker-compose.dev.yml up -d --build

dev-down:
	docker compose -f infra/docker-compose.dev.yml down

obs-up:
	docker compose -f infra/docker-compose.dev.yml -f infra/docker-compose.observability.yml up -d --build

obs-down:
	docker compose -f infra/docker-compose.dev.yml -f infra/docker-compose.observability.yml down

logs:
	docker compose -f infra/docker-compose.dev.yml logs -f

fetch-corpus:
	python scripts/fetch_corpus.py

ingest:
	docker compose -f infra/docker-compose.dev.yml --profile ingest run --rm ingestion

lint:
	ruff check .
	mypy libs services --ignore-missing-imports

unit-test:
	pytest tests/unit -v

integration-test:
	pytest tests/integration -v -m slow

test:
	pytest tests -v -m "not slow"

eval:
	python scripts/run_eval.py

chaos-test:
	bash scripts/chaos_kill_node.sh
