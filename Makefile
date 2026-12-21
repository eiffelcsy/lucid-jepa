.PHONY: sync test lint format smoke

sync:
	uv sync

test:
	uv run pytest

lint:
	uv run ruff check src tests scripts

format:
	uv run ruff format src tests scripts

smoke:
	uv run pytest tests/test_end_to_end.py -v && uv run python scripts/eval_planning.py +experiment=smoke_dummy wandb.mode=disabled
