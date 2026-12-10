.PHONY: check

check:
	uv run ruff check . && uv run ruff format --check . && uv run mypy --strict src tests && uv run pytest
