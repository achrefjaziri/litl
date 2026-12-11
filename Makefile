.PHONY: check check-torch

check:
	uv run ruff check . && uv run ruff format --check . && uv run mypy --strict src tests && uv run pytest -m "not torch"

check-torch:
	uv run --extra torch ruff check . && uv run --extra torch ruff format --check . && uv run --extra torch mypy --strict src tests && uv run --extra torch pytest
