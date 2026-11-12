.PHONY: install test lint fmt
install:
	pip install -e ".[dev]"
test:
	pytest
lint:
	ruff check .
fmt:
	ruff format . && ruff check --fix .
