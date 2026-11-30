.PHONY: install lint test coverage research serve check

install:
	pip install -e ".[all]"

lint:
	ruff check .

test:
	pytest

coverage:
	pytest --cov=neurolens --cov-report=term-missing

research:
	python scripts/run_research.py

serve:
	neurolens-api

check: lint test
