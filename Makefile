PYTHON ?= python

.PHONY: check

# Run the same commands as the CI `checks` job from an activated environment
# with the project installed (see CONTRIBUTING.md).
check:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -e ".[test]" -r requirements-quality.txt
	ruff check .
	mypy
	codespell .
	bandit -r src/duotone_generator.py
	pip-audit
	rm -rf dist
	$(PYTHON) -m build
	$(PYTHON) -m twine check dist/*
	DUOTONICS_DIST_DIR=dist $(PYTHON) -m pytest -m install tests/test_installed_distribution.py
	$(PYTHON) -m pytest --cov --cov-report=term-missing --cov-report=xml
