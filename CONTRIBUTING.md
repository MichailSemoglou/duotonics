# Contributing to Duotonics

## Development setup

Duotonics supports Python 3.9 through 3.13. Create a virtual environment, then install the package with its test dependencies:

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows, use `.venv\Scripts\activate`.
python -m pip install -e ".[test]"
```

On Python 3.10 or higher, also install the static-analysis and security tools:

```bash
python -m pip install -r requirements-quality.txt
```

## Making changes

1. Create a feature branch from an up-to-date `main`.
2. Keep each change focused and preserve seeded `srgb` output unless a change explicitly documents new compatibility behavior.
3. Add tests for normal, boundary, invalid, and failure cases affected by the change.
4. Update the README, relevant docstrings, and changelog when public behavior changes.
5. Use concise Conventional Commit subjects, such as `feat:`, `fix:`, `docs:`, `test:`, `build:`, or `ci:`.

## Typing policy

The public surface of `duotone_generator` is annotated, and `mypy` runs in CI with `disallow_untyped_defs`, `disallow_incomplete_defs`, and `check_untyped_defs` enabled. Two limitations are accepted and recorded here:

- `pyproject.toml` targets Python 3.10 for `mypy` because mypy 2.4 no longer accepts a 3.9 target. The GitHub Actions matrix still runs the test suite on Python 3.9, so a 3.9-only syntax or runtime regression fails there instead of at the type gate.
- The distribution has no `py.typed` marker. PEP 561 markers apply to package directories, and type checkers ignore a marker beside a single-file module, so `src/py.typed` would not type `import duotone_generator`. The marker is deferred until the module becomes a package.

## Verification

From an activated virtual environment with the package and quality tools installed, run the full local gate:

```bash
make check
```

The `check` target runs the same commands as the CI `checks` job: `ruff check .`, `mypy`, `codespell .`, `bandit -r src/duotone_generator.py`, `pip-audit`, `python -m build`, `python -m twine check dist/*`, the clean-environment wheel and sdist install test (`pytest -m install tests/test_installed_distribution.py`, reusing `dist/` through `DUOTONICS_DIST_DIR=dist`), and the coverage run (`pytest --cov --cov-report=term-missing --cov-report=xml`). On Windows without `make`, run those commands directly from an activated environment. The coverage run enforces 100 percent branch coverage (`fail_under = 100` in `pyproject.toml`).

For image-output changes, also run the CLI on a real image and inspect the PNG and CSV sidecars. To measure batch performance on the bundled sample, run `python tests/benchmark_batch.py`.

## Pull requests

Open a focused pull request against `main`. Describe the problem, acceptance criterion, learning objective, hypothesis, and evidence. Link relevant issues and record the verification commands and results. Keep generated variations, virtual environments, caches, and local configuration out of version control.
