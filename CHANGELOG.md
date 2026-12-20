# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.2.1] - 2026-12-20

### Added

- `tests/test_documented_examples.py` executes the CLI examples published in `README.md`, and `tests/test_installed_distribution.py` now installs both the built wheel and the source distribution in fresh virtual environments and exercises CLI error paths (invalid JPEG header, malformed batch manifest, and unowned output conflict). Set `DUOTONICS_DIST_DIR` to verify distributions that are already built.
- `docs/benchmark-results.md` records a dated benchmark run with its interpreter and library versions so batch timings can be compared across environments.

### Changed

- `publish.yml` rebuilds the wheel and source distribution from the release tag after verifying that the tag commit matches the release commit and has a successful `tests.yml` push run, then runs `twine check` and the clean-environment installation test before publishing. `tests.yml` runs the clean-environment test against the built `dist/` artifacts and adds an sdist build-and-install step to the Python 3.9 through 3.13 matrix.
- Internal cleanup with no output change: `convert_to_duotone` now delegates argument validation, color-spec generation, per-variation rendering, CIEDE2000 statistics, and sidecar writing to named helpers, and `main` delegates parser construction, GUI launch, and `--colors` parsing to named helpers. Seeded batches, filenames, and CSV sidecars stay byte-identical.
- `CONTRIBUTING.md` records the typing policy: mypy targets Python 3.10 while CI tests Python 3.9, and `py.typed` is deferred because type checkers ignore it beside a single-file module.
- Added error-path coverage for JPEG header parsing, malformed batch manifests, transactional publish and rollback failures, and color-spec validation, raising branch coverage to 100 percent and setting `fail_under = 100` in `pyproject.toml` to enforce it.
- PyPI metadata lists additional search keywords, a PyPI project URL, and a description covering duotone, tritone, and quadtone output, and the README links the package badge and installation note to the PyPI project page.

### Fixed

- `_jpeg_dimensions` now returns `(width, height)` in the documented order, so oversized JPEG errors report width before height.

## [1.2.0] - 2026-12-18

### Added

- `duotonics --version` prints the installed version and exits. The bug report template now asks for that output, the operating system, the Python version, and the failing command.
- `tests/test_installed_distribution.py` builds the wheel, installs it into a clean virtual environment, imports the library to check its version, and runs `duotonics --help`, `duotonics --version`, and a seeded two-variation batch on the bundled sample image (`pytest -m install tests/test_installed_distribution.py`).
- `tests/benchmark_batch.py` times a fixed 100-variation batch on the bundled sample image and records the Python, OpenCV, and NumPy versions (`python tests/benchmark_batch.py`).
- `Makefile` adds a `check` target that runs the same commands as the CI `checks` job. The CI workflow adds that `checks` job (ruff, mypy, codespell, bandit, pip-audit, build, `twine check`, clean-environment install test, and coverage), a nightly schedule, and a `dist` artifact that `publish.yml` consumes.

### Changed

- Packaging uses a `src/` layout with the module at `src/duotone_generator.py` and tests under `tests/`. Migration: when invoking the script directly from a source checkout, replace `python3 duotone_generator.py` with `python3 src/duotone_generator.py`; the import name, the `duotonics` console script, and all output contracts are unchanged.
- Runtime dependencies are declared directly in `pyproject.toml` with a `test` extra (`python -m pip install -e ".[test]"`). `requirements.txt` remains available for the development environment and no longer feeds package metadata.
- Pytest runs doctests, treats warnings as errors, reports the ten slowest tests, and excludes the `install`-marked wheel test from the default run. Coverage excludes the `__main__` guard and tkinter GUI entry point and now enforces a 90 percent branch-coverage floor.
- `publish.yml` downloads the distribution artifact built by `tests.yml` instead of rebuilding, and fails when the release tag (`github.ref_name`) does not match the built version.

## [1.1.0] - 2026-11-30

### Added

- Tone curves (`linear`, `gamma`, `sigmoid`, `spline`) applied to the normalized tonal key before blending, exposed as `--curve` on the CLI and as `curve=` in `convert_to_duotone` and `create_duotone_image`. Each curve is a closed, named family with exact black and white endpoints; `linear` remains the default and keeps seeded `srgb` output byte-identical. The selected curve is recorded in a new `curve` column in `colors.csv`, and legacy three-column manifests remain readable and republishable.
- Tritone and quadtone output: each `--colors` specification (and each `colors=` entry in the library) now accepts two to four anchor colors in tonal order, interpolated per channel with `np.interp` over equally spaced tonal positions in the selected blend space, composing with any `--space` and `--curve`. Filenames extend to `NNN_RRGGBB_RRGGBB[_RRGGBB[_RRGGBB]].png`, and `colors.csv`/`metrics.csv` gain `color_3_hex`/`color_4_hex` columns only when a batch uses three or four anchors. Migration: no action needed; pure two-color batches keep the existing color columns, filenames, and byte-identical seeded `srgb` output on the default `linear` curve (the only schema addition is the new `curve` column), and manifests written by earlier releases remain readable and republishable.

### Removed

- Removed the unused `parse_color_pair` helper function. To parse a two-color pair, call `parse_color_spec` instead (it accepts two to four colors) and use the first two entries of the result.

### Changed

- Internal cleanup with no output change: a single shared hex-color pattern, `space`/`curve` validators, variation-filename and sidecar-row builders, and anchor-to-blend-space conversion now back the CLI and library paths, and the image-header reader and transactional batch publisher are split into smaller helpers. This cleanup changes no output: seeded batches, filenames, and CSV schemas stay byte-identical.
- CLI and GUI error handling now catch `ValueError`, `OSError`, and `RuntimeError` instead of every `Exception`; unexpected errors surface as a traceback with a nonzero exit code instead of a one-line `Error:` message.

## [1.0.0] - 2026-11-27

This is the first Duotonics release. It provides the following capabilities:

### Features

- Reproducible batches of 100 duotone variations by default, with configurable variation counts, seeded random color generation, and explicit RGB color pairs.
- Gamma-encoded sRGB, linear-light sRGB (IEC 61966-2-1; Poynton, 2003), and Oklab (Ottosson, 2020) blend spaces.
- JPEG, PNG, and BMP input, with lossless PNG output and variation indices and RGB hex color pairs encoded in filenames.
- `colors.csv` sidecars identifying every color pair and `metrics.csv` sidecars reporting mean, median, and 95th-percentile CIEDE2000 (Sharma, Wu & Dalal, 2005) against an Oklab-rendered perceptual reference.
- Command-line and Python library interfaces, plus optional tkinter file dialogs.
- Source installation with `python -m pip install .`, a `duotonics` console command, and continued direct script execution.
- PyPI packaging and GitHub Actions publishing through PyPI Trusted Publishing.
- Transactional batch output that stages files before publication, preserves unrelated files, and leaves the previous batch unchanged after generation or publication failures.
- Early validation for unsupported, empty, oversized, and undecodable images, invalid colors, and duplicate color pairs.
- Cross-platform tests on Linux, macOS, and Windows across Python 3.9 through 3.13.
- Contribution, code-of-conduct, security, issue-template, and pull-request-template documents.
- Coverage reporting with a measured 75% minimum, static-analysis and security CI jobs, CodeQL analysis, and Dependabot security alerts.
