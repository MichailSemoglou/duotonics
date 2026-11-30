# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.1.0] - 2026-11-30

### Added

- Tone curves (`linear`, `gamma`, `sigmoid`, `spline`) applied to the normalized tonal key before blending, exposed as `--curve` on the CLI and as `curve=` in `convert_to_duotone` and `create_duotone_image`. Each curve is a closed, named family with exact black and white endpoints; `linear` remains the default and keeps seeded `srgb` output byte-identical. The selected curve is recorded in a new `curve` column in `colors.csv`, and legacy three-column manifests remain readable and republishable.
- Tritone and quadtone output: each `--colors` specification (and each `colors=` entry in the library) now accepts two to four anchor colors in tonal order, interpolated per channel with `np.interp` over equally spaced tonal positions in the selected blend space, composing with any `--space` and `--curve`. Filenames extend to `NNN_RRGGBB_RRGGBB[_RRGGBB[_RRGGBB]].png`, and `colors.csv`/`metrics.csv` gain `color_3_hex`/`color_4_hex` columns only when a batch uses three or four anchors. Migration: no action needed; pure two-color batches keep the existing color columns, filenames, and byte-identical seeded `srgb` output on the default `linear` curve (the only schema addition is the new `curve` column), and manifests written by earlier releases remain readable and republishable.

### Removed

- Removed the unused `parse_color_pair` helper function. To parse a two-color pair, call `parse_color_spec` instead (it accepts two to four colors) and use the first two entries of the result.

### Changed

- Internal cleanup with no output change: a single shared hex-color pattern, `space`/`curve` validators, variation-filename and sidecar-row builders, and anchor-to-blend-space conversion now back the CLI and library paths, and the image-header reader and transactional batch publisher are split into smaller helpers. This cleanup changes no output: seeded batches, filenames, and CSV schemas stay byte-identical.
- CLI and GUI error handling now catch `ValueError`, `OSError`, and `RuntimeError` instead of every `Exception`; unexpected errors surface as a traceback with a nonzero exit code instead of a one-line `Error:` message.

## [1.0.0]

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
