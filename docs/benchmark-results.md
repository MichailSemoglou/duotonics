# Batch benchmark results

Recorded with `python tests/benchmark_batch.py` on 2026-12-20 for
Duotonics 1.2.1.

## Environment

- Platform: macOS 26.4.1 (arm64)
- Python: CPython 3.13.7
- OpenCV: 4.14.0
- NumPy: 2.4.4

## Command

```bash
python tests/benchmark_batch.py
```

## Output

```text
Duotonics batch benchmark
image: sample.png (64x64)
variations: 100
repeats: 3
python: 3.13.7
opencv: 4.14.0
numpy: 2.4.4
run 1: 0.121 s
run 2: 0.116 s
run 3: 0.117 s
best: 0.116 s
median: 0.117 s
```

## Notes

The benchmark times three seeded batches of 100 variations over the bundled
64x64 `tests/data/sample.png`, including PNG encoding, sidecar writing, and
transactional publication. Compare timings only on the same platform and
dependency versions, or rerun the command locally; this file records one
reference point, not a performance guarantee.
