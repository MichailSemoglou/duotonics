"""
Execute the CLI examples documented in README.md.

The README bash blocks and inline code spans that invoke `duotonics` are
parsed, the fixture placeholders are bound to a temporary image, and each
command runs through the console entry point so documented usage cannot
drift from the implementation.
"""

from __future__ import annotations

import re
import shlex
from pathlib import Path

import cv2
import numpy as np
import pytest

import duotone_generator as dg

README = Path(__file__).resolve().parent.parent / "README.md"
INLINE_CODE_RE = re.compile(r"`([^`]+)`")
PLACEHOLDERS = frozenset({"photo.png", "path/to/image.png"})


def _documented_cli_commands() -> list[list[str]]:
    """Collect runnable duotonics CLI examples from README code and inline spans."""
    commands: list[list[str]] = []
    in_fence = False
    for line in README.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            continue
        candidates = [stripped] if in_fence else INLINE_CODE_RE.findall(stripped)
        for candidate in candidates:
            if not candidate.startswith("duotonics "):
                continue
            if "[" in candidate:
                continue  # synopsis line with optional arguments
            commands.append(shlex.split(candidate))
    return commands


def _write_source_image(folder: Path) -> Path:
    """Write the small source image referenced by README examples."""
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    image[:] = (90, 140, 200)
    path = folder / "photo.png"
    assert cv2.imwrite(str(path), image)
    return path


def test_readme_documents_runnable_cli_examples():
    commands = _documented_cli_commands()
    assert ["duotonics", "--version"] in commands
    assert any("--space" in command for command in commands)
    assert any("--colors" in command for command in commands)


def test_readme_cli_examples_run(tmp_path, monkeypatch, capsys):
    commands = _documented_cli_commands()
    for index, command in enumerate(commands):
        workdir = tmp_path / f"example_{index}"
        workdir.mkdir()
        source = _write_source_image(workdir)
        args = [
            str(source) if arg in PLACEHOLDERS else arg
            for arg in command[1:]
        ]
        monkeypatch.chdir(workdir)

        if "--version" in args:
            with pytest.raises(SystemExit) as exc_info:
                dg.main(args)
            assert exc_info.value.code == 0
            assert dg.__version__ in capsys.readouterr().out
            continue

        dg.main(args)
        output = workdir / "photo_duotone_variations"
        assert output.is_dir()
        assert list(output.glob("*.png"))
        assert (output / "colors.csv").is_file()
        assert (output / "metrics.csv").is_file()
