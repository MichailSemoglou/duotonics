"""
End-to-end check of the built wheel in a fresh virtual environment.

Excluded from the default run by the `install` marker; run with:
    pytest -m install tests/test_installed_distribution.py
"""

from __future__ import annotations

import os
import subprocess
import sys
import venv
from pathlib import Path

import cv2
import pytest

import duotone_generator as dg

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_IMAGE = Path(__file__).resolve().parent / "data" / "sample.png"

pytestmark = pytest.mark.install


def _venv_paths(venv_dir: Path) -> tuple[Path, Path]:
    """Return the interpreter and console script paths inside a virtualenv."""
    if os.name == "nt":
        scripts = venv_dir / "Scripts"
        return scripts / "python.exe", scripts / "duotonics.exe"
    scripts = venv_dir / "bin"
    return scripts / "python", scripts / "duotonics"


def _run(
    args: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a command and return its captured result."""
    return subprocess.run(
        args,
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_built_wheel_installs_and_runs_in_a_clean_environment(tmp_path):
    env = os.environ.copy()
    env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"

    dist_dir = tmp_path / "dist"
    build = _run(
        [sys.executable, "-m", "build", "--wheel", "--outdir", str(dist_dir)],
        cwd=ROOT,
        env=env,
    )
    assert build.returncode == 0, build.stdout + build.stderr
    wheels = sorted(dist_dir.glob("*.whl"))
    assert len(wheels) == 1
    wheel = wheels[0]

    venv_dir = tmp_path / "venv"
    venv.EnvBuilder(with_pip=True, clear=True).create(venv_dir)
    venv_python, duotonics = _venv_paths(venv_dir)

    install = _run(
        [str(venv_python), "-m", "pip", "install", str(wheel)],
        cwd=tmp_path,
        env=env,
    )
    assert install.returncode == 0, install.stdout + install.stderr

    help_result = _run([str(duotonics), "--help"], cwd=tmp_path)
    assert help_result.returncode == 0, help_result.stderr
    assert "usage:" in help_result.stdout.lower()
    assert "--version" in help_result.stdout

    version_result = _run([str(duotonics), "--version"], cwd=tmp_path)
    assert version_result.returncode == 0, version_result.stderr
    assert dg.__version__ in version_result.stdout

    marker = _run(
        [
            str(venv_python),
            "-c",
            "from pathlib import Path; import duotone_generator; "
            "print(Path(duotone_generator.__file__).with_name('py.typed').is_file())",
        ],
        cwd=tmp_path,
    )
    assert marker.returncode == 0, marker.stderr
    assert marker.stdout.strip() == "True"

    out_dir = tmp_path / "batch"
    batch = _run(
        [
            str(duotonics),
            str(SAMPLE_IMAGE),
            "--count", "2",
            "--seed", "42",
            "--output-dir", str(out_dir),
        ],
        cwd=tmp_path,
        env=env,
    )
    assert batch.returncode == 0, batch.stderr
    assert "2 duotone variations generated successfully" in batch.stdout
    folder = out_dir / "sample_duotone_variations"
    outputs = sorted(folder.glob("*.png"))
    assert len(outputs) == 2
    assert (folder / "colors.csv").is_file()
    assert (folder / "metrics.csv").is_file()
    assert cv2.imread(str(outputs[0])).shape == (64, 64, 3)
