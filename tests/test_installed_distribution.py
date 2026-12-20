"""
End-to-end check of the built wheel and sdist in fresh virtual environments.

Excluded from the default run by the `install` marker; run with:
    pytest -m install tests/test_installed_distribution.py

Set DUOTONICS_DIST_DIR to test distributions built into that directory
instead of building fresh distributions in a temporary directory.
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


def _distribution_artifacts(
    tmp_path: Path, env: dict[str, str]
) -> tuple[Path, Path]:
    """Return one wheel and one sdist, reusing DUOTONICS_DIST_DIR when set."""
    configured = env.get("DUOTONICS_DIST_DIR")
    if configured:
        dist_dir = Path(configured).resolve()
    else:
        dist_dir = tmp_path / "dist"
        build = _run(
            [sys.executable, "-m", "build", "--outdir", str(dist_dir)],
            cwd=ROOT,
            env=env,
        )
        assert build.returncode == 0, build.stdout + build.stderr
    wheels = sorted(dist_dir.glob("*.whl"))
    sdists = sorted(dist_dir.glob("*.tar.gz"))
    assert len(wheels) == 1, f"Expected one wheel in {dist_dir}, found {wheels}"
    assert len(sdists) == 1, f"Expected one sdist in {dist_dir}, found {sdists}"
    return wheels[0], sdists[0]


def _verify_installed_distribution(
    tmp_path: Path, artifact: Path, label: str, env: dict[str, str]
) -> None:
    """Install one distribution artifact and exercise its CLI in a clean venv."""
    venv_dir = tmp_path / f"venv-{label}"
    venv.EnvBuilder(with_pip=True, clear=True).create(venv_dir)
    venv_python, duotonics = _venv_paths(venv_dir)

    install = _run(
        [str(venv_python), "-m", "pip", "install", str(artifact)],
        cwd=tmp_path,
        env=env,
    )
    assert install.returncode == 0, install.stdout + install.stderr

    help_result = _run([str(duotonics), "--help"], cwd=tmp_path, env=env)
    assert help_result.returncode == 0, help_result.stderr
    assert "usage:" in help_result.stdout.lower()
    assert "--version" in help_result.stdout

    version_result = _run([str(duotonics), "--version"], cwd=tmp_path, env=env)
    assert version_result.returncode == 0, version_result.stderr
    assert dg.__version__ in version_result.stdout

    import_result = _run(
        [
            str(venv_python),
            "-c",
            "import duotone_generator; print(duotone_generator.__version__)",
        ],
        cwd=tmp_path,
        env=env,
    )
    assert import_result.returncode == 0, import_result.stderr
    assert import_result.stdout.strip() == dg.__version__

    out_dir = tmp_path / f"batch-{label}"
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

    broken_jpeg = tmp_path / "broken.jpg"
    broken_jpeg.write_bytes(b"\xff\xd8\xff\xd9")
    invalid_jpeg = _run(
        [
            str(duotonics),
            str(broken_jpeg),
            "--count", "1",
            "--output-dir", str(tmp_path / f"jpeg-error-{label}"),
        ],
        cwd=tmp_path,
        env=env,
    )
    assert invalid_jpeg.returncode == 1
    assert "Failed to read JPEG dimensions" in invalid_jpeg.stderr

    manifest_dir = tmp_path / f"manifest-error-{label}"
    manifest_folder = manifest_dir / "sample_duotone_variations"
    manifest_folder.mkdir(parents=True)
    (manifest_folder / "colors.csv").write_text("not a manifest", encoding="utf-8")
    invalid_manifest = _run(
        [
            str(duotonics),
            str(SAMPLE_IMAGE),
            "--count", "1",
            "--output-dir", str(manifest_dir),
        ],
        cwd=tmp_path,
        env=env,
    )
    assert invalid_manifest.returncode == 1
    assert "Invalid batch manifest" in invalid_manifest.stderr

    conflict_dir = tmp_path / f"conflict-{label}"
    conflict_folder = conflict_dir / "sample_duotone_variations"
    conflict_folder.mkdir(parents=True)
    conflict = conflict_folder / "000_390C8C_7D7247.png"
    conflict.write_bytes(b"unowned")
    conflict_result = _run(
        [
            str(duotonics),
            str(SAMPLE_IMAGE),
            "--count", "1",
            "--seed", "42",
            "--output-dir", str(conflict_dir),
        ],
        cwd=tmp_path,
        env=env,
    )
    assert conflict_result.returncode == 1
    assert "conflicts with an unowned file" in conflict_result.stderr
    assert conflict.read_bytes() == b"unowned"


def test_built_distributions_install_and_run_in_clean_environments(tmp_path):
    env = os.environ.copy()
    env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    wheel, sdist = _distribution_artifacts(tmp_path, env)
    _verify_installed_distribution(tmp_path, wheel, "wheel", env)
    _verify_installed_distribution(tmp_path, sdist, "sdist", env)
