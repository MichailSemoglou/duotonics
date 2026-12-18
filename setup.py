"""Setuptools build hooks for the single-module distribution."""

from __future__ import annotations

from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py


class BuildPyWithTypedMarker(build_py):
    """Copy the PEP 561 marker beside the built module.

    ``py-modules`` does not support package data, so ``src/py.typed`` is
    copied into the build directory explicitly to ship it in the wheel.
    """

    def run(self) -> None:
        super().run()
        marker = Path(__file__).resolve().parent / "src" / "py.typed"
        build_lib = Path(self.build_lib)
        build_lib.mkdir(parents=True, exist_ok=True)
        (build_lib / marker.name).write_bytes(marker.read_bytes())


setup(cmdclass={"build_py": BuildPyWithTypedMarker})
