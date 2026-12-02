"""Run a generated application package in isolated processes."""

from __future__ import annotations

import importlib.util
import shlex
import subprocess
import sys
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from pathlib import Path


def _run(project: Path, *command: str) -> None:
    result = subprocess.run(  # noqa: S603 -- fixed test/checker commands, no shell
        command,
        cwd=project,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, (
        f"Command: {shlex.join(command)}\n"
        f"Working directory: {project}\n"
        f"Exit code: {result.returncode}\n"
        f"stdout:\n{result.stdout}\n"
        f"stderr:\n{result.stderr}"
    )


@pytest.mark.parametrize(
    "case",
    [
        "physical_algebra",
        "serialization_roundtrip",
        "pickle_keeps_the_catalogue",
        "math_preserves_catalogue",
        "temperature_difference",
        "structural_reciprocals",
        "portable_unit_factors",
        "unit_systems_cover_new_kinds",
        "unit_lookup",
        "kind_names_on_classes",
        "quantity_annotations",
    ],
)
def test_generated_runtime(generated_project: Path, case: str) -> None:
    _run(
        generated_project,
        sys.executable,
        "-m",
        "pytest",
        "-q",
        f"runtime_cases.py::test_{case}",
    )


def test_builtin_product_does_not_wait_for_an_application_table(
    generated_project: Path,
) -> None:
    _run(
        generated_project,
        sys.executable,
        "-c",
        """\
import importlib
import sys
from concurrent.futures import ThreadPoolExecutor
from importlib.machinery import PathFinder
from threading import Event

import labquantities
from quantype import Length, Time, u

loading = Event()
builtin_finished = Event()


class ApplicationProducts:
    def find_spec(self, fullname, path=None, target=None):
        if fullname != "labquantities.products":
            return None
        spec = PathFinder.find_spec(fullname, path)
        execute = spec.loader.exec_module

        def pause(module):
            loading.set()
            assert builtin_finished.wait(5), "blocked on an unrelated table"
            execute(module)

        spec.loader.exec_module = pause
        return spec


left = Length.from_magnitude(2.0, u.nm)
right = Time.from_magnitude(3.0, u.fs)
sys.meta_path.insert(0, ApplicationProducts())
with ThreadPoolExecutor(max_workers=1) as pool:
    application = pool.submit(importlib.import_module, "labquantities.products")
    try:
        assert loading.wait(5)
        assert type(left * right).__name__ == "LengthTime"
    finally:
        builtin_finished.set()
    products = application.result(timeout=5)

lab_left = labquantities.Length.from_magnitude(2.0, labquantities.u.nm)
lab_right = labquantities.Time.from_magnitude(3.0, labquantities.u.fs)
assert type(lab_left * lab_right) is products.LengthTime
""",
    )


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_generated_backend(generated_project: Path, backend: str) -> None:
    if importlib.util.find_spec(backend) is None:
        pytest.skip(f"{backend} is not installed")
    _run(
        generated_project,
        sys.executable,
        "-m",
        "pytest",
        "-q",
        f"{backend}_example.py",
    )
