"""Run a generated application package in isolated processes."""

from __future__ import annotations

import importlib.util
import shlex
import subprocess
import sys
import zipfile
from importlib.metadata import version
from pathlib import Path

import pytest

from quantype.catalogue import GENERATED_FORMAT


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
        "system_units_decode_without_the_system",
        "inherited_system_bases",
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


def test_generated_converter_union(generated_project: Path) -> None:
    _run(generated_project, sys.executable, "float_union.py")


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


FORMATS = Path(__file__).parents[1] / "fixtures/generated_formats"
FROZEN_USE = """\
import math
import pickle

import frozencatalogue.numpy as qnp
from frozencatalogue import Length, Pressure, SurfaceTension, Temperature, u
from frozencatalogue.products import LengthTime

tension = Pressure[float](3, u.pressure.pascal) * Length[float](2, u.length.meter)
assert type(tension) is SurfaceTension
assert math.isclose((tension / (2 * u.length.meter)).magnitude(u.pressure.pascal), 3)
assert type(Length[float](2, u.nm) * (3 * u.fs)) is LengthTime
assert qnp.sqrt(Length[float](3, u.nm) ** 2).magnitude(u.nm) == 3
assert Length[float](1, u.lab_sqrt2).magnitude(u.lab_sqrt2) == 1
assert Temperature[float](0, u.lab_point).magnitude(u.K) == 1.5
assert pickle.loads(pickle.dumps(tension)) == tension
length = Length[float](2, u.length.nanometer)
assert Length.parse(length.to_dict()) == length
"""


def _frozen(tmp_path: Path, generated_format: int) -> Path:
    with zipfile.ZipFile(FORMATS / f"format-{generated_format}.zip") as archive:
        archive.extractall(tmp_path)
    return tmp_path


FROZEN_ADAPTERS = {
    "jax": """\
import jax

import frozencatalogue.ujax
from frozencatalogue import Length, u

leaves, _ = jax.tree_util.tree_flatten(Length[jax.Array]([1.0, 2.0], u.nm))
assert len(leaves) == 1
""",
    "torch": """\
import frozencatalogue.utorch

assert callable(frozencatalogue.utorch.grad)
""",
}


def _refused(project: Path, code: str) -> str:
    result = subprocess.run(  # noqa: S603 -- fixed interpreter command, no shell
        [sys.executable, "-c", code],
        cwd=project,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    return result.stderr.strip().splitlines()[-1]


def test_package_frozen_in_the_current_format_works(tmp_path: Path) -> None:
    # A change to the private modules a generated package calls must increment
    # GENERATED_FORMAT and freeze a new archive with
    # scripts/freeze_generated_package.py.
    _run(_frozen(tmp_path, GENERATED_FORMAT), sys.executable, "-c", FROZEN_USE)


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_package_frozen_in_the_current_format_adapts(
    tmp_path: Path, backend: str
) -> None:
    if importlib.util.find_spec(backend) is None:
        pytest.skip(f"{backend} is not installed")
    project = _frozen(tmp_path, GENERATED_FORMAT)
    _run(project, sys.executable, "-c", FROZEN_ADAPTERS[backend])


@pytest.mark.parametrize("module", ["labquantities", "labquantities.numpy"])
def test_generated_package_refuses_another_format(
    generated_project: Path, module: str
) -> None:
    reader = GENERATED_FORMAT + 1
    code = (
        "import quantype.catalogue as catalogue\n"
        f"catalogue.GENERATED_FORMAT = {reader}\n"
        f"import {module}\n"
    )
    assert _refused(generated_project, code) == (
        f"ImportError: labquantities was generated in format {GENERATED_FORMAT}, "
        f"but quantype {version('quantype')} reads format {reader}. "
        "Regenerate labquantities with quantype.codegen.generate."
    )


@pytest.mark.parametrize(
    "generated_format",
    sorted(
        number
        for archive in FORMATS.glob("format-*.zip")
        if (number := int(archive.stem.removeprefix("format-"))) != GENERATED_FORMAT
    ),
)
def test_package_frozen_in_an_earlier_format_names_the_fix(
    tmp_path: Path, generated_format: int
) -> None:
    project = _frozen(tmp_path, generated_format)
    assert _refused(project, "import frozencatalogue").endswith(
        "Regenerate frozencatalogue with quantype.codegen.generate."
    )
