"""On Python 3.15, ``__lazy_modules__`` defers imports a module does not run."""

from __future__ import annotations

import importlib.util
import subprocess
import sys

import pytest

lazy_imports = pytest.mark.skipif(
    sys.version_info < (3, 15), reason="lazy imports arrived in Python 3.15"
)


def _loaded_after(code: str, candidates: tuple[str, ...]) -> list[str]:
    script = (
        f"{code}\nimport sys\nprint(*(m for m in {candidates!r} if m in sys.modules))"
    )
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-X", "lazy_imports=normal", "-c", script],
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.split()


@lazy_imports
@pytest.mark.parametrize(
    ("code", "deferred"),
    [
        pytest.param(
            "import quantype.serialization", ("json", "numpy"), id="serialization"
        ),
        pytest.param("import quantype.testing", ("numpy",), id="testing"),
        pytest.param(
            "import quantype.codegen",
            ("shutil", "subprocess", "tempfile"),
            id="codegen",
        ),
        pytest.param(
            """
import pydantic
from quantype import Energy
class Model(pydantic.BaseModel):
    energy: Energy[float]
""",
            ("numpy",),
            id="pydantic-model",
        ),
    ],
)
def test_import_defers_what_the_module_does_not_run(
    code: str, deferred: tuple[str, ...]
) -> None:
    assert _loaded_after(code, deferred) == []


@lazy_imports
def test_utorch_loads_torch_on_first_use() -> None:
    if importlib.util.find_spec("torch") is None:
        pytest.skip("torch is not installed")
    assert _loaded_after("import quantype.utorch", ("torch",)) == []
    code = """
from quantype import Energy, Force, Length, u, utorch
import torch
x = Length[torch.Tensor](torch.tensor([1.0, 2.0], requires_grad=True), u.nm)
energy = Energy[torch.Tensor]((x.magnitude(u.angstrom) ** 2).sum(), u.eV)
assert isinstance(utorch.grad(energy, x), Force)
"""
    assert _loaded_after(code, ("torch",)) == ["torch"]


def test_a_submodule_import_registers_the_builtin_kinds() -> None:
    # Importing the package must load quantype._generated eagerly: core finds
    # each kind's class there, so deferring it breaks unit calls.
    code = "from quantype.units import nm\nassert type(nm(2.0)).__name__ == 'Length'"
    assert _loaded_after(code, ("quantype._generated",)) == ["quantype._generated"]
