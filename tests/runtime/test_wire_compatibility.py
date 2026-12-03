"""Data quantype 1.0 wrote, which every 1.x release must read with its meaning.

See tests/fixtures/wire_1_0/README.md. The expected values are physical facts,
not the output of the current writer.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import numpy.typing as npt
import pytest
from pydantic import TypeAdapter

from quantype import (
    Angle,
    Energy,
    Force,
    Length,
    Mass,
    Pressure,
    Temperature,
    TemperatureDifference,
    u,
)
from quantype.serialization import load_npz
from quantype.systems import SI, Metal, Real

if TYPE_CHECKING:
    from quantype.core import Unit

DATA = Path(__file__).parents[1] / "fixtures/wire_1_0"
WIRE = cast(
    "dict[str, dict[str, object]]", json.loads((DATA / "quantities.json").read_text())
)

# Exact in the SI since 2019.
ELEMENTARY_CHARGE = 1.602176634e-19
AVOGADRO = 6.02214076e23
# CODATA 2022, the default edition throughout 1.x.
HARTREE_IN_EV = 27.211386245981

JSON_CASES: list[tuple[str, object, Unit[Any], float | list[float]]] = [
    ("room_temperature", Temperature, u.K, 298.15),
    ("warming", TemperatureDifference, u.delta_K, 10.0),
    ("bond_lengths", Length, u.nm, [0.1, 0.25]),
    ("metal_pressure", Pressure, u.pascal, 1.5e5),
    ("real_mass", Mass, u.kg, 12e-3 / AVOGADRO),
    ("force", Force, u.newton, 2 * ELEMENTARY_CHARGE / 1e-9),
    ("right_angle", Angle, u.radian, math.pi / 2),
    ("barrier", Energy, u.eV, 0.5 * HARTREE_IN_EV),
]


def _dynamic(cls: object) -> Any:  # noqa: ANN401 -- runtime-chosen quantity classes
    return cls


@pytest.mark.parametrize(("name", "kind", "unit", "expected"), JSON_CASES)
def test_json_parses(
    name: str, kind: object, unit: Unit[Any], expected: float | list[float]
) -> None:
    quantity = _dynamic(kind).parse(WIRE[name])
    np.testing.assert_allclose(quantity.magnitude(unit), expected, rtol=1e-12)


@pytest.mark.parametrize(("name", "kind", "unit", "expected"), JSON_CASES)
def test_json_validates_into_si(
    name: str, kind: object, unit: Unit[Any], expected: float | list[float]
) -> None:
    storage = npt.NDArray[np.float64] if isinstance(expected, list) else float
    adapter: TypeAdapter[Any] = TypeAdapter(_dynamic(kind)[storage, SI])
    quantity = adapter.validate_json(json.dumps(WIRE[name]))
    assert quantity.system is SI
    np.testing.assert_allclose(quantity.magnitude(unit), expected, rtol=1e-12)


def test_json_from_lammps_systems_keeps_their_numbers() -> None:
    assert Pressure[float, Metal].parse(WIRE["metal_pressure"]).value == 1.5
    assert Mass[float, Real].parse(WIRE["real_mass"]).value == 12.0


@pytest.mark.parametrize(
    ("name", "target", "unit", "expected", "dtype"),
    [
        (
            "positions",
            Length[npt.NDArray[np.float64]],
            u.nm,
            [[0.0, 0.1, 0.2], [0.3, 0.4, 0.55]],
            np.float64,
        ),
        (
            "temperatures",
            Temperature[npt.NDArray[np.float64]],
            u.K,
            [293.15, 298.65],
            np.float64,
        ),
        ("energies", Energy[npt.NDArray[np.float32]], u.eV, [1.0, -0.25], np.float32),
        ("pressure", Pressure[npt.NDArray[np.float64]], u.pascal, 1.5e5, np.float64),
        (
            "no_forces",
            Force[npt.NDArray[np.float64]],
            u.newton,
            np.zeros((0, 3)),
            np.float64,
        ),
    ],
)
def test_npz_loads(
    name: str,
    target: object,
    unit: Unit[Any],
    expected: float | list[list[float]] | list[float] | npt.NDArray[np.float64],
    dtype: type[np.floating[Any]],
) -> None:
    magnitude = load_npz(DATA / "archive.npz", name, _dynamic(target)).magnitude(unit)
    assert magnitude.dtype == dtype
    assert magnitude.shape == np.shape(expected)
    np.testing.assert_allclose(
        magnitude, expected, rtol=1e-6 if dtype is np.float32 else 1e-12
    )
    assert isinstance(magnitude, np.ndarray)
