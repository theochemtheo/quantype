"""Pickled and deep-copied units and quantities keep their kind's identity."""

from __future__ import annotations

import copy
import operator
import pickle
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import numpy.typing as npt
import pytest

from quantype import Energy, Force, Length, Temperature, u
from quantype._internal._semantics import KINDS, Kind
from quantype.systems import ASE

if TYPE_CHECKING:
    from collections.abc import Callable

    from quantype._internal._unit import Unit


def _pickled[T](value: T) -> T:
    return cast("T", pickle.loads(pickle.dumps(value)))  # noqa: S301 -- bytes this test wrote


COPIES = pytest.mark.parametrize(
    "duplicate", [_pickled, copy.deepcopy], ids=["pickle", "deepcopy"]
)
UNITS = pytest.mark.parametrize(
    "unit",
    [u.eV, Force.unit_named("eV/Å"), u.degC],
    ids=["catalogue", "composed", "affine"],
)


@COPIES
@UNITS
def test_unit_copies_keep_their_kind(
    duplicate: Callable[[Unit[Any]], Unit[Any]], unit: Unit[Any]
) -> None:
    hash(unit)

    restored = duplicate(unit)

    assert restored.semantic is unit.semantic
    assert restored == unit
    assert hash(restored) == hash(unit)
    assert type(restored) is type(unit)


def test_pickled_units_leave_their_cached_hash_behind() -> None:
    hash(u.eV)
    assert "_hash" not in _pickled(u.eV).__dict__


def test_composed_semantics_resolve_to_registered_kinds() -> None:
    density = (1.0 * u.eV) / (1.0 * u.angstrom) ** 3
    restored = _pickled(density)
    assert restored + density == 2 * density


@COPIES
def test_bare_kinds_are_the_registered_instance(
    duplicate: Callable[[Kind], Kind],
) -> None:
    assert duplicate(KINDS["Energy"]) is KINDS["Energy"]
    assert copy.copy(KINDS["Energy"]) is KINDS["Energy"]


def test_an_unregistered_kind_refuses_to_pickle() -> None:
    stray = Kind("Energy", (0, 1, 0, 0, 0, 0, 0, 0), "eV")
    with pytest.raises(pickle.PicklingError, match="no catalogue registers it"):
        pickle.dumps(stray)


ENERGIES = pytest.mark.parametrize(
    "energy",
    [Energy[float, ASE](1.0, u.eV), Energy[float](1.0, u.eV)],
    ids=["ASE", "NoSystem"],
)
FORCES = pytest.mark.parametrize(
    "forces",
    [
        Force[npt.NDArray[np.float64], ASE](
            np.array([1.0, -2.0, 3.0]), Force.unit_named("eV/Å")
        ),
        Force[npt.NDArray[np.float64]](
            np.array([1.0, -2.0, 3.0]), Force.unit_named("eV/Å")
        ),
    ],
    ids=["ASE", "NoSystem"],
)


@COPIES
@ENERGIES
def test_scalar_quantities_interoperate_after_a_copy(
    duplicate: Callable[[Any], Any], energy: Energy[float, Any]
) -> None:
    restored = duplicate(energy)

    assert restored == energy
    assert restored.to(u.hartree) == energy.to(u.hartree)
    assert restored + energy == 2 * energy


@COPIES
@FORCES
def test_array_quantities_interoperate_after_a_copy(
    duplicate: Callable[[Any], Any], forces: Force[npt.NDArray[np.float64], Any]
) -> None:
    restored = duplicate(forces)

    assert np.all(restored == forces)
    np.testing.assert_array_equal(
        (restored + forces).magnitude(Force.unit_named("eV/Å")),
        (2 * forces).magnitude(Force.unit_named("eV/Å")),
    )


@COPIES
def test_temperatures_keep_their_affine_kind(duplicate: Callable[[Any], Any]) -> None:
    point = Temperature[float](20.0, u.degC)
    restored = duplicate(point)
    assert restored == point
    assert (restored - point).magnitude(u.delta_K) == 0.0


def test_quantities_cross_a_spawned_process() -> None:
    length = Length[float, ASE](1.5, u.angstrom)
    with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as pool:
        total: Any = pool.submit(operator.add, length, length).result()
        scaled: Any = pool.submit(operator.mul, 2.0, u.nm).result()
    assert total == 2 * length
    assert total + length == 3 * length
    assert scaled == Length[float](2.0, u.nm)


def test_torch_quantities_survive_a_pickle() -> None:
    torch = pytest.importorskip("torch")
    lengths = u.angstrom(torch.tensor([1.0, 2.0], dtype=torch.float64))

    restored = _pickled(lengths)

    assert torch.equal(
        (restored + lengths).magnitude(u.angstrom),
        torch.tensor([2.0, 4.0], dtype=torch.float64),
    )


def test_jax_quantities_survive_a_pickle() -> None:
    jnp = pytest.importorskip("jax.numpy")
    lengths = u.angstrom(jnp.array([1.0, 2.0]))

    restored = _pickled(lengths)

    np.testing.assert_array_equal(
        (restored + lengths).magnitude(u.angstrom), [2.0, 4.0]
    )
