"""Storage guarantees that readers handing out read-only arrays rely on."""

from __future__ import annotations

import sys
from collections.abc import Callable
from types import ModuleType
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import numpy.typing as npt
import pytest

import quantype
import quantype.numpy as qnp
from quantype import (
    Dimensionless,
    Energy,
    Force,
    Length,
    Quantity,
    Temperature,
    Time,
    Unit,
    u,
)
from quantype.catalogue import builtin_catalogue
from quantype.products import (
    LengthEnergy,
    LengthTime,
    TemperaturePerTemperatureDifference,
)
from quantype.systems import ASE, SI, Atomistic, NoSystem

if TYPE_CHECKING:
    from pathlib import Path

IN_PLACE = (
    "__iadd__",
    "__isub__",
    "__imul__",
    "__itruediv__",
    "__ifloordiv__",
    "__imod__",
    "__ipow__",
    "__imatmul__",
    "__setitem__",
    "__delitem__",
)


def _read_only(shape: tuple[int, ...] = (4, 3)) -> npt.NDArray[np.float64]:
    raw = np.arange(float(np.prod(shape))).reshape(shape)
    raw.flags.writeable = False
    return raw


def test_from_value_keeps_the_array_it_is_given() -> None:
    raw = _read_only()
    for forces in (
        Force.from_value(raw, Atomistic),
        Force.from_value(raw, SI),
    ):
        assert forces.value is raw
        assert not forces.value.flags.writeable


def test_trusted_scalar_wraps_work_during_numpy_import(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    unit = u.nm
    monkeypatch.setitem(sys.modules, "numpy", ModuleType("numpy"))
    length = Length.from_value(2, SI)
    assert length.value == 2
    assert (length * length).value == 4
    assert Length.from_magnitude(2, unit).magnitude() == 2
    assert (unit(1.0) + u.angstrom(1.0)).magnitude(unit) == 1.1


def test_construction_without_a_system_keeps_the_array_it_is_given() -> None:
    raw = _read_only()
    for unit in (u.eV_per_angstrom, u.hartree_per_bohr):
        forces = Force[npt.NDArray[np.float64]](raw, unit)
        assert forces.magnitude(unit) is raw
        assert forces.magnitude() is raw


def test_the_storage_unit_test_is_exact_equality() -> None:
    assert Atomistic.unit_for(Force) == u.eV_per_angstrom
    assert SI.unit_for(Force) == u.newton
    assert Atomistic.unit_for(Force) != u.hartree_per_bohr
    renamed = Force.define_unit("lab:eV_per_A", reference=u.eV_per_angstrom)
    assert renamed.scale == u.eV_per_angstrom.scale
    assert Atomistic.unit_for(Force) != renamed


def test_from_magnitude_keeps_the_array_it_is_given() -> None:
    raw = _read_only()
    forces = Force.from_magnitude(raw, u.hartree_per_bohr)
    assert forces.magnitude() is raw
    assert forces.magnitude(u.hartree_per_bohr) is raw
    assert not forces.magnitude().flags.writeable
    assert forces.system is NoSystem
    assert forces.unit is u.hartree_per_bohr


def test_from_magnitude_matches_typed_construction() -> None:
    raw = _read_only()
    trusted = Force.from_magnitude(raw, u.hartree_per_bohr)
    typed = Force[npt.NDArray[np.float64]](raw, u.hartree_per_bohr)
    assert repr(trusted) == repr(typed)
    assert np.all(trusted == typed)
    assert repr(Energy.from_magnitude(1.5, u.hartree)) == repr(
        Energy[float](1.5, u.hartree)
    )


@pytest.mark.parametrize("raw", [1.5, 2, np.float32(1.5), np.ones(2, np.float32)])
def test_from_magnitude_keeps_numbers_of_any_storage(raw: object) -> None:
    energy = Energy.from_magnitude(raw, u.eV)
    assert energy.magnitude() is raw
    assert energy.magnitude(u.eV) is raw


def test_from_magnitude_wraps_a_product_class_in_a_composed_unit() -> None:
    unit = LengthTime.unit_named("nm·fs")
    product = LengthTime.from_magnitude(2.0, unit)
    assert isinstance(product, LengthTime)
    assert product.unit is unit
    assert product == Length[float](2.0, u.nm) * Time[float](1.0, u.fs)


def test_from_magnitude_keeps_equivalent_reference_product_unit() -> None:
    unit = TemperaturePerTemperatureDifference.unit_named("K/delta_K")
    raw = _read_only()
    wrapped = TemperaturePerTemperatureDifference.from_magnitude(raw, unit)
    typed = TemperaturePerTemperatureDifference[npt.NDArray[np.float64]](raw, unit)
    assert wrapped.unit is unit
    assert wrapped.magnitude(unit) is raw
    assert np.all(wrapped == typed)


def test_from_magnitude_rejects_a_quantity() -> None:
    with pytest.raises(TypeError, match="raw numbers"):
        Force.from_magnitude(Force[float](1.0, u.eV_per_angstrom), u.eV_per_angstrom)


def test_from_magnitude_rejects_a_unit_of_another_kind() -> None:
    with pytest.raises(ValueError, match="Expected Force; received Energy"):
        Force.from_magnitude(np.ones(3), cast("Any", u.eV))


@pytest.mark.parametrize(
    ("cls", "unit", "stored"),
    [
        (Temperature, u.degC, "K"),
        (Dimensionless, Dimensionless.unit_named("nm/Å"), "plain numbers"),
    ],
)
def test_from_magnitude_rejects_units_that_store_in_another_unit(
    cls: type[Quantity[Any, Any, Any]], unit: Unit[Any], stored: str
) -> None:
    with pytest.raises(
        ValueError, match=rf"stored as {stored}, .*construct with \w+\[\.\.\.\]"
    ):
        cls.from_magnitude(np.ones(3), unit)


@pytest.mark.parametrize("raw", [True, np.ones(2, np.int64), "1.0"])
def test_from_magnitude_rejects_what_from_value_rejects(raw: object) -> None:
    with pytest.raises(TypeError, match="from_magnitude needs"):
        Energy.from_magnitude(raw, u.eV)


def test_from_magnitude_needs_a_named_class() -> None:
    with pytest.raises(TypeError, match="named quantity class"):
        cast("Any", Quantity).from_magnitude(1.0, u.eV)


def _stored(quantity: Quantity[Any, Any, Any]) -> object:
    seen: list[object] = []

    def record(raw: object) -> object:
        seen.append(raw)
        return raw

    quantity.apply(record)
    return seen[0]


F64 = npt.NDArray[np.float64]
F32 = npt.NDArray[np.float32]
Construct = Callable[[F64], Quantity[Any, Any, Any]]


KEEPS: list[Construct] = [
    lambda raw: Force[F64](raw, u.hartree_per_bohr),
    lambda raw: Force[F64](raw, u.hartree_per_bohr, display=False),
    lambda raw: Force[F64, ASE](raw, u.eV_per_angstrom),
    lambda raw: raw * u.hartree_per_bohr,
    lambda raw: Force.from_value(raw, SI),
    lambda raw: Force.from_magnitude(raw, u.hartree_per_bohr),
]
COPIES: list[Construct] = [
    lambda raw: Force[F64, ASE](raw, u.hartree_per_bohr),
    lambda raw: Force[F32](raw, u.hartree_per_bohr),
    lambda raw: Temperature[F64](raw, u.degC),
    lambda raw: Dimensionless[F64](raw, Dimensionless.unit_named("nm/Å")),
]


@pytest.mark.parametrize("construct", KEEPS)
def test_construction_keeps_an_array_when_nothing_converts(
    construct: Construct,
) -> None:
    raw = _read_only()
    assert _stored(construct(raw)) is raw


@pytest.mark.parametrize("construct", COPIES)
def test_construction_copies_an_array_it_converts(construct: Construct) -> None:
    raw = _read_only()
    assert not np.shares_memory(_stored(construct(raw)), raw)


def test_unit_normalization_can_keep_the_array() -> None:
    alias = Length.define_unit("lab_angstrom", reference=u.angstrom)
    unit = Dimensionless.unit_named("lab_angstrom/Å", units=(alias,))
    raw = _read_only()
    quantity = Dimensionless[F64](raw, unit, display=False)
    assert quantity.unit is u.one
    assert quantity.magnitude() is raw
    with pytest.raises(ValueError, match="stored as plain numbers"):
        Dimensionless.from_magnitude(raw, unit)


def test_typed_numpy_construction_can_share_an_array_subclass_buffer(
    tmp_path: Path,
) -> None:
    raw = np.memmap(tmp_path / "forces", mode="w+", dtype=np.float64, shape=(3,))
    stored = Force[F64](raw, u.hartree_per_bohr).magnitude()
    assert stored is not raw
    stored[0] = 3.0
    assert raw[0] == 3.0


def test_construction_keeps_an_array_already_in_the_named_storage_type() -> None:
    raw = np.ones(3, np.float32)
    assert Force[F32](raw, u.hartree_per_bohr).magnitude() is raw
    assert (raw * u.hartree_per_bohr).magnitude() is raw


def test_basic_indexing_shares_memory() -> None:
    raw = _read_only()
    forces = Force[npt.NDArray[np.float64]](raw, u.eV_per_angstrom)
    for key in (slice(1, 3), 0, (slice(None), 1), np.s_[::2]):
        selected = forces[key]
        assert np.shares_memory(selected.magnitude(), raw)
        assert not selected.magnitude().flags.writeable


def test_integer_and_boolean_array_indexing_select_rows() -> None:
    forces = Force[npt.NDArray[np.float64]](_read_only(), u.eV_per_angstrom)
    rows = forces[np.array([0, 2])]
    np.testing.assert_array_equal(rows.magnitude(), forces.magnitude()[[0, 2]])
    mask = forces[np.array([True, False, True, False])]
    np.testing.assert_array_equal(mask.magnitude(), rows.magnitude())
    assert isinstance(rows, Force)


def test_scalar_shaped_array_products_keep_array_storage() -> None:
    length = Length.from_value(np.array(2.0), SI)
    mixed = length / (1.0 * u.fs)
    indexed = u.angstrom(np.array([2.0]))[0]
    for raw, expected in (
        (mixed.value, 2e15),
        ((indexed * u.nm(1.0)).magnitude(u.angstrom_squared), 20.0),
        ((u.fs(4.0) / indexed).magnitude(), 2.0),
    ):
        assert isinstance(raw, np.ndarray)
        assert raw.shape == ()
        assert raw.item() == pytest.approx(expected)
    scalar = u.angstrom(np.float32(2.0)) / u.fs(np.float32(1.0))
    assert type(scalar.magnitude()) is np.float32


def test_an_element_is_zero_dimensional_until_item() -> None:
    forces = Force.from_value(_read_only(), SI)
    element = forces[1, 2]
    assert isinstance(element.value, np.ndarray)
    assert element.value.shape == ()
    scalar = element.item()
    assert type(scalar.value) is float
    assert scalar.value == 5.0
    assert scalar.system is SI
    assert isinstance(scalar, Force)


def test_to_numpy_returns_float64_storage_as_the_same_array() -> None:
    raw = _read_only((3,))
    forces = Force.from_value(raw, SI)
    converted = forces.to_numpy()
    assert converted.value is raw
    assert converted.system is SI
    assert isinstance(converted, Force)


@pytest.mark.parametrize("raw", [1.5, np.float64(1.5)])
def test_to_numpy_turns_scalar_storage_into_a_zero_dimensional_array(
    raw: object,
) -> None:
    stored = Energy.from_value(raw, ASE).to_numpy().value
    assert type(stored) is np.ndarray
    assert stored.dtype == np.float64
    assert stored.shape == ()
    assert stored == 1.5


def test_to_numpy_copies_other_array_storage_into_float64() -> None:
    raw = np.array([1.5, 2.0], dtype=np.float32)
    stored = Energy.from_value(raw, ASE).to_numpy().value
    assert stored.dtype == np.float64
    raw[0] = 9.0
    np.testing.assert_array_equal(stored, [1.5, 2.0])


def test_to_numpy_keeps_a_non_contiguous_float64_view() -> None:
    raw = np.arange(6.0)[::2]
    assert Energy.from_value(raw, ASE).to_numpy().value is raw


def test_to_numpy_keeps_an_offset_display_unit() -> None:
    converted = Temperature[float](25.0, u.degC).to_numpy()
    assert isinstance(converted, Temperature)
    assert converted.unit is u.degC
    np.testing.assert_allclose(converted.magnitude(u.K), 298.15)


def test_to_numpy_keeps_kind_unit_and_system() -> None:
    energy = Energy[float](1.5, u.hartree)
    converted = energy.to_numpy()
    assert isinstance(converted, Energy)
    assert converted.system is NoSystem
    assert converted.unit is u.hartree
    assert converted.item() == energy
    product = (Length.from_value(2.0, SI) * Energy.from_value(3.0, SI)).to_numpy()
    assert isinstance(product, LengthEnergy)
    assert product.value.shape == ()


def test_stacking_float_storage_gives_float64_array_storage() -> None:
    energies = qnp.stack([Energy.from_value(1.0, ASE), Energy.from_value(2.0, ASE)])
    assert isinstance(energies, Energy)
    assert energies.value.dtype == np.float64
    assert energies.value.shape == (2,)


CLASSES: list[object] = [
    Quantity,
    LengthTime,
    *(getattr(quantype, name) for name in builtin_catalogue().quantities),
]


@pytest.mark.parametrize("cls", CLASSES)
def test_quantities_have_no_in_place_operators(cls: object) -> None:
    for name in IN_PLACE:
        assert not hasattr(cls, name), name


def test_mixed_unit_sums_leave_numpy_operands_untouched() -> None:
    raw = _read_only((6,))
    for left, right in (
        (raw, raw),
        (raw[::2], raw[1::2]),
        (raw, raw[::-1].copy()),
        (raw[:, None], raw[:2]),
        (raw, raw.astype(np.float32)),
        (raw.astype(">f8"), raw.astype(">f8")),
        (np.array(2.0), np.array(3.0)),
        (np.float32(0.7), np.float32(2.0)),
    ):
        lhs, rhs = left.copy(), right.copy()
        a = cast("Any", u.nm(left))
        b = u.angstrom(right)
        for result, expected in ((a + b, lhs + rhs / 10), (a - b, lhs - rhs / 10)):
            actual = result.magnitude()
            np.testing.assert_array_equal(actual, expected)
            assert actual.dtype == expected.dtype
            assert not np.shares_memory(actual, left)
            assert not np.shares_memory(actual, right)
        np.testing.assert_array_equal(left, lhs)
        np.testing.assert_array_equal(right, rhs)


def test_alignment_respects_numpy_masked_array_dispatch() -> None:
    right = np.ma.array([10.0, 20.0], mask=[False, True])
    total = cast("Any", u.nm(np.ones(2))) + u.angstrom(right)
    np.testing.assert_array_equal(total.magnitude().mask, [False, True])
    assert total.magnitude()[0] == 2.0


def test_augmented_assignment_rebinds_and_leaves_storage_alone() -> None:
    raw = _read_only((3,))
    before = raw.copy()
    lengths = Length[npt.NDArray[np.float64]](raw, u.angstrom)
    original = lengths
    lengths += Length[npt.NDArray[np.float64]](raw, u.nm)
    lengths *= 2.0
    lengths -= original
    assert lengths is not original
    assert original.magnitude() is raw
    np.testing.assert_array_equal(raw, before)
    np.testing.assert_array_equal(lengths.magnitude(u.angstrom), 21 * before)


def test_numpy_cannot_write_into_a_quantity() -> None:
    lengths: Any = Length[npt.NDArray[np.float64]](np.zeros(3), u.nm)
    with pytest.raises(TypeError, match="does not know the units"):
        np.add(lengths, lengths, out=lengths)
    plain = np.zeros(3)
    with pytest.raises(TypeError):
        plain[:] = lengths


def test_the_installed_version_is_public() -> None:
    assert isinstance(quantype.__version__, str)
    assert quantype.__version__.count(".") >= 2
