"""Physical meaning, typed restoration, and custom units at external boundaries."""

from __future__ import annotations

import math
import warnings
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest
from numpy.typing import NDArray
from pydantic import BaseModel, TypeAdapter, ValidationError

from quantype import (
    Angle,
    Area,
    Dimensionless,
    Energy,
    EnergyDensity,
    Force,
    InverseTime,
    Length,
    Momentum,
    Pressure,
    Temperature,
    Time,
    Velocity,
    u,
)
from quantype._internal._lookup import resolve_unit
from quantype._internal._registry import unit_specs
from quantype._internal._unit import get_unit, scale_identity
from quantype.serialization import load_npz, parse_quantity, save_npz, to_dict
from quantype.systems import UnitSystem

if TYPE_CHECKING:
    from pathlib import Path

    from quantype.core import Quantity, Unit


class Simulation(BaseModel):
    timestep: Time[float]
    cutoff: Length[float]
    positions: Length[NDArray[np.float64]]
    temperature: Temperature[float]


def test_scalar_roundtrip_and_display_unit() -> None:
    length = Length.parse({"kind": "Length", "magnitude": 0.5, "unit": "nm"})
    assert length.magnitude(u.angstrom) == pytest.approx(5)
    # The input unit is remembered, so a config's "0.5 nm" is written back as-is.
    wire = {"kind": "Length", "magnitude": 0.5, "unit": "nanometer"}
    assert to_dict(length) == wire
    assert to_dict(length, u.angstrom) == {
        "kind": "Length",
        "magnitude": 5.0,
        "unit": "angstrom",
    }
    assert to_dict(length, u.nm) == wire
    assert length.to(u.nm).to_dict() == wire
    assert parse_quantity(Length, length) is length
    assert Length.parse(wire) == length


def test_products_are_written_in_the_unit_they_show() -> None:
    force = Energy[float](3, u.eV) / Length[float](2, u.nm)
    wire = {"kind": "Force", "magnitude": 1.5, "unit": "electron_volt/nanometer"}
    assert to_dict(force) == wire
    assert to_dict(force, u.newton)["unit"] == "newton"
    assert Force.parse(wire) == force
    assert Force.parse(str(force)) == force
    assert Force.unit_named("(kcal/mol)/nm").scale == pytest.approx(0.0043364, rel=1e-4)
    energy = Energy.parse("2 Da·nm^2/ps^2")
    assert energy.unit is not None
    assert energy.unit.symbol == "Da·nm^2/ps^2"
    with pytest.raises(ValueError, match="'eV·nm' is not a unit of Force"):
        Force.parse("1 eV·nm")


def test_composed_scale_overflow_is_a_validation_error() -> None:
    first = Length.define_unit("lab:long1", reference=u.m, scale=1e200)
    second = Length.define_unit("lab:long2", reference=u.m, scale=1e200)
    payload = {"kind": "Area", "unit": "lab:long1·lab:long2", "magnitude": 1.0}
    with pytest.raises(ValidationError, match="scale must be finite"):
        TypeAdapter(Area[float]).validate_python(
            payload, context={"units": (first, second)}
        )


def test_aliasing_powers_keeps_numeric_scale_without_unbounded_exact_integers() -> None:
    leaf = Angle.define_unit("lab:leaf", reference=u.rad, scale=1 + math.ulp(1.0))
    for i in range(3):
        raised = Angle.unit_named(f"{leaf.name}^16", units=(leaf,))
        leaf = Angle.define_unit(f"lab:alias{i}", reference=raised)
    assert leaf.scale == pytest.approx((1 + math.ulp(1.0)) ** 4096, rel=1e-15)
    assert scale_identity(leaf) is None


def test_products_parse_back_from_units_with_spaces_and_reciprocals() -> None:
    length = Velocity[float](1, u.atomic_velocity) * Time[float](3, u.fs)
    assert str(length) == "3.0 (a0 Eh/ħ)·fs"
    assert Length.parse(str(length)) == length
    force = Momentum[float](1, u.eV_ps_per_angstrom) / Time[float](1, u.fs)
    assert Force.parse(str(force)) == Force.parse(force.to_dict()) == force
    rate = 1 / Time[float](2, u.ns)
    assert str(rate) == "0.5 ns^-1"
    assert InverseTime.parse(str(rate)) == rate


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("eV/ps", "'eV/ps' is not a unit of Force"),
        ("eV/nm^x", "Can't read the exponent 'x'"),
        ("eV/(nm", "Can't read the unit 'eV/\\(nm'"),
        ("eV/K·degC", "°C has an offset"),
    ],
)
def test_unreadable_products_say_why(text: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        Force.unit_named(text)


def test_a_dimensionless_product_unit_stores_a_plain_number() -> None:
    ratio = Dimensionless.parse("1 nm/Å")
    assert float(ratio) == 10.0
    assert str(ratio) == "1.0 nm/Å"


def test_products_are_written_by_unit_names_not_symbols() -> None:
    lookalike = Length.define_unit("lab:lookalike", reference=u.meter, symbol="nm")
    force = Energy[float](1, u.eV) / Length[float](1, lookalike)
    assert str(force) == "1.0 eV/nm"
    assert force.to_dict()["unit"] == "electron_volt/lab:lookalike"
    assert Force.parse(force.to_dict(), units=(lookalike,)) == force


def test_recast_leaf_never_selects_the_result_kind(tmp_path: Path) -> None:
    pressure = Pressure.define_unit(
        "lab:x", reference=u.pascal, scale=1 + 8 * math.ulp(1.0)
    )
    reference = u.energy_density.energy_density
    density = EnergyDensity.define_unit("lab:x", reference=reference)
    recast = EnergyDensity.reinterpret(pressure(1.0))
    wire = recast.to_dict()
    path = tmp_path / "recast.npz"
    save_npz(path, q=recast)

    expected = recast.magnitude(reference)
    restored = load_npz(path, "q", EnergyDensity[float], units=(pressure,))
    assert restored.magnitude(reference) == expected
    assert EnergyDensity.parse(wire, units=(pressure,)).magnitude(reference) == expected
    for units in ((pressure, density), (density, pressure)):
        with pytest.raises(ValueError, match=r"Ambiguous.*lab:x"):
            EnergyDensity.parse(wire, units=units)
        with pytest.raises(ValueError, match=r"Ambiguous.*lab:x"):
            load_npz(path, "q", EnergyDensity[float], units=units)
        assert EnergyDensity.parse(density(1.0).to_dict(), units=units).unit is density


def test_parenthesized_wire_name_precedes_a_display_symbol(tmp_path: Path) -> None:
    pressure = Pressure.define_unit("lab:p", reference=u.pascal, scale=3)
    reference = u.energy_density.energy_density
    recast = EnergyDensity.reinterpret(pressure(1.0))
    shadow = EnergyDensity.define_unit(
        "lab:other", reference=reference, symbol="(lab:p)"
    )
    wire = recast.to_dict()
    assert wire["unit"] == "(lab:p)"
    path = tmp_path / "recast.npz"
    save_npz(path, q=recast)

    expected = recast.magnitude(reference)
    for units in ((pressure, shadow), (shadow, pressure)):
        restored = load_npz(path, "q", EnergyDensity[float], units=units)
        assert restored.magnitude(reference) == expected
        assert EnergyDensity.parse(wire, units=units).magnitude(reference) == expected
        assert EnergyDensity.parse(shadow(1.0).to_dict(), units=units).unit is shadow
    with pytest.raises(ValueError, match="Unknown unit 'lab:p'"):
        EnergyDensity.parse(wire, units=(shadow,))


def test_equivalent_catalogue_symbols_can_name_composed_factors() -> None:
    energy = u.eV_per_angstrom_cubed(1.0) * u.cubic_meter(1.0)
    for units in ((), (u.energy_density.energy_density,)):
        restored = Energy.parse(str(energy), units=units)
        assert restored.magnitude(u.eV) == energy.magnitude(u.eV)

    different = Pressure.define_unit("lab:p", reference=u.pascal, symbol="eV/Å^3")
    with pytest.raises(ValueError, match="Ambiguous unit symbol"):
        Energy.parse(str(energy), units=(different,))
    assert Energy.parse(energy.to_dict(), units=(different,)) == energy


def test_parenthesized_literal_name_cannot_replace_a_recast(tmp_path: Path) -> None:
    pressure = Pressure.define_unit("lab:p", reference=u.pascal, scale=3)
    recast = EnergyDensity.reinterpret(pressure(1.0))
    literal = EnergyDensity.define_unit(
        "(lab:p)", reference=u.energy_density.energy_density
    )
    wire = recast.to_dict()
    path = tmp_path / "recast.npz"
    save_npz(path, q=recast)
    assert EnergyDensity.parse(wire, units=(literal,)).unit is literal
    assert recast.unit is not None
    assert EnergyDensity.parse(wire, units=(recast.unit, pressure)) == recast
    with pytest.raises(ValueError, match=r"Ambiguous.*lab:p"):
        EnergyDensity.parse(wire, units=(literal, pressure))
    with pytest.raises(ValueError, match=r"Ambiguous.*lab:p"):
        load_npz(path, "q", EnergyDensity[float], units=(literal, pressure))


def test_ambiguous_whole_symbols_are_not_reparsed_as_products() -> None:
    first = Force.define_unit("lab:first", reference=u.newton, symbol="eV/nm")
    second = Force.define_unit(
        "lab:second", reference=u.newton, scale=2, symbol="eV/nm"
    )
    with pytest.raises(ValueError, match="lab:first, lab:second"):
        Force.parse("1 eV/nm", units=(first, second))


def test_composed_caret_identifier_is_one_leaf(tmp_path: Path) -> None:
    scale = 1 + 8 * math.ulp(1.0)
    near = Length.define_unit("review:near^1", reference=u.angstrom, scale=scale)
    prefix = Length.define_unit("review:near", reference=u.nm)
    units = (prefix, near)
    force = u.eV(1.0) / near(1.0)
    area = near(1.0) ** 2
    path = tmp_path / "caret.npz"
    save_npz(path, force=force, area=area)

    expected = float.fromhex("0x1.ffffffffffff0p-1")
    assert (
        Force.parse(force.to_dict(), units=units).magnitude(u.eV_per_angstrom)
        == expected
    )
    assert (
        load_npz(path, "force", Force[float], units=units).magnitude(u.eV_per_angstrom)
        == expected
    )
    assert (
        Area.parse(area.to_dict(), units=units).magnitude(u.angstrom_squared)
        == scale**2
    )
    assert (
        load_npz(path, "area", Area[float], units=units).magnitude(u.angstrom_squared)
        == scale**2
    )

    other = Time.define_unit("review:near^1", reference=u.fs)
    with pytest.raises(ValueError, match=r"Ambiguous.*review:near\^1"):
        Force.parse(force.to_dict(), units=(*units, other))


def test_pydantic_roundtrip() -> None:
    model = Simulation.model_validate(
        {
            "timestep": "2 fs",
            "cutoff": "0.5 nm",
            "temperature": "20 degC",
            "positions": {"kind": "Length", "magnitude": [[1, 2, 3]], "unit": "nm"},
        }
    )
    restored = Simulation.model_validate_json(model.model_dump_json())
    np.testing.assert_array_equal(
        restored.positions.magnitude(u.angstrom), [[10, 20, 30]]
    )
    assert restored.cutoff == model.cutoff
    assert restored.temperature.magnitude(u.K) == pytest.approx(293.15)


def test_schema_and_bare_annotation() -> None:
    adapter: TypeAdapter[Any] = TypeAdapter(Length)  # ty: ignore[missing-type-argument]  # pyright: ignore[reportUnknownArgumentType]
    assert adapter.validate_python("5 angstrom").magnitude(u.angstrom) == 5
    schema = Simulation.model_json_schema()["properties"]["cutoff"]["anyOf"][0]
    assert set(schema["required"]) == {"magnitude", "unit"}  # the field names the kind
    assert schema["properties"]["magnitude"]["type"] == "number"
    written = Simulation.model_json_schema(mode="serialization")["properties"]
    assert set(written["cutoff"]["required"]) == {"kind", "magnitude", "unit"}


def test_objects_may_leave_out_the_kind_their_field_names() -> None:
    assert Length.parse({"magnitude": 2, "unit": "nm"}) == 2 * u.nm
    adapter = TypeAdapter(Length[float])
    assert adapter.validate_python({"magnitude": 2, "unit": "nm"}) == 2 * u.nm
    with pytest.raises(ValidationError, match="Expected Length; received Energy"):
        adapter.validate_python({"kind": "Energy", "magnitude": 2, "unit": "eV"})
    with pytest.raises(ValidationError, match="and optionally 'kind'"):
        adapter.validate_python({"magnitude": 2})


def test_python_mode_dumps_keep_quantities() -> None:
    adapter = TypeAdapter(Length[float])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert adapter.dump_python(2 * u.nm) == 2 * u.nm
        assert adapter.dump_python(2 * u.nm, mode="json") == {
            "kind": "Length",
            "magnitude": 2.0,
            "unit": "nanometer",
        }


@pytest.mark.parametrize("storage", [float, np.float16, np.float32, np.float64])
def test_scalar_json_schema(storage: object) -> None:
    quantity_class: Any = Length
    adapter: TypeAdapter[Any] = TypeAdapter(quantity_class[storage])
    schemas = (
        adapter.json_schema()["anyOf"][0],
        adapter.json_schema(mode="serialization"),
    )
    for schema in schemas:
        assert schema["properties"]["magnitude"]["type"] == "number"


def test_zero_dimensional_array_json_schema_and_roundtrip() -> None:
    adapter = TypeAdapter(Length[NDArray[np.float64]])
    original = Length[NDArray[np.float64]](2, u.nm)
    schemas = (
        adapter.json_schema()["anyOf"][0],
        adapter.json_schema(mode="serialization"),
    )
    for schema in schemas:
        magnitude = schema["properties"]["magnitude"]
        assert {branch["type"] for branch in magnitude["anyOf"]} == {"number", "array"}
    # Catch disagreement with the serializer's return schema on all Pydantic v2s.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        wire = adapter.dump_json(original)
    restored = adapter.validate_json(wire)
    assert restored.shape == ()
    assert restored.dtype == np.float64
    assert restored == original


def test_storage_conversion() -> None:
    scalar = TypeAdapter(Length[np.float64])
    assert type(scalar.validate_python("2 nm").magnitude()) is np.float64
    array = TypeAdapter(Length[NDArray[np.float32]])
    result = array.validate_python(
        {"kind": "Length", "magnitude": [1, 2], "unit": "nm"}
    )
    assert result.dtype == np.float32
    with pytest.raises(ValidationError, match="storage"):
        scalar.validate_python(u.angstrom(np.array([1.0])))


@pytest.mark.parametrize(
    "data", ["1 eV", u.eV(1), {"kind": "Energy", "magnitude": 1, "unit": "eV"}]
)
def test_wrong_kind(data: object) -> None:
    with pytest.raises(ValueError, match="Expected Length; received Energy"):
        Length.parse(data)


def test_nominal_semantics() -> None:
    density = u.eV(1) / u.angstrom(1) ** 3
    with pytest.raises(ValueError, match="Expected Pressure; received EnergyDensity"):
        Pressure.parse(density)
    with pytest.raises(ValueError, match="named quantity"):
        (u.angstrom(2) * u.fs(3)).to_dict()


@pytest.mark.parametrize("value", [True, [True], ["bad"], [[1], [1, 2]]])
def test_invalid_magnitude(value: object) -> None:
    with pytest.raises(ValueError, match=r".+"):
        Length.parse({"kind": "Length", "magnitude": value, "unit": "angstrom"})


@pytest.mark.parametrize(
    "data",
    [
        42,
        "angstrom",
        "bad angstrom",
        {"magnitude": 1},
        {"kind": "Length", "magnitude": 1, "unit": "__import__('os')"},
    ],
)
def test_invalid_payload(data: object) -> None:
    with pytest.raises(ValueError, match=r".+"):
        Length.parse(data)


def test_custom_affine_unit() -> None:
    bleb = Temperature.define_unit(
        "lab:bleb", reference=u.temperature.celsius, scale=math.sqrt(2)
    )
    zero = Temperature[np.float64](0, bleb)
    one = Temperature[np.float64](1, bleb)
    assert zero.magnitude(u.K) == pytest.approx(273.15)
    assert one.magnitude(u.celsius) == pytest.approx(math.sqrt(2))
    wire = one.to(bleb).to_dict()
    assert wire["unit"] == "lab:bleb"
    with pytest.raises(ValueError, match="Unknown unit"):
        Temperature.parse(wire)
    restored = Temperature.parse(wire, units=(bleb,))
    assert restored == one
    adapter = TypeAdapter(Temperature[np.float64])
    assert adapter.validate_python(wire, context={"units": (bleb,)}) == one
    with pytest.raises(ValueError, match="Duplicate"):
        Temperature.parse(wire, units=(bleb, bleb))


def test_invalid_unit_definitions() -> None:
    for scale in (0, -1, math.nan, math.inf):
        with pytest.raises(ValueError, match="scale"):
            Length.define_unit("invalid", reference=u.nm, scale=scale)
    with pytest.raises(ValueError, match="offset"):
        Length.define_unit("shifted", reference=u.nm, offset=1)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("5 nm", 50.0),
        ("5nm", 50.0),
        ("  -1.5e-1  nm ", -1.5),
        ("1e-9m", 10.0),
        (".5 Angstrom", 0.5),
        ("2 Ang", 2.0),
    ],
)
def test_quantity_strings_allow_an_optional_space(text: str, expected: float) -> None:
    assert Length.parse(text).magnitude(u.angstrom) == pytest.approx(expected)
    validated = TypeAdapter(Length[float]).validate_python(text)
    assert validated.magnitude(u.angstrom) == pytest.approx(expected)


@pytest.mark.parametrize("text", ["nm", "five nm", ""])
def test_quantity_strings_need_a_number_and_a_unit(text: str) -> None:
    with pytest.raises(ValueError, match="Expected '<number> <unit>'"):
        Length.parse(text)


def test_quantity_string_schema_is_portable() -> None:
    # JSON Schema patterns are ECMA-262: no Python-only named groups or flags.
    pattern = TypeAdapter(Length[float]).json_schema()["anyOf"][1]["pattern"]
    assert "(?P<" not in pattern
    assert "(?i" not in pattern


def _every_unit() -> list[Unit[Any]]:
    return list(dict.fromkeys(get_unit(name) for name in unit_specs()))


@pytest.mark.parametrize("unit", _every_unit(), ids=lambda unit: unit.name)
def test_printed_quantities_parse_back(unit: Unit[Any]) -> None:
    # Calls are typed on each kind's own unit class; this test spans all kinds.
    quantity = cast("Quantity[Any, float, Any]", cast("Any", unit)(1.5))
    restored = type(quantity).parse(str(quantity))
    assert restored.unit is unit
    assert restored == quantity


@pytest.mark.parametrize("text", ["5", "5 ", "15", "1.5", "1e5", " -2 "])
def test_a_number_without_a_unit_says_so(text: str) -> None:
    with pytest.raises(ValueError, match="has no unit"):
        Length.parse(text)


def test_dimensionless_values_parse_from_a_bare_number() -> None:
    assert Dimensionless.parse("0.5") == u.one(0.5)
    assert Dimensionless.parse(str(u.one(0.25))) == u.one(0.25)
    adapter = TypeAdapter(Dimensionless[float])
    assert adapter.validate_python("0.5") == u.one(0.5)
    with pytest.raises(ValidationError, match="has no unit"):
        TypeAdapter(Length[float]).validate_python("0.5")


class _Gromacs(UnitSystem, name="test-validation:gromacs"):
    length = u.nanometer
    energy = u.kJ_per_mol
    time = u.picosecond


def test_system_units_parse_from_their_symbols() -> None:
    force = Force.from_value(2.0, _Gromacs)
    assert force.unit is not None
    assert force.unit.symbol == "kJ/mol/nm"
    assert Force[float, _Gromacs].parse(str(force)) == force


def test_an_ambiguous_symbol_names_the_candidates() -> None:
    first = Length.define_unit("lab:first", reference=u.nm, symbol="lu")
    second = Length.define_unit("lab:second", reference=u.nm, scale=2.0, symbol="lu")
    with pytest.raises(ValueError, match="lab:first, lab:second"):
        Length.parse("1 lu", units=(first, second))


def test_units_must_be_named_by_strings_of_the_expected_kind() -> None:
    with pytest.raises(ValueError, match="Unit identifier must be a string"):
        Length.parse({"magnitude": 1, "unit": 5})
    custom = Energy.define_unit("lab:spark", reference=u.eV, scale=2.0)
    with pytest.raises(ValueError, match="Expected Length; received Energy"):
        Length.parse({"magnitude": 1, "unit": "lab:spark"}, units=(custom,))
    with pytest.raises(ValueError, match="Unknown unit"):
        resolve_unit("lab:nothing")


def test_parse_restores_float64_array_storage() -> None:
    narrow = Length[NDArray[np.float32]]([1.0], u.nm)
    restored = Length.parse(narrow).magnitude()
    assert isinstance(restored, np.ndarray)
    assert restored.dtype == np.float64


def test_parse_keeps_float64_arrays_as_they_are() -> None:
    restored = Length.parse({"magnitude": [1.0, 2.0], "unit": "nm"}).magnitude()
    assert isinstance(restored, np.ndarray)
    assert restored.dtype == np.float64
