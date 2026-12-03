"""Unit systems: coherence, validation, conversion, and a custom system end to end."""

from __future__ import annotations

# The range estimate for unlisted kinds is tested directly.
# pyright: reportPrivateUsage=false
import json
import math
import re
import warnings
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import pytest
from pydantic import BaseModel, TypeAdapter

from quantype import (
    Energy,
    Force,
    Length,
    Pressure,
    Temperature,
    TemperatureDifference,
    Time,
    u,
)
from quantype._internal._registry import RELATIONS, close_relations
from quantype._internal._semantics import KINDS, Kind
from quantype._internal._systems import _AXIS_TYPICAL, _typical, coherence, range_table
from quantype._internal._unit import get_unit, known_kinds
from quantype.serialization import load_npz, save_npz
from quantype.systems import (
    ASE,
    BUILTIN_SYSTEMS,
    CGS,
    SI,
    Atomic,
    Atomistic,
    Metal,
    NoSystem,
    Real,
    StorageRangeWarning,
    UnitSystem,
    system_named,
)

BUILTIN = (Atomistic, ASE, Metal, Real, SI, CGS, Atomic)
DOCS = Path(__file__).parents[2] / "docs" / "reference" / "units.md"

# GROMACS uses kJ/mol, which is not a catalogue unit: define it first.
kilojoule_per_mole = Energy.define_unit(
    "gromacs:kJ_per_mol", reference=u.joule, scale=1e3 / 6.02214076e23, symbol="kJ/mol"
)


def _dynamic(cls: object) -> Any:  # noqa: ANN401 -- runtime-chosen parameters
    """Parameterize by a runtime value, which a type expression cannot name."""
    return cls


class Gromacs(UnitSystem, name="gromacs"):
    length = u.nanometer
    energy = kilojoule_per_mole
    time = u.picosecond


class GromacsFs(Gromacs, name="gromacs-fs"):
    time = u.femtosecond


SYSTEMS = (*BUILTIN, Gromacs, GromacsFs)


@pytest.mark.parametrize("system", SYSTEMS, ids=lambda s: s.__name__)
def test_systems_are_coherent(system: type[UnitSystem]) -> None:
    def coherent(kind: str) -> float:
        # Overridden kinds (LAMMPS pressure in bar) are not coherent by design.
        return system.unit_for(kind).scale / coherence(system, KINDS[kind])

    for (operation, left, right), result in close_relations(RELATIONS).items():
        lhs, rhs = coherent(left), coherent(right)
        expected = lhs * rhs if operation == "mul" else lhs / rhs
        assert math.isclose(coherent(result), expected, rel_tol=1e-9), (
            operation,
            left,
            right,
        )


@pytest.mark.parametrize("system", BUILTIN, ids=lambda s: s.__name__)
def test_builtin_systems_name_every_builtin_kind(system: type[UnitSystem]) -> None:
    for kind in known_kinds():
        unit = system.unit_for(kind)
        assert get_unit(unit.name, kind=kind) is unit, (system, kind)
    assert system.units == ()


@pytest.mark.parametrize(
    ("system", "expected"),
    [
        (Atomistic, ("angstrom", "electron_volt", "femtosecond", "bohr_magneton")),
        (ASE, ("angstrom", "electron_volt", "ase_time", "bohr_magneton")),
        (Metal, ("angstrom", "electron_volt", "picosecond", "bohr_magneton")),
        (Real, ("angstrom", "kcal_per_mol", "femtosecond", "bohr_magneton")),
        (SI, ("meter", "joule", "second", "ampere_meter_squared")),
        (CGS, ("centimeter", "erg", "second", "erg_per_gauss")),
        (Atomic, ("bohr", "hartree", "atomic_time", "atomic_magnetic_moment")),
    ],
)
def test_builtin_base_units(
    system: type[UnitSystem], expected: tuple[str, ...]
) -> None:
    kinds = ("Length", "Energy", "Time", "MagneticMoment")
    assert tuple(system.unit_for(kind).name for kind in kinds) == expected
    assert system.unit_for(Temperature) is u.kelvin
    assert system.unit_for(TemperatureDifference) is u.delta_kelvin
    assert system.unit_for("AtomCount") is u.atom


def test_builtin_systems_lists_every_builtin_in_order() -> None:
    assert BUILTIN_SYSTEMS == BUILTIN


@pytest.mark.parametrize("system", BUILTIN)
def test_system_named_finds_each_builtin(system: type[UnitSystem]) -> None:
    assert system_named(system.name) is system
    assert system_named(system.name.upper()) is system


@pytest.mark.parametrize(
    "name",
    ["none", "None", "gromacs", "", "s i", " si", "si\n", "\uff33\uff29", "\u017fi"],
)
def test_system_named_refuses_other_names_and_lists_the_builtins(name: str) -> None:
    with pytest.raises(ValueError, match=re.escape(repr(name))) as raised:
        system_named(name)
    message = str(raised.value)
    assert all(system.name in message for system in BUILTIN)


def test_system_named_says_none_is_not_a_unit_system() -> None:
    with pytest.raises(ValueError, match="NoSystem, which isn't a unit system"):
        system_named("none")


def test_system_named_ignores_custom_systems() -> None:
    class Lab(UnitSystem, name="lab-system-named"):
        length = u.nm
        energy = u.eV
        time = u.ps

    with pytest.raises(ValueError, match="Unknown unit system"):
        system_named(Lab.name)


def test_system_named_needs_a_string() -> None:
    with pytest.raises(TypeError, match="Unit system names are strings; received int"):
        system_named(cast("Any", 3))


def test_unit_for_accepts_classes_names_and_kinds() -> None:
    assert SI.unit_for(Pressure) is u.pascal
    assert SI.unit_for("Pressure") is u.pascal
    assert SI.unit_for(u.pascal.semantic) is u.pascal
    with pytest.raises(TypeError, match="named quantity kind"):
        SI.unit_for("NotAKind")
    with pytest.raises(TypeError, match="abstract"):
        UnitSystem.unit_for(Length)
    with pytest.raises(TypeError, match="used as classes"):
        SI()


@pytest.mark.parametrize("source", SYSTEMS, ids=lambda s: s.__name__)
@pytest.mark.parametrize("target", SYSTEMS, ids=lambda s: s.__name__)
def test_to_system_round_trips(
    source: type[UnitSystem], target: type[UnitSystem]
) -> None:
    for kind in known_kinds():
        unit: Any = Atomistic.unit_for(kind)
        sample: object = unit(1.0)
        cls: Any = type(sample)
        original = cls[float, source](1.5, unit)
        converted = original.to_system(target)
        assert converted.system is target
        assert converted.magnitude(unit) == pytest.approx(1.5, rel=1e-12)
        back = converted.to_system(source)
        assert back.value == pytest.approx(original.value, rel=1e-12)


def test_temperatures_never_gain_an_offset() -> None:
    point = Temperature[float](20.0, u.celsius)
    for system in BUILTIN:
        assert point.to_system(system).value == pytest.approx(293.15)
        assert point.to_system(system).magnitude(u.celsius) == 20.0


def test_system_requires_a_name() -> None:
    body = {"length": u.nm, "energy": u.eV, "time": u.fs}
    with pytest.raises(TypeError, match=re.escape("requires name=...")):
        type("Unnamed", (UnitSystem,), body)


def test_system_names_are_unique_in_a_hierarchy() -> None:
    with pytest.raises(TypeError, match="reuses the system name 'gromacs'"):

        class Again(Gromacs, name="gromacs"):  # pyright: ignore[reportUnusedClass]
            pass


def test_system_requires_length_energy_and_time() -> None:
    with pytest.raises(TypeError, match="Incomplete is missing a time unit"):

        class Incomplete(UnitSystem, name="incomplete"):  # pyright: ignore[reportUnusedClass]
            length = u.nm
            energy = u.eV


def test_base_units_must_match_their_axis() -> None:
    wrong: Any = u.nanometer
    message = "Mixed.energy must be an Energy unit; received Length (nanometer)"
    with pytest.raises(TypeError, match=re.escape(message)):

        class Mixed(UnitSystem, name="mixed"):  # pyright: ignore[reportUnusedClass]
            length = u.nm
            energy = wrong  # ty: ignore[unsound-assignment]
            time = u.fs


def test_temperature_base_must_not_have_an_offset() -> None:
    with pytest.raises(ValueError, match="must not have an offset; use kelvin"):

        class Celsius(UnitSystem, name="celsius"):  # pyright: ignore[reportUnusedClass]
            length = u.nm
            energy = u.eV
            time = u.fs
            temperature = u.celsius


def test_derived_scales_must_fit_float64() -> None:
    huge = Length.define_unit("lab:huge", reference=u.angstrom, scale=1e200)
    with pytest.raises(ValueError, match="Huge gives Area a scale that overflows"):

        class Huge(UnitSystem, name="huge"):  # pyright: ignore[reportUnusedClass]
            length = huge
            energy = u.eV
            time = u.fs


def test_gromacs_storage_and_bridge() -> None:
    cutoff = Length[float, Gromacs](1.2, u.nm)
    assert cutoff.value == 1.2
    assert repr(cutoff) == "Length(1.2 nm, Gromacs)"
    raw = np.ones((4, 3), dtype=np.float32)
    forces = Force.from_value(raw, Gromacs)
    assert forces.value is raw
    assert forces.system is Gromacs
    assert Gromacs.unit_for(Force).name == "gromacs:Force"
    assert str(forces[0, 0]) == "1.0 kJ/mol/nm"
    atomistic = forces.to_system(Atomistic)
    expected = kilojoule_per_mole.scale / u.nanometer.scale  # eV/Å per kJ/mol/nm
    np.testing.assert_allclose(atomistic.value, expected, rtol=1e-6)
    assert atomistic.value.dtype == np.float32
    mixed: Any = forces
    with pytest.raises(TypeError, match=r"Cannot combine Gromacs and Atomistic"):
        _ = mixed + atomistic
    distance = np.asarray(2, dtype=np.float32)
    energy = forces[0, 0] * Length.from_value(distance, Gromacs)
    assert type(energy) is Energy
    assert energy.magnitude(kilojoule_per_mole) == 2


def test_inherited_system_is_separate() -> None:
    step = Time[float, Gromacs](1, u.ps)
    fine = step.to_system(GromacsFs)
    assert fine.value == pytest.approx(1000)
    assert Gromacs.unit_for(Length) is GromacsFs.unit_for(Length)
    mixed: Any = step
    with pytest.raises(TypeError, match="Gromacs and GromacsFs"):
        _ = mixed + fine


def test_gromacs_units_decode_at_the_boundary(tmp_path: Path) -> None:
    assert kilojoule_per_mole in Gromacs.units
    force_unit = Gromacs.unit_for(Force)
    assert force_unit in Gromacs.units
    assert u.nanometer not in Gromacs.units
    force = Force.from_value(3.0, Gromacs)
    wire = force.to_dict()
    assert wire == {"kind": "Force", "magnitude": 3.0, "unit": "gromacs:Force"}
    # Untyped entry points need the definitions; any system can decode them.
    with pytest.raises(ValueError, match="Unknown unit"):
        Force.parse(wire)
    unbound = Force.parse(wire, units=Gromacs.units)
    assert unbound.system is NoSystem
    assert unbound.magnitude(force_unit) == pytest.approx(3.0)
    # A target type that names the system finds its units automatically.
    adapter = TypeAdapter(Force[float, Gromacs])
    typed = adapter.validate_json(json.dumps(wire))
    assert typed.system is Gromacs
    assert typed.value == 3.0
    assert adapter.validate_python(wire, context={"units": Gromacs.units}).value == 3
    assert Force[float, Gromacs].parse(wire).value == 3.0
    path = tmp_path / "frame.npz"
    save_npz(path, forces=Force.from_value(np.ones(2), Gromacs))
    restored = load_npz(path, "forces", Force[npt.NDArray[np.float64], Gromacs])
    np.testing.assert_array_equal(restored.value, [1, 1])
    in_si = load_npz(
        path, "forces", Force[npt.NDArray[np.float64], SI], units=Gromacs.units
    )
    np.testing.assert_allclose(in_si.value, force_unit.scale / SI.unit_for(Force).scale)


def test_custom_units_resolve_by_kind() -> None:
    other = Pressure.define_unit("gromacs:Force", reference=u.pascal)
    wire = {"kind": "Force", "magnitude": 1.0, "unit": "gromacs:Force"}
    parsed = Force.parse(wire, units=(other, *Gromacs.units))
    assert parsed.magnitude(Gromacs.unit_for(Force)) == pytest.approx(1.0)


def test_documented_range_table_is_current() -> None:
    table = range_table(BUILTIN, ("float32", "float64"))
    assert table in DOCS.read_text()


@pytest.mark.parametrize("system", BUILTIN, ids=lambda s: s.__name__)
def test_float64_is_safe_in_every_builtin_system(system: type[UnitSystem]) -> None:
    assert system.check_range(np.float64) == ()


def test_float32_range_by_system() -> None:
    flagged = {
        system.__name__: {issue.kind for issue in system.check_range(np.float32)}
        for system in BUILTIN
    }
    assert flagged["Atomistic"] == flagged["Metal"] == flagged["Real"] == set()
    assert flagged["ASE"] == flagged["Atomic"] == set()
    assert {"Energy", "Volume"} <= flagged["SI"]
    energy = next(i for i in SI.check_range("float32") if i.kind == "Energy")
    assert energy.squared
    assert energy.problem == "underflow"
    assert str(energy).startswith("SI: Energy (1.6e-23 J)² would underflow float32")
    assert Gromacs.check_range(np.float32) == ()


def test_float32_variance_is_wrong_only_where_flagged() -> None:
    def variance(system: type[UnitSystem]) -> float:
        energies = _dynamic(Energy)[npt.NDArray[np.float32], system]([0.0, 0.002], u.eV)
        deviation = energies - energies.mean()
        return float((deviation**2).mean().value) * system.unit_for(Energy).scale ** 2

    assert variance(Atomistic) == pytest.approx(1e-6, rel=1e-6)
    assert variance(SI) != pytest.approx(1e-6, rel=1e-3)


def test_narrow_numpy_construction_warns_on_underflow() -> None:
    with pytest.warns(StorageRangeWarning, match="subnormal"):
        Energy[npt.NDArray[np.float32], SI]([1e-22], u.eV)
    # NumPy's own cast warning follows the caller's errstate.
    with (
        pytest.warns(StorageRangeWarning, match="overflow"),
        np.errstate(over="ignore"),
    ):
        Length[np.float16](1e5, u.angstrom)
    with pytest.warns(StorageRangeWarning, match="subnormal"):
        Energy[npt.NDArray[np.float32]]([1e-22], u.eV).to_system(SI)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Energy[npt.NDArray[np.float32], SI]([1.0], u.eV)
        Energy[npt.NDArray[np.float64], SI]([1e-22], u.eV)


def test_same_scale_bind_keeps_numpy_buffer() -> None:
    raw = np.array([3.5])
    assert u.m(raw).to_system(SI).value is raw


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_narrow_bind_warns_in_both_directions(dtype: type[np.floating[Any]]) -> None:
    with (
        np.errstate(over="ignore"),
        pytest.warns(StorageRangeWarning, match="overflow"),
    ):
        u.m(dtype(np.finfo(dtype).max)).to_system(Atomistic)
    with pytest.warns(StorageRangeWarning, match="subnormal"):
        u.angstrom(dtype(np.finfo(dtype).tiny)).to_system(SI)


class SIConfig(BaseModel):
    cutoff: Length[float, SI]
    timestep: Time[float, Metal]


def test_pydantic_fields_choose_their_system() -> None:
    config = SIConfig.model_validate({"cutoff": "0.5 nm", "timestep": "2 fs"})
    assert config.cutoff.system is SI
    assert config.cutoff.value == pytest.approx(5e-10)
    assert config.timestep.value == pytest.approx(0.002)
    dumped = json.loads(config.model_dump_json())
    assert dumped["cutoff"] == {"kind": "Length", "magnitude": 0.5, "unit": "nanometer"}
    assert SIConfig.model_validate_json(config.model_dump_json()) == config
    with pytest.raises(
        ValueError, match=r"received one in NoSystem\. .*\.to_system\(SI\)"
    ):
        SIConfig(cutoff=u.nm(1.0), timestep=Time[float, Metal](1, u.fs))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]


def test_base_units_must_be_units() -> None:
    wrong: Any = 3.0
    with pytest.raises(
        TypeError, match=r"Numbers\.length must be a unit; received float"
    ):

        class Numbers(UnitSystem, name="numbers"):  # pyright: ignore[reportUnusedClass]
            length = wrong  # ty: ignore[unsound-assignment]
            energy = u.eV
            time = u.fs


def test_the_base_class_has_no_units_to_decode() -> None:
    assert UnitSystem.units == ()


def test_range_reports_mark_only_squared_magnitudes() -> None:
    plain = next(i for i in SI.check_range(np.float16) if not i.squared)
    assert "²" not in str(plain)


def test_kinds_without_a_listed_range_derive_one_from_their_dimensions() -> None:
    unlisted = Kind("ApplicationArea", (2, 0, 0, 0, 0, 0, 0, 0), "square_angstrom")
    low, high = _AXIS_TYPICAL[0]
    assert _typical(unlisted) == pytest.approx((low**2, high**2))
    inverse = Kind("ApplicationInverseTime", (0, 0, -1, 0, 0, 0, 0, 0), "per_fs")
    low, high = _AXIS_TYPICAL[2]
    assert _typical(inverse) == pytest.approx((1 / high, 1 / low))
