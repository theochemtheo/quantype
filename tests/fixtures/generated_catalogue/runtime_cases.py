"""Run with pytest after generating labquantities in this fixture project."""

import operator
import pickle
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import labquantities.numpy as qnp
import pytest
from labquantities import (
    Area,
    Force,
    InverseTime,
    Length,
    Mass,
    Pressure,
    Quantity,
    SurfaceTension,
    TemperatureDifference,
    Time,
    Velocity,
    u,
)
from labquantities.products import LengthTime

from quantype import Length as OriginalLength
from quantype import u as original_units
from quantype.systems import ASE, SI, Atomic, Atomistic, NoSystem
from quantype.typing import QuantityType, quantity_type


def test_physical_algebra() -> None:
    length = Length[float](2, u.length.angstrom)
    pressure = Pressure[float](3, u.pressure.pascal)

    assert isinstance(length * pressure, SurfaceTension)
    assert isinstance(pressure * length, SurfaceTension)
    assert length * pressure == pressure * length
    assert not isinstance(length, OriginalLength)
    product = length * (3 * u.fs)
    assert (product + product).magnitude() == 12
    assert (product * 2).mean().magnitude() == 12
    inverse = 1.0 / (2 * u.fs)
    assert isinstance(inverse, InverseTime)
    assert inverse.magnitude() == 0.5
    inverse_tension = 1.0 / (length * pressure)
    assert inverse_tension.kind == "Pow[SurfaceTension,-1]"  # as tension ** -1
    assert inverse_tension.magnitude() == pytest.approx(
        1.0 / (length * pressure).magnitude()
    )


def test_structural_reciprocals() -> None:
    quantities = (
        (2 * u.angstrom) * (3 * u.fs),
        (2 * u.angstrom) / (3 * u.bohr_magneton),
        (2 * u.angstrom) ** 4,
    )
    for q in quantities:
        # Product classes belong to this catalogue's structural base.
        assert isinstance(q, Quantity)
        scalar_inverse = 1 / q
        assert type(scalar_inverse) is Quantity
        explicit_inverse = u.one(1) / q
        assert (scalar_inverse + explicit_inverse).magnitude() == 2 / q.magnitude()
        assert (1 / (1 / q)).kind == (u.one(1) / scalar_inverse).kind
    mixed = (2 * u.angstrom) * (3 * original_units.fs)
    with pytest.raises(TypeError, match="mixed-catalogue"):
        1 / mixed
    # An explicit numerator remains usable without merging nominal identities.
    explicit = u.one(1) / mixed
    assert explicit.magnitude() == 1 / mixed.magnitude()
    other = original_units.one(1) / quantities[0]
    with pytest.raises(TypeError, match="Cannot add"):
        other + 1 / quantities[0]


def test_unit_systems_cover_new_kinds() -> None:
    tension = Length[float, SI](2, u.nm) * Pressure[float, SI](3, u.pascal)
    assert isinstance(tension, SurfaceTension)
    assert tension.system is SI
    assert tension.value == pytest.approx(6e-9)
    unit = SI.unit_for(SurfaceTension)
    assert unit.name == "si:SurfaceTension"
    assert unit.symbol == "J/m^2"
    assert Atomistic.unit_for(SurfaceTension) is u.surface_tension.surface_tension
    assert tension.to_system(Atomistic).magnitude(unit) == pytest.approx(6e-9)
    wire = tension.to_dict()
    assert wire["unit"] == "si:SurfaceTension"
    assert SurfaceTension[float, SI].parse(wire).value == pytest.approx(6e-9)
    restored = SurfaceTension.parse(wire, units=SI.units)
    assert restored.magnitude(unit) == pytest.approx(6e-9)
    assert qnp.sqrt(Length[float, SI](2, u.nm) ** 2).system is SI


def test_system_units_decode_without_the_system() -> None:
    tension = Pressure[float](3, u.pascal) * Length[float](2, u.length.meter)
    wire = tension.to_dict()
    assert wire["unit"] == "si:SurfaceTension"
    assert SurfaceTension.parse(wire) == tension
    bound = SurfaceTension[float, SI].from_value(6.0, SI)
    assert SurfaceTension.parse(bound.to_dict()) == bound


def test_inherited_system_bases() -> None:
    assert ASE.unit_for(Time) is u.ase_time
    timestep = Time.from_value(1.0, ASE).to_system(NoSystem)
    velocity = u.nanometer(3.0) / timestep
    wire = velocity.to_dict()
    assert wire["unit"] == "nanometer/ase_time"
    assert Velocity.parse(wire).magnitude(u.ase_velocity) == pytest.approx(30.0)

    atomic = Atomic.unit_for(Time)
    assert atomic.scale == u.atomic_time.scale
    assert atomic.name == "atomic:Time"


def test_kind_names_on_classes() -> None:
    assert SurfaceTension.kind == "SurfaceTension"
    assert (2 * u.angstrom * Pressure[float](1, u.pascal)).kind == "SurfaceTension"
    product = (2 * u.angstrom) * (3 * u.fs)
    assert type(product).kind == product.kind == "Mul[Length,Time]"


def test_quantity_annotations() -> None:
    tension = quantity_type(SurfaceTension[float, SI])
    assert tension == QuantityType(SurfaceTension, float, SI)
    product = quantity_type(LengthTime[float])
    assert product == QuantityType(LengthTime, float, NoSystem)
    assert quantity_type(OriginalLength[float]) != quantity_type(Length[float])


def test_portable_unit_factors() -> None:
    assert u.lab_sqrt2(2).magnitude(u.angstrom) == 2 * 2**0.5
    assert u.lab_point(1).magnitude(u.kelvin) == 2.5
    # Even when two binary64 scales multiply to a rounded 1.0, their
    # definitions need not cancel. The application catalogue keeps its factors.
    reciprocal = Length.define_unit(
        "lab:reciprocal", reference=u.angstrom, scale=1 / u.lab_sqrt2.scale
    )
    area = u.lab_sqrt2(1.0) * reciprocal(1.0)
    assert area.unit is not u.angstrom_squared
    assert Area.parse(area.to_dict(), units=(reciprocal,)).unit == area.unit
    assert (u.joule(1.0) / u.meter(1.0)).unit is u.newton
    force = u.eV(1.0) / u.lab_sqrt2(1.0)
    assert Force.parse(force.to_dict()).unit == force.unit
    assert ASE.unit_for(Mass) is u.dalton


def test_unit_lookup() -> None:
    assert Length.unit_named("lab_sqrt2") is u.lab_sqrt2
    assert Length.unit_named("Å") is u.angstrom
    tension = u.surface_tension.surface_tension
    assert SurfaceTension.unit_named("surface_tension") is tension
    with pytest.raises(ValueError, match="Expected Length; received Pressure"):
        Length.unit_named("pascal")
    with pytest.raises(ValueError, match="Unknown unit 'furlong' for Length"):
        Length.unit_named("furlong")


def test_serialization_roundtrip() -> None:
    length = Length[float](2, u.length.nanometer)

    restored = Length.parse(length.to(u.length.nanometer).to_dict())

    assert isinstance(restored, Length)
    assert restored == length
    assert Length.parse("2 nm", units=(u.nm,)) == length
    assert u.nm is u.length.nanometer
    assert u.nm is not original_units.nm
    with pytest.raises(ValueError, match="shadows builtin"):
        Length.parse("2 nm", units=(original_units.nm,))


def test_pickle_keeps_the_catalogue() -> None:
    length = Length[float](2, u.nm)

    restored = pickle.loads(pickle.dumps(length))  # noqa: S301 -- bytes written here
    unit = pickle.loads(pickle.dumps(u.nm))  # noqa: S301 -- bytes written here

    assert restored == length
    assert restored + length == 2 * length
    assert unit.semantic is u.nm.semantic
    assert unit.semantic is not original_units.nm.semantic
    with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as pool:
        scaled = pool.submit(operator.mul, 2.0, u.nm).result()
    assert type(scaled) is Length
    assert scaled == length


def test_math_preserves_catalogue() -> None:
    length = Length[float](2, u.length.angstrom)

    result = qnp.sqrt(length**2)

    assert isinstance(result, Length)
    assert result == length
    ratio = length / length
    assert type(qnp.exp(ratio)) is type(ratio)  # the catalogue's own Dimensionless
    assert type(qnp.arccos(ratio)).__module__.startswith("labquantities")


def test_temperature_difference() -> None:
    cold = u.celsius(0)
    warm = u.kelvin(300)

    difference = warm - cold

    assert isinstance(difference, TemperatureDifference)
    kelvin = [q.to_system(Atomistic).value for q in (difference, warm, cold)]
    assert kelvin[0] == kelvin[1] - kelvin[2]
