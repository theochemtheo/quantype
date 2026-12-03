"""Each marked line must produce a diagnostic in every supported checker."""

from collections.abc import Hashable

import numpy as np
import numpy.typing as npt
import torch

import quantype.numpy as qnp
from quantype import (
    Energy,
    EnergyDensity,
    EnergyPerAtom,
    Force,
    Length,
    Pressure,
    Quantity,
    Temperature,
    Time,
    ujax,
)
from quantype import units as u
from quantype.catalogue import require_generated_format
from quantype.kinds import ChargeKind, LengthKind, Mul
from quantype.systems import (
    ASE,
    SI,
    AnySystem,
    Atomistic,
    Metal,
    NoSystem,
    Real,
    UnitSystem,
)


def energy_only(value: Energy[float]) -> None:
    pass


def pressure_only(value: Pressure[float]) -> None:
    pass


def per_atom_only(value: EnergyPerAtom[float]) -> None:
    pass


energy_only(1.0 * u.angstrom)  # error
ujax.jit(energy_only, donate_argnums=0)(1.0 * u.angstrom)  # error
bad_addition = (1.0 * u.eV) + (1.0 * u.angstrom)  # error
bad_conversion = (1.0 * u.angstrom).to(u.eV)  # error
pressure_only((1.0 * u.eV) / ((1.0 * u.angstrom) ** 3))  # error
per_atom_only(1.0 * u.eV)  # error
bad_temperature = (300 * u.K) + (280 * u.K)  # error
bad_sine = qnp.sin(2.0 * u.angstrom)  # error
bad_exponential = qnp.exp(1.0 * u.eV)  # error
bad_root = qnp.sqrt(1.0 * u.eV)  # error
bad_constructor = Length[float](2, u.energy.hartree)  # error
bad_definition = Temperature.define_unit("bleb", reference=u.nm)  # error
missing_unit = Length[float](2)  # error
wrong_named_unit = Length[float](2, Force.unit_named("newton"))  # error
unit_name_not_string = Length.unit_named(u.nm)  # error
Length[float](2, u.nm).kind = "Energy"  # error
display_unit_given = Length[float](2, u.nm, display=u.nm)  # error
Length[float](2, u.nm)[0] = 1 * u.nm  # error

point = 300 * u.K
bad_point_sum = point.sum()  # error
bad_builtin_point_sum = sum([point, point])  # error
bad_point_from_zero = 0 - point  # error

product = (2 * u.angstrom) * (3 * u.fs)
ratio = (2 * u.eV) / (3 * u.fs)
bad_structural_sum = product + ratio  # error
# Length * Time and Time * Length are one product class, but products of
# more factors keep the order they were written in.
bad_structural_nominal_sum = product * ratio + ratio * product  # error
speed = 2 * u.angstrom_per_fs
bad_power_sum = speed**2 + speed**3  # error

# Unit systems never mix; .to_system(...) is the explicit bridge.
x_si = Length[float, SI](2.0, u.nm)
x_metal = Length[float, Metal](20.0, u.angstrom)
e_si = Energy[float, SI](3.0, u.eV)
mixed_addition = x_si + x_metal  # error
mixed_ratio = e_si / x_metal  # error
mixed_comparison = x_si < x_metal  # error
t_ase = Time[float, ASE](1.0, u.ase_time)
mixed_ase = t_ase + Time[float, Atomistic](10.0, u.fs)  # error
energy_only(e_si)  # error
default_length: Length[float] = x_si  # error
not_a_system = Length[float, int]  # error
swapped_parameters = Length[SI, float]  # error
converted = x_si.to_system(Metal)
converted_is_metal = x_si + converted  # error


def work[S: UnitSystem](f: Force[float, S], d: Length[float, S]) -> Energy[float, S]:
    return f * d


mixed_generic = work(e_si / x_si, x_metal)  # error


def mixed_products[S: UnitSystem](
    si: Length[float, SI],
    real: Length[float, Real],
    time: Time[float, Real],
    generic: Length[float, S],
    tree: Quantity[Mul[LengthKind, ChargeKind], float, Real],
) -> None:
    _mixed_product = si * real  # error
    _mixed_division = si / time  # error
    _mixed_generic_division = generic / time  # error
    _mixed_structural_division = si / tree  # error
    _mixed_maximum = qnp.maximum(si, real)  # error


# Without a system there are no raw numbers. Arithmetic adopts the other
# operand's system, but parameters don't.
x_none = Length[float](2.0, u.nm)
raw_without_system = x_none.value  # error
raw_numbers_need_a_system = Length.from_value(2.0, NoSystem)  # error
magnitudes_in_a_unit_of_the_kind = Force.from_magnitude(2.0, u.eV)  # error
unit_of_the_same_dimensions = EnergyDensity.from_magnitude(2.0, u.Pa)  # error
apply_replaces_with_value = x_si.with_value(2.0)  # error
mixed_systems_after_adopting = (x_none + x_si) + x_metal  # error
unbound_is_not_bound: Length[float, SI] = x_none  # error
unbound_work = work(e_si / x_si, x_none)  # error


def raw_anywhere[S: AnySystem](r: Length[float, S]) -> float:
    return r.value  # error


# Plain numbers are only added to Dimensionless values; only those convert to float.
bad_plain_addition = (2 * u.nm) + 1  # error
bad_float = float(2 * u.nm)  # error
bad_text_scale = (2 * u.nm) * "2"  # error
bad_reinterpret = Length.reinterpret(2.0)  # error
bad_point_from_zero = 0 - (300 * u.K)  # error


def _pair(raw: float) -> npt.NDArray[np.float64]:
    return np.array([raw, raw])


def _integer(_: object) -> int:
    return 1


def _integer_or_array(raw: npt.NDArray[np.float32]) -> int | npt.NDArray[np.float32]:
    return int(raw.flat[0]) if raw.size == 1 else raw


apply_keeps_the_storage = Length[float](1.0, u.nm).apply(_pair)  # error
length_array = Length.from_magnitude(np.array([3.25], dtype=np.float32), u.nm)
length_array.apply(torch.as_tensor)  # error
length_array.map_storage(lambda _: "not storage")  # error
length_array.map_storage(lambda _: 1)  # error
length_array.map_storage(_integer)  # error
length_array.map_storage(_integer_or_array)  # error
unbound_storage_value = length_array.map_storage(torch.as_tensor).value  # error
any_system_is_no_system = x_si.to_system(AnySystem)  # error
mixed_kinds_in_numpy = qnp.maximum(2.0 * u.nm, 2.0 * u.eV)  # error
float_stack: Energy[float] = qnp.stack([1.0 * u.eV, 2.0 * u.eV])  # error
shown_without_a_system = x_si.to(NoSystem)  # error
quantities_are_unhashable: Hashable = Length[float](1.0, u.nm)  # error
format_is_a_number = require_generated_format("1", "labquantities")  # error
