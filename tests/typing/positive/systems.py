"""Unit systems in the static type. Also executed at runtime to catch drift."""

from collections.abc import Callable
from typing import assert_type

import jax
import numpy as np
import numpy.typing as npt
import torch

import quantype.numpy as qnp
from quantype import (
    Angle,
    Area,
    Energy,
    Force,
    ForceConstant,
    Length,
    Mass,
    MassDensity,
    Momentum,
    Temperature,
    TemperatureDifference,
    Time,
    Velocity,
    Volume,
    ujax,
    utorch,
)
from quantype import units as u
from quantype.products import LengthTime, TemperaturePerTemperatureDifference
from quantype.systems import (
    ASE,
    BUILTIN_SYSTEMS,
    SI,
    AnySystem,
    Atomistic,
    Metal,
    NoSystem,
    Real,
    UnitSystem,
    system_named,
)

kJ_per_mol = Energy.define_unit(  # noqa: N816 -- conventional unit spelling
    "typing:kJ_per_mol", reference=u.joule, scale=1e3 / 6.02214076e23
)


class Gromacs(UnitSystem, name="typing:gromacs"):
    length = u.nanometer
    energy = kJ_per_mol
    time = u.picosecond


class GromacsFs(Gromacs, name="typing:gromacs-fs"):
    time = u.femtosecond


x_si = Length[float, SI](2.0, u.nm)
e_si = Energy[float, SI](3.0, u.eV)
x_metal = Length[float, Metal](20.0, u.angstrom)
assert_type(x_si, Length[float, SI])
assert_type(x_si + x_si, Length[float, SI])
assert_type(2.0 * x_si, Length[float, SI])
assert_type(x_si * x_si, Area[float, SI])
assert_type(x_si**2, Area[float, SI])
assert_type(e_si / x_si, Force[float, SI])
assert_type((e_si / x_si) * x_si, Energy[float, SI])
assert_type(x_si.system, type[SI])
assert_type(x_si.mean(), Length[float, SI])
assert_type(x_si.max(), Length[float, SI])
assert_type(x_si < 2.0 * x_si, bool)
assert_type(qnp.sqrt(x_si * x_si), Length[float, SI])
assert_type(Length.from_value(2.0, SI), Length[float, SI])
assert_type(Length[float, SI].parse("2 nm"), Length[float, SI])
point = Temperature[float, SI](20.0, u.celsius)
assert_type(point - point, TemperatureDifference[float, SI])

x_default = 2.0 * u.nm
assert_type(x_default, Length[float])
assert_type(x_default, Length[float, NoSystem])
assert_type(Length[float](2, u.nm), Length[float, NoSystem])
assert_type(Length.from_value(2.0, Atomistic), Length[float, Atomistic])
assert_type(Force.from_magnitude(2.0, u.hartree_per_bohr), Force[float])
temperature_ratio = TemperaturePerTemperatureDifference
assert_type(
    temperature_ratio.from_magnitude(2.0, temperature_ratio.unit_named("K/delta_K")),
    TemperaturePerTemperatureDifference[float, NoSystem],
)
raw_forces: npt.NDArray[np.float64] = np.ones(3)
assert_type(
    Force.from_magnitude(raw_forces, u.hartree_per_bohr),
    Force[npt.NDArray[np.float64], NoSystem],
)
assert_type(
    LengthTime.from_magnitude(2.0, LengthTime.unit_named("nm·fs")),
    LengthTime[float, NoSystem],
)
assert_type(system_named("ase"), type[UnitSystem])
assert_type(BUILTIN_SYSTEMS, tuple[type[UnitSystem], ...])
assert_type(x_default.to_system(system_named("si")), Length[float, UnitSystem])

# Raw numbers come from choosing a system, and unbinding keeps the type's kind.
assert_type(x_default.to_system(Real).value, float)
assert_type(x_default.to_system(Real).to_system(NoSystem), Length[float])
assert_type(x_default.apply(lambda raw: raw * 2), Length[float])


def anywhere[S: AnySystem](f: Force[float, S], d: Length[float, S]) -> Energy[float, S]:
    return f * d


def raw_numbers[S: UnitSystem](r: Length[float, S]) -> float:
    assert_type(r / (1.0 * u.fs), Velocity[float, S])
    return r.value


assert_type(anywhere(Force[float](1.0, u.eV_per_angstrom), x_default), Energy[float])
assert_type(anywhere(Force[float, SI](1.0, u.newton), x_si), Energy[float, SI])
assert_type(raw_numbers(x_si), float)


def cutoff_today(r: Length[float]) -> Length[float]:
    return r + r


cutoff_today(x_default)


def work[S: UnitSystem](f: Force[float, S], d: Length[float, S]) -> Energy[float, S]:
    return f * d


assert_type(work(e_si / x_si, x_si), Energy[float, SI])
f_metal = Force[float, Metal](1.0, u.eV_per_angstrom)
assert_type(work(f_metal, x_metal), Energy[float, Metal])

assert_type(x_metal.to_system(SI), Length[float, SI])
assert_type(x_si + x_metal.to_system(SI), Length[float, SI])

# A quantity without a system adopts the other operand's, either side.
assert_type(x_si + 1.0 * u.nm, Length[float, SI])
assert_type(1.0 * u.nm + x_si, Length[float, SI])
assert_type(x_si * (1.0 * u.nm), Area[float, SI])
assert_type((1.0 * u.nm) * x_si, Area[float, SI])
assert_type(e_si / (1.0 * u.nm), Force[float, SI])
assert_type((3.0 * u.eV) / x_si, Force[float, SI])
assert_type(x_si < 1.0 * u.nm, bool)
assert_type(1.0 * u.nm < x_si, bool)
assert_type(x_si * (1.0 * u.fs), LengthTime[float, SI])
assert_type((1.0 * u.fs) * x_si, LengthTime[float, SI])


assert_type(qnp.maximum(x_si, 1.0 * u.nm), Length[float, SI])
assert_type(qnp.maximum(1.0 * u.nm, x_si), Length[float, SI])
assert_type(qnp.where(np.array([True]), x_si, 1.0 * u.nm), Length[float, SI])
assert_type(qnp.clip(x_si, 0.0 * u.nm, None), Length[float, SI])
assert_type(qnp.arctan2(1.0 * u.nm, x_si), Angle[float, SI])
assert_type(qnp.linspace(0.0 * u.nm, x_si), Length[npt.NDArray[np.float64], SI])


assert_type(x_si.to(Atomistic), Length[float, SI])
assert_type((x_default * x_default).simplified(), Area[float])


def shifted[S: AnySystem](r: Length[float, S]) -> Length[float, S]:
    return r + 1.0 * u.angstrom


assert_type(shifted(x_metal), Length[float, Metal])


def literals_adopt[S: AnySystem](r: Length[float, S], f: Force[float, S]) -> None:
    assert_type((1.0 * u.angstrom) + r, Length[float, S])
    assert_type((1.0 * u.angstrom) - r, Length[float, S])
    assert_type((1.0 * u.angstrom) * f, Energy[float, S])
    assert_type((1.0 * u.nm) * r, Area[float, S])
    assert_type(r * (1.0 * u.nm), Area[float, S])
    assert_type(r / (1.0 * u.fs), Velocity[float, S])
    assert_type(r / (1.0 * u.fs).to_system(r.system), Velocity[float, S])


literals_adopt(x_default, 1.0 * u.eV_per_angstrom)
literals_adopt(x_metal, Force[float, Metal](1.0, u.eV_per_angstrom))
assert_type(x_si.__hash__, None)
grid = Length[npt.NDArray[np.float64]](np.ones(3), u.nm)


def integer_literals_adopt[S: UnitSystem](d: Length[int, S]) -> None:
    velocity = assert_type(d / (2.0 * u.s), Velocity[float, S])
    area = assert_type(d * (2.0 * u.m), Area[float, S])
    assert type(velocity.value) is float
    assert type(area.value) is float


integer_length = Length.from_value(3, SI)
integer_literals_adopt(integer_length)
assert_type(integer_length / (2.0 * u.s), Velocity[float, SI])


def array_literals_adopt[S: AnySystem](d: Length[npt.NDArray[np.float64], S]) -> None:
    assert_type(d * (1.0 * u.nm), Area[npt.NDArray[np.float64], S])
    velocity = assert_type(d / (1.0 * u.fs), Velocity[npt.NDArray[np.float64], S])
    assert velocity.system is d.system
    np.testing.assert_allclose(
        velocity.magnitude(u.angstrom_per_fs), d.magnitude(u.angstrom)
    )


array_literals_adopt(grid)
array_literals_adopt(grid.to_system(SI))
assert_type(x_si * grid, Area[npt.NDArray[np.float64], SI])
assert_type(e_si / grid, Force[npt.NDArray[np.float64], SI])
positions: npt.NDArray[np.float64] = np.zeros(3)


def lammps_real_kernel(r: Length[npt.NDArray[np.float64], Real]) -> None:
    del r


lammps_real_kernel(Length[npt.NDArray[np.float64], Real](positions, u.angstrom))
lammps_real_kernel(Length[npt.NDArray[np.float64], SI](positions, u.nm).to_system(Real))

cutoff = Length[float, Gromacs](1.2, u.nm)
assert_type(cutoff + cutoff, Length[float, Gromacs])
assert_type(cutoff.to_system(GromacsFs), Length[float, GromacsFs])
raw: npt.NDArray[np.float32] = np.zeros((4, 3), dtype=np.float32)
forces = Force.from_value(raw, Gromacs)
assert_type(forces, Force[npt.NDArray[np.float32], Gromacs])
assert_type(forces.to_system(Atomistic), Force[npt.NDArray[np.float32], Atomistic])
assert_type(forces.to_system(NoSystem), Force[npt.NDArray[np.float32]])
assert_type(forces[0], Force[npt.NDArray[np.float32], Gromacs])


def harmonic_jax(x: Length[jax.Array, SI]) -> Energy[jax.Array, SI]:
    k = ForceConstant[float, SI](2.0, u.eV_per_angstrom_squared)
    return 0.5 * k * (x**2).sum()


def harmonic_torch(x: Length[torch.Tensor, Metal]) -> Energy[torch.Tensor, Metal]:
    k = ForceConstant[float, Metal](2.0, u.eV_per_angstrom_squared)
    return 0.5 * k * (x**2).sum()


assert_type(
    ujax.grad(harmonic_jax),
    Callable[[Length[jax.Array, SI]], Force[jax.Array, SI]],
)
assert_type(
    ujax.hessian(harmonic_jax),
    Callable[[Length[jax.Array, SI]], ForceConstant[jax.Array, SI]],
)
tx = Length[torch.Tensor, Metal](torch.tensor([1.0], requires_grad=True), u.angstrom)
assert_type(utorch.grad(harmonic_torch(tx), tx), Force[torch.Tensor, Metal])
step = Time[float, Metal](1.0, u.fs)
assert_type(step.to_system(SI), Time[float, SI])

raw_masses: npt.NDArray[np.float64] = np.array([1.0, 12.0])
raw_velocities: npt.NDArray[np.float64] = np.array([0.5, 2.0])
masses = Mass.from_value(raw_masses, ASE)
velocities = Velocity.from_value(raw_velocities, ASE)
assert_type(masses, Mass[npt.NDArray[np.float64], ASE])
assert_type(masses * velocities, Momentum[npt.NDArray[np.float64], ASE])
assert_type(0.5 * masses * velocities**2, Energy[npt.NDArray[np.float64], ASE])
assert_type(
    Mass[float, ASE](12, u.Da) / Volume[float, ASE](4, u.angstrom_cubed),
    MassDensity[float, ASE],
)
assert_type(
    velocities.to_system(Atomistic), Velocity[npt.NDArray[np.float64], Atomistic]
)
