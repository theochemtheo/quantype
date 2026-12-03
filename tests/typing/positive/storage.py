"""Explicit storage conversion and the SupportsToNumpy protocol."""

from collections.abc import Callable
from typing import assert_type

import jax
import numpy as np
import numpy.typing as npt
import torch

from quantype import Energy, Force, Length, Quantity, u
from quantype.kinds import EnergyKind
from quantype.products import LengthEnergy
from quantype.systems import ASE, SI, AnySystem, NoSystem
from quantype.typing import SupportsToNumpy

type Array = npt.NDArray[np.float64]


def numpy_form[B](value: SupportsToNumpy[B] | None) -> B:
    assert value is not None
    return value.to_numpy()


energy = Energy.from_value(1.5, ASE)
assert_type(numpy_form(energy), Energy[Array, ASE])
assert_type(numpy_form(Energy[float](1.5, u.eV)), Energy[Array, NoSystem])
forces = Force.from_value(np.zeros(3), SI)
assert_type(numpy_form(forces), Force[Array, SI])
product = Length.from_value(2.0, SI) * Energy.from_value(3.0, SI)
assert_type(numpy_form(product), LengthEnergy[Array, SI])

narrow = Length[npt.NDArray[np.float16]]([1.0], u.m)
assert_type(
    narrow + u.angstrom(np.zeros(1, np.float16)), Length[npt.NDArray[np.float16]]
)


def from_base(quantity: Quantity[EnergyKind, float, ASE]) -> None:
    assert_type(numpy_form(quantity), Quantity[EnergyKind, Array, ASE])


def from_optional(quantity: Energy[float, ASE] | None) -> None:
    assert_type(numpy_form(quantity), Energy[Array, ASE])


def copy_array(raw: Array) -> Array:
    return raw.copy()


def normalizer[T](scalar: Callable[[np.float64], T]) -> Callable[[Array], T | Array]:
    def normalize(raw: Array) -> T | Array:
        return scalar(raw.flat[0]) if raw.size == 1 else raw

    return normalize


normalize = normalizer(float)


def convert[S: AnySystem](
    quantity: Length[Array, S], to_jax: Callable[[Array], jax.Array]
) -> None:
    assert_type(quantity.map_storage(torch.as_tensor), Length[torch.Tensor, S])
    assert_type(quantity.map_storage(to_jax), Length[jax.Array, S])
    assert_type(quantity.map_storage(copy_array), Length[Array, S])
    assert_type(quantity.map_storage(normalize), Length[float | Array, S])
    assert_type(quantity.apply(np.sort), Length[Array, S])


def convert_scalar[S: AnySystem](quantity: Length[float, S]) -> None:
    assert_type(quantity.map_storage(float), Length[float, S])
    assert_type(quantity.map_storage(np.float32), Length[np.float32, S])
    assert_type(quantity.map_storage(np.float64), Length[np.float64, S])


def convert_base(quantity: Quantity[EnergyKind, Array, SI]) -> None:
    assert_type(
        quantity.map_storage(torch.as_tensor), Quantity[EnergyKind, torch.Tensor, SI]
    )
    assert_type(
        quantity.map_storage(normalize), Quantity[EnergyKind, float | Array, SI]
    )


raw = np.array([3.25], dtype=np.float32)
unbound = Length.from_magnitude(raw, u.nm).to(u.angstrom)
assert_type(unbound.map_storage(torch.as_tensor), Length[torch.Tensor, NoSystem])
bound = Length.from_value(raw, SI).to(u.nm)
assert_type(bound.map_storage(torch.as_tensor), Length[torch.Tensor, SI])
assert_type(
    (bound * Energy[float, SI](2.0, u.J)).map_storage(torch.as_tensor),
    LengthEnergy[torch.Tensor, SI],
)

assert_type(u.m(np.array([3.25])).map_storage(normalize), Length[float | Array])
