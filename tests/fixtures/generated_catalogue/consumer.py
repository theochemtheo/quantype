"""Portable static contract for an application-generated catalogue."""

from typing import assert_type

import jax
import labquantities.numpy as qnp
import numpy as np
import numpy.typing as npt
import torch
from labquantities import (
    InverseTime,
    Length,
    Pressure,
    Quantity,
    SurfaceTension,
    Temperature,
    u,
    ujax,
)
from labquantities.kinds import (
    DimensionlessKind,
    Div,
    LengthKind,
    Mul,
    SurfaceTensionKind,
    TimeKind,
)
from labquantities.products import LengthTime, PerSurfaceTension

from quantype.systems import SI, AnySystem, Atomistic, NoSystem

length = Length[float](2, u.length.angstrom)
pressure = Pressure[float](3, u.pressure.pascal)

assert_type(length * pressure, SurfaceTension[float])
assert_type(pressure * length, SurfaceTension[float])


def surface_tension[S: AnySystem](d: Length[float, S]) -> None:
    tension = assert_type(d * (1.0 * u.pascal), SurfaceTension[float, S])
    assert_type(tension / (1.0 * u.nm), Pressure[float, S])


surface_tension(length)


def integer_products[S: AnySystem](
    d: Length[int, S], t: SurfaceTension[int, S]
) -> None:
    assert_type(d * (2.0 * u.pascal), SurfaceTension[float, S])
    assert_type(t / (2.0 * u.m), Pressure[float, S])


integer_products(Length.from_value(3, SI), SurfaceTension.from_value(3, SI))

product = length * (3 * u.fs)
assert_type(product, LengthTime[float])
assert_type((3 * u.fs) * length, LengthTime[float])
assert_type(product + product, LengthTime[float])
assert_type(product * 2, LengthTime[float])
assert_type(product.mean(), LengthTime[float])
assert_type(product / (3 * u.fs), Length[float])
assert_type(
    1 / product,
    Quantity[Div[DimensionlessKind, Mul[LengthKind, TimeKind]], float],
)
assert_type(
    1 / product + u.one(1) / product,
    Quantity[Div[DimensionlessKind, Mul[LengthKind, TimeKind]], float],
)
assert_type(1.0 / (2 * u.fs), InverseTime[float])
assert_type(1.0 / (length * pressure), PerSurfaceTension[float])
assert_type(u.angstrom(np.float64(2)), Length[np.float64])
assert_type((300 * u.K).mean(), Temperature[float])
assert_type(length.to_numpy(), Length[npt.NDArray[np.float64]])
assert_type(product.to_numpy(), LengthTime[npt.NDArray[np.float64]])
assert_type(qnp.stack([length, length]), Length[npt.NDArray[np.float64]])

length_si = Length[float, SI](2, u.nm)
pressure_si = Pressure[float, SI](3, u.pascal)
assert_type(length_si * pressure_si, SurfaceTension[float, SI])
assert_type(
    (length_si * pressure_si).to_system(Atomistic), SurfaceTension[float, Atomistic]
)
assert_type((length_si * pressure_si).to_system(NoSystem), SurfaceTension[float])
assert_type(qnp.sqrt(length_si * length_si), Length[float, SI])
assert_type(Length.unit_named("angstrom")(2.0), Length[float])
assert_type(SurfaceTension.kind, str)
assert_type(LengthTime.kind, str)

raw = np.array([3.25], dtype=np.float32)
tension = SurfaceTension.from_value(raw, SI)
assert_type(tension.map_storage(torch.as_tensor), SurfaceTension[torch.Tensor, SI])
assert_type(pressure_si.map_storage(float), Pressure[float, SI])
assert_type(pressure_si.map_storage(np.float32), Pressure[np.float32, SI])
assert_type(tension.apply(np.sort), SurfaceTension[npt.NDArray[np.float32], SI])


class Scalar(float):
    pass


type Array = npt.NDArray[np.float64]


def normalize(a: Array) -> Scalar | Array:
    return Scalar(a.flat[0]) if a.size == 1 else a


assert_type(
    tension.to_numpy().map_storage(normalize), SurfaceTension[float | Array, SI]
)
assert_type(product.to_numpy().map_storage(normalize), LengthTime[float | Array])


def convert_base(q: Quantity[SurfaceTensionKind, npt.NDArray[np.float32], SI]) -> None:
    assert_type(
        q.map_storage(torch.as_tensor), Quantity[SurfaceTensionKind, torch.Tensor, SI]
    )
    assert_type(
        q.to_numpy().map_storage(normalize),
        Quantity[SurfaceTensionKind, float | Array, SI],
    )


def double(x: Length[jax.Array]) -> Length[jax.Array]:
    return x * 2


def compiled(x: Length[jax.Array]) -> None:
    assert_type(ujax.jit(double, donate_argnums=(0,))(x), Length[jax.Array])
