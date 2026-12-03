"""Generated JAX adapters return quantities from the application catalogue."""

import jax
import numpy as np
from labquantities import Energy, Force, ForceConstant, Length, Quantity, u, ujax


def energy(x: Length[jax.Array]) -> Energy[jax.Array]:
    return Energy[jax.Array]((x.magnitude(u.angstrom) ** 2).sum(), u.eV)


def test_jit_gradient() -> None:
    x = Length[jax.Array]([1, 2], u.angstrom)

    gradient = ujax.jit(ujax.grad(energy))(x)

    assert isinstance(gradient, Force)
    np.testing.assert_array_equal(gradient.magnitude(), [2, 4])


def test_donating_structural_quantity() -> None:
    q = Length[jax.Array]([2, 3], u.nm) * (3 * u.fs)
    doubled = ujax.jit(lambda value: value + value, donate_argnums=0)(q)
    assert type(doubled) is type(q)
    np.testing.assert_array_equal(doubled.magnitude(), [120, 180])


def test_structural_transforms() -> None:
    q = Length[jax.Array]([2, 3], u.angstrom) * (3 * u.fs)
    leaves, _ = jax.tree_util.tree_flatten(q)
    assert len(leaves) == 1
    doubled = ujax.jit(lambda value: value + value)(q)
    inverse = ujax.jit(lambda value: 1 / value)(q)
    mapped = ujax.vmap(lambda value: 1 / value)(q)
    assert type(doubled) is type(q)
    assert isinstance(q, Quantity)
    assert type(inverse) is Quantity
    assert type(mapped) is Quantity
    np.testing.assert_array_equal(doubled.magnitude(), [12, 18])
    np.testing.assert_allclose(inverse.magnitude(), [1 / 6, 1 / 9])
    np.testing.assert_array_equal(mapped.magnitude(), inverse.magnitude())
    assert (inverse + u.one(1) / q).kind == inverse.kind


def test_hessian() -> None:
    x = Length[jax.Array]([1, 2], u.angstrom)

    hessian = ujax.hessian(energy)(x)

    assert isinstance(hessian, ForceConstant)
    np.testing.assert_array_equal(hessian.magnitude(), 2 * np.eye(2))
