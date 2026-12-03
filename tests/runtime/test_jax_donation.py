"""Original-buffer donation is opt-in, not part of global pytree flattening."""

from typing import Any, cast

import pytest

pytest.importorskip("jax")
import jax
import numpy as np
import numpy.typing as npt

from quantype import Energy, Force, Length, Unit, u, ujax
from quantype.kinds import LengthKind
from quantype.systems import SI, NoSystem


def _fresh(values: float | npt.NDArray[Any]) -> jax.Array:
    # Never borrow host memory or donate another call's result.
    put = cast("Any", jax).device_put
    return cast("jax.Array", put(values, may_alias=False))


def _identity[T](x: T) -> T:
    return x


def test_original_storage_donation_and_trace_sharing() -> None:
    traces: list[None] = []

    def choose(
        x: Length[jax.Array], y: Length[jax.Array], *, pred: bool
    ) -> Length[jax.Array]:
        selected = cast("Any", jax.lax).cond(pred, lambda: x, lambda: y)
        return cast("Length[jax.Array]", selected)

    def counted(
        x: Length[jax.Array], y: Length[jax.Array], *, pred: bool
    ) -> Length[jax.Array]:
        traces.append(None)
        return choose(x, y, pred=pred)

    donating = ujax.jit(counted, donate_argnums=0)
    ordinary = ujax.jit(choose)
    numbers = np.random.default_rng(16).random(1024, dtype=np.float32)
    other = Length.from_magnitude(_fresh(numbers + 1), u.nm)
    with jax.enable_x64(new_val=False):
        for unit in (u.angstrom, u.nm, u.bohr):
            for pred in (True, False):
                control = Length.from_magnitude(_fresh(numbers), unit).to(u.m)
                expected = ordinary(control, other, pred=pred)
                raw = _fresh(numbers)
                q = Length.from_magnitude(raw, unit).to(u.m)
                out = donating(q, other, pred=pred)
                out.magnitude().block_until_ready()
                assert type(out) is type(expected) is Length
                assert out.unit == expected.unit == u.angstrom
                assert out.system is expected.system is NoSystem
                np.testing.assert_array_equal(out.magnitude(), expected.magnitude())
                if jax.default_backend() == "cpu":
                    assert raw.is_deleted()
                assert not other.magnitude().is_deleted()
    assert len(traces) == 1


def test_donates_selected_nested_bound_and_plain_arguments() -> None:
    def update(
        state: tuple[dict[str, Length[jax.Array]], Length[jax.Array, SI]],
        keep: jax.Array,
        plain: jax.Array,
        *,
        factor: float,
    ) -> tuple[Length[jax.Array], Length[jax.Array, SI], jax.Array]:
        lengths, bound = state
        return lengths["x"] * factor, bound * factor, plain + keep

    numbers = np.array([3, 5], dtype=np.float32)
    x, bound, keep, plain = (_fresh(numbers + i) for i in range(4))
    state = (
        {"x": Length.from_magnitude(x, u.nm)},
        Length.from_value(bound, SI).to(u.nm),
    )
    a, b, c = ujax.jit(update, donate_argnums=(2, 0))(state, keep, plain, factor=2.0)
    c.block_until_ready()
    assert a.unit == u.angstrom
    assert b.system is SI
    assert b.unit == u.m
    np.testing.assert_array_equal(a.magnitude(), numbers * 20)
    np.testing.assert_array_equal(b.value, (numbers + 1) * 2)
    np.testing.assert_array_equal(c, numbers * 2 + 5)
    if jax.default_backend() == "cpu":
        assert all(raw.is_deleted() for raw in (x, bound, plain))
    assert not keep.is_deleted()


@pytest.mark.parametrize("x64", [False, True])
def test_donation_uses_working_precision_then_restores_dtype(*, x64: bool) -> None:
    divide = Length.define_unit("test:small_storage", reference=u.angstrom, scale=1e-5)
    kernel = ujax.jit(_identity, donate_argnums=0)
    with jax.enable_x64(x64):
        dtypes = (np.float16, np.float32)
        for dtype in (*dtypes, np.float64) if x64 else dtypes:
            vals = np.array([1.123, 12345, -5432], dtype=dtype)
            q = Length.from_magnitude(_fresh(vals), divide)
            expected = np.asarray(q.magnitude(u.angstrom))
            result = kernel(q).magnitude().block_until_ready()
            assert result.dtype == vals.dtype
            np.testing.assert_array_equal(result, expected)

        # Dividing by the float32-rounded bohr factor gives a different last
        # bit than dividing in float64 and casting back to float32.
        vals = np.array([0.5385742783546448], dtype=np.float32)
        q = Length.from_magnitude(_fresh(vals), u.bohr)
        expected = np.asarray(q.magnitude(u.angstrom))
        np.testing.assert_array_equal(kernel(q).magnitude(), expected)


@pytest.mark.parametrize("created_x64", [False, True])
@pytest.mark.parametrize("weak", [False, True])
def test_donation_across_x64_settings(*, created_x64: bool, weak: bool) -> None:
    traces: list[None] = []

    def counted(x: Length[jax.Array]) -> Length[jax.Array]:
        traces.append(None)
        return x

    ordinary = ujax.jit(_identity)
    donating = ujax.jit(counted, donate_argnums=0)
    dtype = np.float64 if created_x64 else np.float32
    values = 1.25 if weak else np.array(1.25, dtype=dtype)
    signatures = set[tuple[np.dtype[Any], bool]]()
    with jax.enable_x64(not created_x64):
        for unit in (u.angstrom, u.nm, u.bohr):
            with jax.enable_x64(created_x64):
                control = Length.from_magnitude(_fresh(values), unit)
                donated = Length.from_magnitude(_fresh(values), unit)
            expected = ordinary(control).magnitude()
            result = donating(donated).magnitude()
            assert result.dtype == expected.dtype
            assert result.weak_type == expected.weak_type == weak
            np.testing.assert_array_equal(result, expected)
            signatures.add((expected.dtype, expected.weak_type))
    assert len(traces) == len(signatures)


def test_low_precision_unit_scale_converts_in_working_precision() -> None:
    unit = Unit[LengthKind](
        "lab:scaled", "Length", scale=cast("float", np.float16(0.75))
    )
    with jax.enable_x64(new_val=True):
        values = np.array([1.0, 4.0], np.float64)
        control = Length.from_magnitude(_fresh(values), unit)
        donated = Length.from_magnitude(_fresh(values), unit)
        expected = ujax.jit(_identity)(control).magnitude()
        result = ujax.jit(_identity, donate_argnums=0)(donated).magnitude()
        assert result.dtype == expected.dtype == np.float64
        assert not result.weak_type
        np.testing.assert_array_equal(expected, [0.75, 3.0])
        np.testing.assert_array_equal(result, expected)


def test_identity_does_not_flush_subnormals_or_strengthen_weak_types() -> None:
    kernel = ujax.jit(_identity, donate_argnums=0)
    bits = np.array([0, 0x80000000, 1, 0x80000001], dtype=np.uint32)
    result = kernel(Length.from_magnitude(_fresh(bits.view(np.float32)), u.angstrom))
    np.testing.assert_array_equal(np.asarray(result.magnitude()).view(np.uint32), bits)
    weak = _fresh(1.0)
    assert kernel(Length.from_magnitude(weak, u.angstrom)).magnitude().weak_type
    other = _fresh(1.0)
    converted = kernel(Length.from_magnitude(other, u.nm)).magnitude()
    assert converted.weak_type
    assert float(converted) == 10.0


def test_donation_uses_one_floating_factor_signature() -> None:
    traces: list[None] = []

    def counted(x: Length[jax.Array]) -> Length[jax.Array]:
        traces.append(None)
        return x

    kernel = ujax.jit(counted, donate_argnums=0)
    with jax.enable_x64(new_val=False):
        for scale in (2**32, np.float64(0.25), 3.0):
            unit = Unit[LengthKind]("lab:scaled", "Length", scale=scale)
            numbers = np.array([2.0], np.float32)
            q = Length.from_magnitude(_fresh(numbers), unit)
            result = kernel(q).magnitude(u.angstrom)
            np.testing.assert_array_equal(result, numbers * float(scale))
    assert len(traces) == 1


def test_disabled_jit_preserves_donated_argument() -> None:
    raw = _fresh(np.array([1.0], np.float32))
    q = Length.from_magnitude(raw, u.nm)
    kernel = ujax.jit(_identity, donate_argnums=0)
    with jax.disable_jit():
        assert kernel(q) is q
    assert not raw.is_deleted()


def test_factor_out_of_range_before_donation() -> None:
    unit = Length.define_unit("test:tiny_storage", reference=u.angstrom, scale=1e-60)
    raw = _fresh(np.array([1], dtype=np.float32))
    with (
        jax.enable_x64(new_val=False),
        pytest.raises(ValueError, match="working precision"),
    ):
        ujax.jit(_identity, donate_argnums=0)(Length.from_magnitude(raw, unit))
    assert not raw.is_deleted()


def test_differentiation_inside_and_outside_donating_jit() -> None:
    def harmonic(x: Length[jax.Array]) -> Energy[jax.Array]:
        return (u.eV_per_angstrom_squared(0.5) * (x**2)).sum()

    inside = ujax.jit(ujax.grad(harmonic), donate_argnums=0)
    outside = ujax.grad(ujax.jit(harmonic, donate_argnums=0))
    numbers = np.array([1, 2, 3], dtype=np.float32)
    for gradient in (inside, outside):
        q = Length.from_magnitude(_fresh(numbers), u.nm).to(u.bohr)
        force = gradient(q)
        assert type(force) is Force
        assert force.unit == u.eV_per_angstrom
        np.testing.assert_array_equal(force.magnitude(), numbers * 10)


def test_vmap_around_donating_jit() -> None:
    mapped = ujax.vmap(ujax.jit(_identity, donate_argnums=0))
    raw = _fresh(np.array([1, 2], dtype=np.float32))
    out = mapped(Length.from_magnitude(raw, u.nm))
    assert out.unit == u.angstrom
    np.testing.assert_array_equal(out.magnitude(), [10, 20])
    # The outer vmap already flattened to reference units.
    assert not raw.is_deleted()


def test_requires_distinct_positions_supplied_positionally() -> None:
    for invalid in (-1, (0, 0)):
        with pytest.raises(ValueError, match="distinct nonnegative"):
            ujax.jit(_identity, donate_argnums=invalid)
    with pytest.raises(ValueError, match="supplied positionally"):
        ujax.jit(_identity, donate_argnums=0)(x=1.0)
