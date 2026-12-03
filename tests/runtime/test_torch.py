"""Torch works independently of the JAX extra."""

from typing import Any, cast

# Optional dependency gate must precede backend imports.
import pytest

pytest.importorskip("torch")
import numpy as np
import numpy.typing as npt
import torch

import quantype.numpy as qnp
from quantype import (
    Angle,
    Area,
    Dimensionless,
    Energy,
    Force,
    ForceConstant,
    Length,
    Mass,
    Momentum,
    Temperature,
    Time,
    Velocity,
    u,
    utorch,
)
from quantype.products import LengthEnergy, PerLength
from quantype.systems import SI, Atomistic, NoSystem
from quantype.testing import assert_allclose


@pytest.mark.parametrize("in_meters", [False, True])
def test_torch_aligns_float16_in_working_precision(*, in_meters: bool) -> None:
    lhs, rhs, number = (
        (u.m, u.angstrom, 30000.0) if in_meters else (u.angstrom, u.m, 3e-6)
    )
    raw = torch.tensor(number, dtype=torch.float16, requires_grad=True)
    zero = torch.zeros_like(raw, requires_grad=True)
    result = (lhs(zero) + rhs(raw)).magnitude()
    expected = rhs(raw).magnitude(lhs)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    grad_left, grad_right = torch.autograd.grad(result, (zero, raw))
    (expected_grad,) = torch.autograd.grad(expected, raw)
    torch.testing.assert_close(grad_left, torch.ones_like(zero))
    torch.testing.assert_close(grad_right, expected_grad)


def test_torch_integer_alignment_keeps_fractional_values() -> None:
    ten = Dimensionless.define_unit("lab:ten", reference=u.one, scale=10)
    zero = ten(torch.tensor([0.0], dtype=torch.float16))
    one = torch.tensor([1], dtype=torch.int64)
    torch.testing.assert_close((zero + one).magnitude(), one / 10)
    assert zero != one
    assert zero < one


def _torch_harmonic(x: Length[torch.Tensor]) -> Energy[torch.Tensor]:
    k = 2.0 * u.eV_per_angstrom_squared
    return 0.5 * k * (x**2).sum()


def test_torch_graph_and_higher_derivative() -> None:
    raw = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    x = u.angstrom(raw)
    energy = _torch_harmonic(x)
    first = utorch.grad(energy, x, create_graph=True)
    assert isinstance(first, Force)
    assert type(first.magnitude()) is torch.Tensor
    assert first.magnitude().requires_grad
    assert first.magnitude().grad_fn is not None
    torch.testing.assert_close(first.magnitude(), 2.0 * raw)
    second = utorch.grad(first.sum(), x)
    assert isinstance(second, ForceConstant)
    torch.testing.assert_close(second.magnitude(), torch.full_like(raw, 2.0))
    torch.testing.assert_close((-first).magnitude(), -2.0 * raw)


def test_torch_conversion_preserves_graph_and_canonical_derivative() -> None:
    raw = torch.tensor([0.1, 0.2, 0.3], requires_grad=True)
    x = u.nm(raw).to(u.angstrom)
    energy = _torch_harmonic(x)
    first = utorch.grad(energy, x, retain_graph=True)
    torch.testing.assert_close(
        first.magnitude(u.eV_per_angstrom), torch.tensor([2.0, 4.0, 6.0])
    )
    (raw_gradient,) = torch.autograd.grad(energy.magnitude(u.eV), raw)
    torch.testing.assert_close(raw_gradient, 10.0 * first.magnitude())


def test_torch_raw_model_boundary() -> None:
    x = Length[torch.Tensor, Atomistic](
        torch.tensor([1.0, 2.0], requires_grad=True), u.angstrom
    )
    energy = Energy.from_value(torch.sum(x.value**2), Atomistic)
    torch.testing.assert_close(utorch.grad(energy, x).value, 2.0 * x.value)


def test_torch_rejects_nonscalar_energy() -> None:
    x = u.angstrom(torch.tensor([1.0, 2.0], requires_grad=True))
    energy = x * x * u.eV_per_angstrom_squared(torch.tensor(1.0))
    with pytest.raises(ValueError, match="scalar"):
        utorch.grad(energy, x)


def test_torch_grad_in_another_system() -> None:
    raw = torch.tensor([0.1, 0.2], dtype=torch.float64, requires_grad=True)
    x = Length[torch.Tensor, SI](raw, u.nm)
    k = ForceConstant[float, SI](2.0, u.eV_per_angstrom_squared)
    force = utorch.grad(0.5 * k * (x**2).sum(), x)
    assert force.system is SI
    torch.testing.assert_close(
        torch.as_tensor(force.magnitude(u.eV_per_angstrom)),
        torch.tensor([2.0, 4.0], dtype=torch.float64),
    )
    untyped: Any = utorch.grad
    with pytest.raises(
        TypeError, match="output in Atomistic with respect to an input in SI"
    ):
        untyped(Energy.from_value(x.value.sum(), Atomistic), x)


def test_torch_grad_rescales_atomistic_masses() -> None:
    raw = torch.tensor([0.01, 0.02], dtype=torch.float64, requires_grad=True)
    v = Velocity[torch.Tensor, Atomistic](raw, u.angstrom_per_fs)
    mass = Mass[float, Atomistic](12, u.Da)
    momentum = utorch.grad(0.5 * mass * (v * v).sum(), v)
    assert type(momentum) is Momentum
    torch.testing.assert_close(
        momentum.value,
        torch.tensor([0.12, 0.24], dtype=torch.float64) * 103.64269667160805,
    )


def test_torch_grad_without_a_system_is_in_reference_units() -> None:
    raw = torch.tensor([0.1, 0.2], dtype=torch.float64, requires_grad=True)
    x = Length[torch.Tensor](raw, u.nm)
    k = ForceConstant[float](2.0, u.eV_per_angstrom_squared)
    force = utorch.grad(0.5 * k * (x**2).sum(), x)
    assert force.unit is u.eV_per_angstrom
    torch.testing.assert_close(
        force.magnitude(), torch.tensor([2.0, 4.0], dtype=torch.float64)
    )
    v = Velocity[torch.Tensor](raw, u.angstrom_per_ps)
    mass = Mass[float](12, u.Da)
    momentum = utorch.grad(0.5 * mass * (v * v).sum(), v)
    expected = mass * Velocity[torch.Tensor](raw.detach(), u.angstrom_per_ps)
    torch.testing.assert_close(
        momentum.magnitude(u.eV_fs_per_angstrom),
        expected.magnitude(u.eV_fs_per_angstrom),
    )


def test_torch_tensors_scale_quantities() -> None:
    length = Length[torch.Tensor](torch.tensor([1.0, 2.0]), u.angstrom)
    scaled = length * torch.tensor(2.0)
    assert torch.equal(scaled.magnitude(), torch.tensor([2.0, 4.0]))
    # The quantity's dtype is kept, as unit conversion keeps it.
    doubled = torch.tensor(2.0, dtype=torch.float64) * length
    assert doubled.dtype == torch.float32


def test_grad_takes_several_inputs() -> None:
    x = Length[torch.Tensor](torch.tensor([1.0, 2.0], requires_grad=True), u.angstrom)
    y = Length[torch.Tensor](torch.tensor([3.0], requires_grad=True), u.angstrom)
    k = 2.0 * u.eV_per_angstrom_squared
    energy = 0.5 * k * ((x**2).sum() + (y**2).sum())
    gradients = utorch.grad(energy, [x, y])
    assert len(gradients) == 2
    assert all(isinstance(gradient, Force) for gradient in gradients)
    assert torch.allclose(gradients[1].magnitude(), torch.tensor([6.0]))


def test_torch_functions_apply_unit_rules() -> None:
    angles = Angle[torch.Tensor](torch.tensor([0.0, 90.0]), u.deg)
    untyped_torch: Any = torch
    cosines = cast("Dimensionless[torch.Tensor]", untyped_torch.cos(angles))
    assert isinstance(cosines, Dimensionless)
    assert torch.allclose(cosines.magnitude(), torch.tensor([1.0, 0.0]), atol=1e-6)
    positions = Length[torch.Tensor](torch.tensor([[3.0, 4.0]]), u.angstrom)
    norms = cast(
        "Length[torch.Tensor]", untyped_torch.linalg.vector_norm(positions, dim=-1)
    )
    assert isinstance(norms, Length)
    assert torch.allclose(norms.magnitude(), torch.tensor([5.0]))
    assert isinstance(qnp.linalg.norm(positions, axis=-1), Length)
    stacked = untyped_torch.stack([positions, positions])
    assert stacked.shape == (2, 1, 2)
    spread = untyped_torch.std(Length[torch.Tensor](torch.tensor([1.0, 3.0]), u.nm))
    assert torch.allclose(spread.magnitude(u.nm), torch.tensor(2**0.5))  # unbiased
    with pytest.raises(TypeError, match=r"torch\.fft_fft does not know|does not know"):
        untyped_torch.fft.fft(positions)


def test_quantype_numpy_on_tensors_uses_numpys_names() -> None:
    positions = Length[torch.Tensor](
        torch.tensor([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]]), u.angstrom
    )
    force = Force[torch.Tensor](torch.tensor([0.0, 1.0, 0.0]), u.eV_per_angstrom)
    assert qnp.transpose(positions).shape == (3, 2)
    assert qnp.expand_dims(positions, 0).shape == (1, 2, 3)
    assert qnp.squeeze(qnp.expand_dims(positions, 0)).shape == (2, 3)
    assert qnp.squeeze(qnp.expand_dims(positions, 0), 0).shape == (2, 3)
    assert qnp.concatenate([positions, positions]).shape == (4, 3)
    assert torch.equal(qnp.cumsum(positions).magnitude()[-1], torch.tensor(3.0))
    assert torch.equal(
        qnp.cumsum(positions, axis=0).magnitude()[-1], torch.tensor([1.0, 2.0, 0.0])
    )
    assert torch.equal(
        qnp.diff(positions, axis=0).magnitude(), torch.tensor([[-1.0, 2.0, 0.0]])
    )
    assert qnp.std(positions).shape == ()
    work = qnp.dot(force, positions[1])
    assert isinstance(work, Energy)
    assert float(work.magnitude(u.eV)) == 2.0
    torque = qnp.cross(positions[0], force)
    assert torch.equal(torque.magnitude(), torch.tensor([0.0, 0.0, 1.0]))
    assert torch.equal(
        qnp.linalg.norm(positions, axis=-1).magnitude(), torch.tensor([1.0, 2.0])
    )


def test_statistics_products_and_ranges_on_tensors() -> None:
    lengths = Length[torch.Tensor](torch.tensor([3.0, 1.0, 2.0]), u.nm)
    for result, expected in (
        (qnp.sort(lengths), [1.0, 2.0, 3.0]),
        (qnp.median(lengths), 2.0),
        (qnp.quantile(lengths, 0.5), 2.0),
        (qnp.percentile(lengths, 50), 2.0),
        (qnp.nanmean(lengths), 2.0),
        (qnp.nansum(lengths), 6.0),
        (qnp.nanmedian(lengths), 2.0),
    ):
        assert isinstance(result, Length)
        assert torch.allclose(result.magnitude(), torch.tensor(expected))
    assert int(qnp.argmin(lengths)) == 1
    assert int(qnp.argmax(lengths)) == 0
    assert qnp.argsort(lengths).tolist() == [1, 2, 0]
    assert isinstance(qnp.var(lengths), Area)
    assert isinstance(qnp.square(lengths), Area)
    start = Length[torch.Tensor](torch.tensor(0.0), u.nm)
    grid = qnp.linspace(start, start + 1 * u.nm, 3)
    assert isinstance(grid, Length)
    assert torch.allclose(grid.magnitude(), torch.tensor([0.0, 0.5, 1.0]))
    times = Time[torch.Tensor](torch.tensor([0.0, 1.0, 2.0]), u.fs)
    speeds = Velocity[torch.Tensor](torch.ones(3), u.angstrom_per_fs)
    assert float(qnp.trapezoid(speeds, times).magnitude(u.angstrom)) == 2.0
    forces = Force[torch.Tensor](torch.eye(2), u.eV_per_angstrom)
    work = forces @ Length[torch.Tensor](torch.tensor([3.0, 4.0]), u.angstrom)
    assert isinstance(work, Energy)
    assert torch.equal(work.magnitude(u.eV), torch.tensor([3.0, 4.0]))
    assert lengths.size == 3
    assert lengths.copy().magnitude() is not lengths.magnitude()
    assert type(lengths[0].item().magnitude()) is float


def test_tensor_reductions_ranges_and_clipping() -> None:
    lengths = Length[torch.Tensor](torch.tensor([[1.0, 3.0], [2.0, 0.5]]), u.nm)
    assert torch.equal(lengths.max(axis=1).magnitude(), torch.tensor([3.0, 2.0]))
    assert torch.equal(lengths.min().magnitude(), torch.tensor(0.5))
    start = Length[torch.Tensor](torch.tensor(0.0), u.nm)
    grid = qnp.linspace(start, start + 1 * u.nm, 4, endpoint=False)
    assert torch.allclose(grid.magnitude(), torch.tensor([0.0, 0.25, 0.5, 0.75]))
    area = qnp.trapezoid(lengths[0], dx=2.0)
    assert float(area.magnitude()) == 4.0
    clip: Any = torch.clip
    clipped = clip(lengths, min=1 * u.nm, max=2 * u.nm)
    assert torch.equal(clipped.magnitude(), torch.tensor([[1.0, 2.0], [2.0, 1.0]]))


def test_tensors_on_the_left_and_storage_dtypes() -> None:
    narrow = Length[torch.Tensor](torch.tensor([1.0], dtype=torch.float32), u.angstrom)
    scaled = cast("Any", torch.ones(1)) * narrow
    assert isinstance(scaled, Length)
    wide = narrow * torch.tensor([2.0], dtype=torch.float64)
    assert wide.dtype == torch.float32
    with pytest.raises(TypeError, match="unhashable type"):
        hash(narrow)
    with pytest.raises(TypeError, match="parse accepts scalar/NumPy storage"):
        Length.parse(narrow)


def test_tensor_storage_rejects_complex_and_integer_dtypes() -> None:
    with pytest.raises(ValueError, match="magnitudes must be real numbers"):
        Length[torch.Tensor](torch.tensor([1j]), u.nm)
    with pytest.raises(ValueError, match="real floating dtype"):
        Length[torch.Tensor]([1.0], u.nm, dtype=torch.int64)


def test_assert_allclose_accepts_tensors_that_require_gradients() -> None:
    tracked = torch.tensor([1.0, 2.0], requires_grad=True)
    assert_allclose(Length[torch.Tensor](tracked, u.nm), u.nm(torch.tensor([1.0, 2.0])))


def test_plain_tensors_need_units_to_meet_quantities() -> None:
    lengths = Length[torch.Tensor](torch.tensor([1.0]), u.nm)
    plain: Any = torch.ones(1)
    with pytest.raises(TypeError, match="Cannot add Tensor and Length; give it a unit"):
        _ = plain + lengths
    with pytest.raises(TypeError, match="Cannot add Tensor and Length"):
        torch.add(plain, cast("Any", lengths))
    with pytest.raises(TypeError, match="Cannot subtract Tensor and Length"):
        _ = plain - lengths
    assert isinstance(plain / lengths, PerLength)
    with pytest.raises(TypeError, match=r"torch\.__setitem__ does not know the units"):
        plain[0] = lengths


def test_to_numpy_copies_a_cpu_tensor_into_float64() -> None:
    raw = torch.tensor([1.0, 2.0], dtype=torch.float32)
    lengths = Length[torch.Tensor](raw, u.nm)
    converted = lengths.to_numpy()
    assert isinstance(converted, Length)
    assert converted.unit is u.nm
    stored = converted.magnitude()
    assert stored.dtype == np.float64
    raw[0] = 5.0
    np.testing.assert_array_equal(stored, [1.0, 2.0])


def test_to_numpy_refuses_a_tensor_that_requires_gradients() -> None:
    tracked = Length[torch.Tensor](torch.ones(2, requires_grad=True), u.nm)
    with pytest.raises(ValueError, match="detach first"):
        tracked.to_numpy()
    assert tracked.apply(lambda raw: raw.detach()).to_numpy().magnitude().shape == (2,)


def test_to_numpy_converts_bfloat16_and_sparse_tensors() -> None:
    half = Length[torch.Tensor](torch.tensor([1.5], dtype=torch.bfloat16), u.nm)
    np.testing.assert_array_equal(half.to_numpy().magnitude(), [1.5])
    dense = torch.tensor([[0.0, 1.0], [2.0, 0.0]])
    sparse = Length[torch.Tensor](dense.to_sparse(), u.nm)
    np.testing.assert_array_equal(sparse.to_numpy().magnitude(), dense.numpy())


def test_map_storage_converts_the_stored_buffer_once() -> None:
    raw = np.array([3.25], dtype=np.float32)
    source = Length.from_magnitude(raw, u.nm).to(u.angstrom)
    calls = 0

    def convert(stored: npt.NDArray[np.float32]) -> torch.Tensor:
        nonlocal calls
        calls += 1
        assert stored is raw
        return torch.as_tensor(stored)

    result = source.map_storage(convert)
    assert calls == 1
    assert type(result) is Length
    assert result.system is NoSystem
    assert result.unit is u.angstrom
    assert result.magnitude().item() == 32.5
    tensor = result.magnitude(u.nm)
    assert tensor.dtype == torch.float32
    assert tensor.data_ptr() == raw.ctypes.data
    copied = source.map_storage(lambda a: torch.tensor(a, dtype=torch.float64))
    tensor[0] = 4.0
    assert raw[0] == 4.0
    assert copied.dtype == torch.float64
    assert copied.magnitude(u.nm).item() == 3.25

    # A route via the display unit would overflow the original float32.
    raw[0] = 1e38
    finite = source.map_storage(torch.as_tensor)
    assert finite.magnitude(u.nm).item() == float(raw[0])


def test_map_storage_keeps_bound_product_and_affine_units() -> None:
    raw = np.array([3.25], dtype=np.float32)
    source = Length.from_value(raw, SI).to(u.nm)
    result = source.map_storage(torch.as_tensor)
    assert result.system is SI
    assert result.unit is u.nm
    assert result.value.data_ptr() == raw.ctypes.data
    product = source * Energy[float, SI](2.0, u.J)
    mapped = product.map_storage(torch.as_tensor)
    assert type(mapped) is LengthEnergy
    assert mapped.system is SI
    assert mapped.unit is product.unit
    assert mapped.value.item() == 6.5

    point = Temperature[npt.NDArray[np.float32]]([20.0], u.celsius)
    converted = point.map_storage(torch.as_tensor)
    assert converted.unit is u.celsius
    assert converted.system is NoSystem
    assert converted.magnitude(u.K).data_ptr() == point.magnitude(u.K).ctypes.data
    assert converted.magnitude().item() == pytest.approx(20.0)


def test_map_storage_defers_to_the_converters_memory_contract() -> None:
    raw = np.array([1.0, 2.0], dtype=np.float32)
    reversed_view = Length.from_magnitude(raw[::-1], u.nm)
    with pytest.raises(ValueError, match="negative"):
        reversed_view.map_storage(torch.as_tensor)
    copied = reversed_view.map_storage(lambda a: torch.as_tensor(a.copy()))
    torch.testing.assert_close(copied.magnitude(), torch.tensor([2.0, 1.0]))

    raw.flags.writeable = False
    # Torch normally emits this warning only once per process.
    previous = torch.is_warn_always_enabled()
    torch.set_warn_always(True)
    try:
        with pytest.warns(UserWarning, match="not writable"):
            Length.from_magnitude(raw, u.nm).map_storage(torch.as_tensor)
    finally:
        torch.set_warn_always(previous)


def test_map_storage_leaves_autograd_to_the_converter() -> None:
    leaf = torch.tensor([2.0], requires_grad=True)
    length = Length.from_value(leaf, SI).to(u.nm)
    mapped = length.map_storage(lambda t: t.double())
    (gradient,) = torch.autograd.grad(mapped.value.sum(), leaf)
    assert gradient.item() == 1.0
    with pytest.raises(ValueError, match="autograd graph"):
        mapped.to_numpy()
    detached = length.map_storage(lambda t: t.detach().numpy())
    np.testing.assert_array_equal(detached.value, [2.0])


def test_map_storage_rejects_nonfloating_results() -> None:
    quantity = Length.from_magnitude(np.ones(1), u.nm)
    with pytest.raises(TypeError, match="keep numpy storage"):
        quantity.apply(cast("Any", torch.as_tensor))
    with pytest.raises(TypeError, match="floating dtype"):
        quantity.map_storage(lambda a: torch.tensor(a, dtype=torch.int64))
    with pytest.raises(TypeError, match="floating dtype"):
        quantity.map_storage(lambda _: cast("Any", 1))


@pytest.mark.parametrize(
    "invalid", ["not storage", False, 1j, 2 * u.nm, np.array([True])]
)
def test_map_storage_requires_raw_numbers(invalid: object) -> None:
    with pytest.raises(TypeError, match="real numbers"):
        (2 * u.nm).map_storage(lambda _: cast("Any", invalid))
