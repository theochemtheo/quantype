"""Generated Torch adapters return quantities from the application catalogue."""

import numpy as np
import torch
from labquantities import (
    Energy,
    Force,
    Length,
    Quantity,
    SurfaceTension,
    Time,
    u,
    utorch,
)

from quantype.systems import SI


def test_gradient() -> None:
    x = Length[torch.Tensor](torch.tensor([1.0, 2.0], requires_grad=True), u.angstrom)
    energy = Energy[torch.Tensor]((x.magnitude(u.angstrom) ** 2).sum(), u.eV)

    gradient = utorch.grad(energy, x)

    assert isinstance(gradient, Force)
    torch.testing.assert_close(gradient.magnitude(), torch.tensor([2.0, 4.0]))


def test_structural_gradient() -> None:
    x = Length[torch.Tensor](torch.tensor([1.0, 2.0], requires_grad=True), u.angstrom)
    q = x * (3 * u.fs)
    gradient = utorch.grad(q.sum(), x)
    assert isinstance(q, Quantity)
    # A product class over one of its factors is the other factor.
    assert type(gradient) is Time
    torch.testing.assert_close(gradient.magnitude(), torch.tensor([3.0, 3.0]))


def test_map_storage_custom_kind() -> None:
    raw = np.array([3.25], dtype=np.float32)
    source = SurfaceTension.from_value(raw, SI).to(u.surface_tension.surface_tension)
    result = source.map_storage(torch.as_tensor)
    assert type(result) is SurfaceTension
    assert result.system is SI
    assert result.unit is source.unit
    assert result.value.data_ptr() == raw.ctypes.data
