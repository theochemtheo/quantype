---
name: quantype-backends
description: Implement Quantype numerical storage conversion, constructors, dtype handling, reductions and lazy optional-backend integration for Python, NumPy, JAX and Torch. Use for backend dispatch or storage-preservation bugs.
---

# Quantype Backends

Parent: read [Quantype shared guidance](../quantype/SKILL.md). For a change to
physical arithmetic meaning, also read [core](../quantype-core/SKILL.md).

## Construction versus numerical dispatch

`src/quantype/_internal/_construction.py` uses `StorageAlias` to make
`Length[V, S](raw, unit)` an explicit conversion boundary: storage first, unit
system second (default `NoSystem`). `GenericAlias` forwards attribute access to
the origin class, so `StorageAlias` overrides `__getattribute__` for `parse`,
`storage` and `unit_system`. `_internal/_storage.py` dispatches storage
conversions. Convert the input into the requested storage and into the system's
units (`_storage_units.storage_map`; without a system the input unit becomes the
storage unit, except offset units, which store kelvin), and retain the requested
storage after conversion. Typed construction requires an input unit, remembers
it as the display unit, and echoes Python scalars exactly for `float` storage.

`from_value(raw, system)` (a `UnitSystem` only) and
`core._wrap(kind, value, system, display=..., echo=..., storage=...)` are
trusted, coercion-free boundaries. Do not move constructor validation into
wrapping: compiled operations and JAX tree reconstruction may carry tracers or
sentinel leaves.

Unit-first construction always has no system and keeps the unit as the storage
unit. It preserves compatible existing numerical storage and promotes Python
integers to floats. Use `unit(array)` in cross-backend examples; backend-left
multiplication is not promised beyond NumPy. Lists should use typed
constructors.

## Storage invariants

- Support real floating storage. Reject boolean, complex and nonnumerical
  magnitudes; integer inputs may be converted to floating storage. Python/NumPy
  scalar targets reject nonscalar input.
- Scaling operands go through `real_operand` (any real scalar, or a real
  NumPy/JAX/Torch array including tracers) and results through `keep_storage`,
  which keeps the quantity's storage type and dtype.
- Distinguish NumPy floating scalars from zero-dimensional arrays.
  `npt.NDArray[np.float64]` remains an array even after a reduction yields a
  scalar-shaped result.
- NumPy annotations encode dtype; an explicit conflicting `dtype=` fails.
  Torch/JAX storage classes need an explicit `dtype=` when requested, since
  their annotations do not encode dtype.
- Preserve Torch device placement and graph connectivity when converting
  existing tensors. List construction does not automatically enable gradients.
- JAX conversion must avoid host transfer of existing backend arrays.
  Unavailable explicit dtype requests, including float64 without x64 support,
  fail rather than silently returning a different dtype.
- float16/float32 NumPy construction and `.to_system` emit `StorageRangeWarning`
  when converted values overflow or become subnormal. Do not add checks inside
  JAX/Torch traces.

Arithmetic delegates to stored values' operators. `_internal/_numpy.py` holds
the unit rules for `quantype.numpy` and NumPy/Torch dispatch, choosing NumPy,
`jax.numpy` or a Torch adapter (NumPy's names and keywords) per operand.
`core.Quantity._reduce` maps `axis`/`keepdims` to Torch's `dim`/`keepdim` (and
`max`/`min` to `amax`/`amin`) and preserves NumPy array storage, as indexing
does. Shape inference and arbitrary dtype promotion are outside the existing
static contract.

Implicit NumPy coercion, ufuncs and array-function calls on quantities reject
loss of physical meaning. Expose `.magnitude(unit)`, `.value` in a unit system,
or `apply(function)` explicitly at unsupported numerical boundaries.

## Optional imports and validation

Preserve the dependency-free base import and independent optional adapters.
`tests/runtime/test_refactor.py` checks lazy imports, conversion and storage.
`test_optional_backends.py` blocks the other backend in a subprocess, providing
stronger isolation evidence than an all-extras run alone.
`test_binary_failures.py` includes invalid storage/dtype cases.

For gradients, compilation or pytree changes, read
[autodiff](../quantype-autodiff/SKILL.md). For explicit host conversion via
`_storage.host_array`, read [serialization](../quantype-serialization/SKILL.md);
arithmetic must not reuse that detaching boundary.
