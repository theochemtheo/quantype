# Quantities

Public imports: `from quantype import Length, Energy, Force, Quantity, u` and
`from quantype.systems import SI, Atomistic, NoSystem`.
The rules below apply to all named quantity classes. The
[generated catalogue](catalogue.md) supplies the exact
[kinds](../explanation/glossary.md#kind "A nominal physical meaning, not just a dimension vector.")
and relations; this page describes the shared handwritten API and generated
type refinements.
Each Python fence is independently executable.

## Construction and storage

### Quantity constructors

The constructor form is `Length[V, S](value, unit, *, dtype=..., display=True)`;
`S` defaults to `NoSystem`. `V` is real floating storage: Python `float`, a
NumPy floating scalar or array, `jax.Array`, or `torch.Tensor`. Lists and
integers can be converted by typed constructors. Boolean, complex, and
nonnumerical inputs are rejected. Scalar targets reject nonscalar input; NumPy
array storage also supports zero-dimensional arrays. NumPy annotations encode
dtype; JAX and Torch use `dtype=`. Optional backends require their respective
Quantype extras.

| Entry point | Accepted input | Result and copying boundary |
| --- | --- | --- |
| `Length[V, S](value, unit)` | Numerical scalar, array, or sequence and a Length unit | Converts storage to `V` and units to `S`; in `NoSystem`, keeps input storage units except offset temperatures |
| `Length(value, unit)` | Numerical input and a Length unit | Infers storage from floats/arrays; for integer static precision use `Length[float]` |
| `u.nm(value)` or `value * u.nm` | Real scalar or floating array/backend scalar, not a list or integer array/backend scalar | `Length` without a system; compatible floating storage is retained, Python integers become floats |
| [`Length.from_value(value, system)`](#from_value) | Accepted raw real/floating storage already in a `UnitSystem`'s units | Preserves raw storage without coercion or copying |
| [`Length.from_magnitude(value, unit)`](#from_magnitude) | Accepted raw real/floating storage already in a Length unit | `Length` without a system, stored and shown in `unit`; preserves raw storage without coercion or copying |
| [`Length.parse(data, *, units=())`](#parse) | Scalar string or quantity object | Float or float64 NumPy array; choose a `TypeAdapter` for specific storage |

These guarantees describe when construction stores the **same array object**:

| Route | Keeps the array when |
| --- | --- |
| `Length[V](value, unit)` | `value` is a plain NumPy `ndarray` with the requested dtype, and the unit conversion has scale 1 and offset 0 |
| `Length[V, S](value, unit)` | `value` is a plain NumPy `ndarray` with the requested dtype, and `unit` has no offset and the scale of `S.unit_for(Length)`, as `u.angstrom` has in `Atomistic` |
| `u.nm(value)`, `value * u.nm` | `value` is a floating array, and `unit` has no offset |
| `Length.from_value(value, system)` | always, for accepted inputs |
| `Length.from_magnitude(value, unit)` | always, for accepted inputs |

Normalizing a composed dimensionless unit changes the storage unit, but
doesn't copy the array if the numbers are unchanged. A different array object
doesn't necessarily mean a different buffer: typed NumPy construction can
turn a matching-dtype `np.memmap` into a plain `ndarray` sharing the same
memory. Torch construction can share a compatible CPU NumPy buffer and
preserves device and graph connectivity for existing tensors where supported.
A conflicting explicit NumPy dtype fails. JAX float64 requests fail when x64 is
unavailable instead of silently becoming float32. Float16/float32 NumPy system
conversions can emit `StorageRangeWarning` on overflow or subnormal results.

Unit-first construction accepts supported floating backend scalars as well as
floating arrays. It rejects boolean, complex, nonnumerical, and integer
array/backend-scalar storage; use typed constructors to convert integer arrays
and lists. `unit(array)` works across backends; `array * unit` is guaranteed
only for NumPy.

Conversions use higher working precision where the backend permits, then round
into the requested storage. Display conversion likewise leaves stored dtype
unchanged. Lost input precision cannot be recovered; a conversion factor outside
the working range raises `ValueError`. Float storage preserves the scalar input
for display where possible. `display=False` omits the remembered input display,
allowing the default system/storage presentation.

!!! warning "Shared arrays retain shared ownership"

    Construction and same-storage-unit `.magnitude(unit)` may expose the very
    same array, not a copy. Mutating that array mutates the quantity's numbers.
    Copy with `q.copy()` or copy the input to separate ownership. `from_value`
    retains its exact input, including a NumPy array's read-only flag. It checks
    accepted raw storage and the system, but not the physical units of the data.

```python
from typing import assert_type

from quantype import Energy, Force, Length, u
from quantype.systems import Atomistic

length = Length[float](2, u.nm)
assert_type(length, Length[float])
force = Energy[float](3, u.eV) / length
assert_type(force, Force[float])
bound = length.to_system(Atomistic)
assert_type(bound, Length[float, Atomistic])
assert bound.value == 20.0
```

### from_value

`Kind.from_value(value, system)` requires a named quantity class, raw real
Python numbers or supported floating NumPy/JAX/Torch storage, and a bound
`UnitSystem` (not `NoSystem`). It rejects quantities, lists, boolean/complex
data, and nonfloating array/backend-scalar storage. It does not validate that
the numbers have the claimed physical units, coerce them, or copy them. Use a
typed constructor when input storage or units need conversion, and
[`from_magnitude`](#from_magnitude) for raw numbers in a unit without a system.

### from_magnitude

`Kind.from_magnitude(value, unit)` wraps numbers already in `unit` without a
unit system, and keeps them as they are:

```python
import numpy as np
import numpy.typing as npt

from quantype import Force, u

raw = np.ones((15, 3))
forces = Force.from_magnitude(raw, u.hartree_per_bohr)
assert forces.magnitude() is raw
assert forces.magnitude(u.hartree_per_bohr) is raw
assert repr(forces) == repr(Force[npt.NDArray[np.float64]](raw, u.hartree_per_bohr))
```

It accepts the same storage as `from_value`, and keeps a Python `float` or `int`
as it is. It doesn't check that the numbers are in `unit`. It rejects a unit of
another kind or a unit that would be stored in a different unit, such as °C
(stored in kelvin) or nm/Å (stored as plain numbers). Use a typed constructor
for those units.

### parse

`Kind.parse(data, *, units=())` reads a scalar string or quantity object.
See [serialization](serialization.md) for input formats, typed targets, custom
unit definitions, and validation errors.

## Conversion and numerical access

Signatures below use `V` for storage and `S` for the quantity's system:

### magnitude

`q.magnitude(unit=None) -> V` extracts plain numbers in the supplied or display
unit. A wrong-kind unit raises `ValueError`; a non-unit argument raises
`TypeError`. Rescaling may allocate; the same storage unit avoids conversion.

### to

`q.to(unit_or_system) -> Self` selects presentation, preserving kind, system,
and storage. A system selects its display unit only. A wrong-kind unit raises
`ValueError`; a non-unit, non-system argument raises `TypeError`.

### simplified

`q.simplified() -> Self` simplifies composed presentation without rescaling
stored numbers.

### to_system

`q.to_system(T)` preserves kind and storage type while converting stored
numbers into system `T`. It may allocate and is the explicit bridge between
systems.

### value

`q.value -> V` exposes raw stored numbers only in a bound `UnitSystem`.
`NoSystem` access raises `TypeError` and is rejected statically.

### apply

`q.apply(function: Callable[[V], V]) -> Self` transforms raw numbers while
keeping physical metadata. The caller must ensure unit-invariant meaning and
preserve the backend; the function receives no physical validation.

### map_storage

`q.map_storage(convert: Callable[[V], W])` calls `convert` once on the stored
numbers, not on the displayed magnitude. A `Length[V, S]` becomes a
`Length[W, S]`; the kind, system, storage unit and display unit are unchanged.
This works even when the quantity has no system or is displayed in an offset
unit such as °C.

The converter must preserve the physical meaning. It controls copying, dtype,
device and autograd; Quantype neither promises shared storage nor detaches the
result. Returning anything other than real floating storage (a Python float,
NumPy floating scalar, or floating NumPy, JAX or Torch array) raises
`TypeError`. Use
[`to_numpy()`](numerical-operations.md#quantity-methods-views-and-storage)
instead when you specifically need the quantity's float64 NumPy form.

!!! info "Presentation changes are not storage conversions"

    `.to(unit)` and `.to(System)` select a
    [display unit](../explanation/glossary.md#display-unit "The unit used for presentation and default magnitude extraction."),
    leaving raw numbers and the system unchanged. Use `.to_system(T)` to rescale
    storage for a different system; use `.magnitude(unit)` to extract plain
    numbers. The
    [system adoption rules](systems.md#system-selection-and-adoption) specify
    when arithmetic can do that conversion for an unbound operand.

### unit and system

`.unit` is the presentation unit. It is `None` for unnamed structural products
in a bound system, not for `Dimensionless`; their composed system units are
still shown. `.system` is the system class. Accessing shape/dtype and other
array properties requires appropriate numerical storage. Implicit array
conversion, including `np.asarray(q)`, raises: extract numbers explicitly.

```python
from quantype import Length, u
from quantype.systems import SI

length = Length[float](2, u.nm)
shown = length.to(u.angstrom)
assert shown == length
assert shown.magnitude() == 20.0
assert length.to_system(SI).value == 2e-9
```

## Algebra, comparison, and errors

Generated overloads determine named products, quotients, powers, and inverse
relations. For example, `Energy[float] / Length[float]` is `Force[float]`.
Same-kind addition retains the left display unit. Plain real values and arrays
scale a quantity without changing its dtype. Structural products remain typed
when no named relation exists.

Different nominal kinds cannot be added, even with matching dimensions.
`Kind.reinterpret(q)` preserves numerical meaning but explicitly renames the
kind, requiring equal dimensions. Two different bound systems cannot be
combined; `.to_system(T)` resolves that boundary. `NoSystem` adopts a bound
operand's system. These rules apply to all four supported type checkers and at
runtime.

Ordering returns backend booleans and requires compatible kinds/systems.
Equality is elementwise for arrays; different kinds or bound systems compare
unequal. In different units, equality holds when either converts exactly onto
the other, so a quantity equals its conversion into a system and back.
`Dimensionless` quantities compare with plain numbers; other kinds reject plain
numbers except integer zero with `==` / `!=` (not absolute temperatures).
`None` and other nonnumbers compare unequal. Quantities are unhashable and their
truth value raises: compare explicitly or use `q is not None`. Cache keys need
an appropriate hashable numerical representation in a named unit.

Absolute temperatures are affine points: subtraction returns a difference,
adding a difference returns a point, and point addition/sums are errors.
See [temperature calculations](../how-to/temperatures.md) and the
[physical model](../explanation/physical-model.md#temperatures-are-points).

## Arrays and static support

NumPy, JAX, and Torch arrays retain their backend through quantity arithmetic.
Use `quantype.numpy` for typed numerical calls. NumPy and Torch native dispatch
supports registered calls at runtime, but NumPy's stubs reject quantities; JAX
native `jax.numpy` does not dispatch quantities. Unsupported calls raise rather
than silently discard physical metadata. Array shape inference is not part of
the static contract.

The
[numerical dispatch contract](numerical-operations.md#runtime-dispatch-versus-static-support)
and [operation tables](numerical-operations.md#dispatch-and-physical-results)
define supported functions, result kinds, and view/copy behavior. See
[array tasks](../how-to/arrays.md) for indexing, scaling, formatting, `apply`,
and backend conversion; [type annotations](type-annotations.md) for runtime
annotation discovery. For persistence contracts, see
[serialization](serialization.md).
