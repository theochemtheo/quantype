"""Explicit storage conversion. Optional backends are imported only on request."""

from __future__ import annotations

import numbers
import warnings
from typing import TYPE_CHECKING, Any, TypeAliasType, cast, get_args, get_origin

if TYPE_CHECKING:
    from collections.abc import Iterable

# Backend APIs and NumPy's runtime dtype generics form a dynamic boundary.
# ruff: noqa: ANN401, PLC0415


# float16 and float32: narrow enough that ordinary conversions can leave range.
_NARROW_ITEMSIZE = 4


class StorageRangeWarning(RuntimeWarning):
    """Converted values overflowed, or lost precision as subnormals, in storage."""


def warn_if_out_of_range(working: Any, stored: Any, scale: float = 1.0) -> None:
    """Check narrow NumPy storage on the host; traced backends are not checked."""
    import numpy as np

    dtype = getattr(stored, "dtype", None)
    if (
        not isinstance(dtype, np.dtype)
        or dtype.kind != "f"
        or dtype.itemsize > _NARROW_ITEMSIZE  # pyright: ignore[reportUnknownMemberType]
    ):
        return
    exact = np.asarray(working, dtype=np.float64)
    if scale != 1.0:
        exact = exact * scale
    narrow = np.asarray(stored)
    tiny = float(np.finfo(cast("Any", dtype)).tiny)
    with np.errstate(all="ignore"):
        overflow = bool((np.isfinite(exact) & ~np.isfinite(narrow)).any())
        underflow = bool(((exact != 0) & (np.abs(narrow) < tiny)).any())
    if overflow or underflow:
        problem = "overflow" if overflow else "become subnormal or zero"
        warnings.warn(
            f"Converted values {problem} in {dtype.name} storage; use a wider "
            "dtype or another unit system (see UnitSystem.check_range)",
            StorageRangeWarning,
            stacklevel=4,
        )


def reject_booleans(value: Any) -> None:
    """Reject observable booleans before numerical coercion erases their types."""
    if (
        isinstance(value, bool)
        or getattr(getattr(value, "dtype", None), "kind", None) == "b"
    ):
        raise ValueError("Quantity magnitudes must be real numbers, not booleans")
    if isinstance(value, (list, tuple)):
        for item in cast("Iterable[Any]", value):
            reject_booleans(item)


def is_floating(value: Any) -> bool:
    """Whether array or NumPy scalar storage has a real floating dtype."""
    module = type(value).__module__
    if module.startswith("torch"):
        return bool(value.is_floating_point())
    if module.startswith(("jax", "jaxlib")):
        import jax.numpy as jnp

        return jnp.issubdtype(value.dtype, jnp.floating)
    return bool(value.dtype.kind == "f")


def is_float64_array(value: Any) -> bool:
    """Whether storage is a NumPy array with float64 dtype, not a scalar."""
    import numpy as np

    # Narrowing Any to ndarray leaves its dtype Unknown in strict Pyright.
    array_type: type[Any] = np.ndarray
    return isinstance(value, array_type) and bool(value.dtype == np.float64)


def validate_floating_storage(value: Any) -> None:
    """Inspect existing storage without converting, detaching, or moving it."""
    if not is_floating(value):
        raise ValueError(
            "Unit-first construction requires a real floating dtype; "
            "use a typed quantity constructor to convert integer magnitudes"
        )


def real_operand(value: Any) -> Any | None:
    """A real number or numerical array that may scale a quantity, else None.

    Python and NumPy scalars, and real NumPy, JAX (including traced) and Torch
    arrays qualify; booleans, complex numbers and other objects do not.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return value
    module = type(value).__module__
    if module.startswith(("numpy", "torch", "jax", "jaxlib")):
        return value if _real_numerical(value, module) else None
    # Fraction and other registered reals.
    return float(value) if isinstance(value, numbers.Real) else None


def _real_numerical(value: Any, module: str) -> bool:
    if module.startswith("numpy"):
        import numpy as np

        if not isinstance(value, (np.ndarray, np.generic)):
            return False
        return str(cast("Any", value).dtype.kind) in "iuf"
    if module.startswith("torch"):
        import torch

        return isinstance(value, torch.Tensor) and not (
            value.is_complex() or value.dtype == torch.bool
        )
    import jax.numpy as jnp

    return isinstance(value, jnp.ndarray) and (
        jnp.issubdtype(value.dtype, jnp.floating)
        or jnp.issubdtype(value.dtype, jnp.integer)
    )


def keep_storage(raw: Any, result: Any) -> Any:
    """Scaling keeps the quantity's storage type and dtype, as conversion does.

    A scalar quantity scaled by an array becomes an array of that result.
    """
    if type(raw) is float:
        if type(result).__module__.startswith("numpy"):
            import numpy as np

            if isinstance(result, np.generic):
                result = float(cast("Any", result))
        return result
    dtype = getattr(raw, "dtype", None)
    if dtype is None or getattr(result, "dtype", dtype) == dtype:
        return result
    return _as_dtype(raw, result, dtype)


def _as_dtype(raw: Any, result: Any, dtype: Any) -> Any:
    module = type(raw).__module__
    if module.startswith("torch"):
        return result.to(dtype)
    if not module.startswith("numpy"):
        return result.astype(dtype)
    import numpy as np

    if not isinstance(raw, np.generic):
        return np.asarray(result).astype(dtype, copy=False)
    scalar_type: Any = cast("Any", raw).dtype.type
    return scalar_type(result) if isinstance(result, np.generic) else result


def storage_origin(storage: Any) -> Any:
    origin = get_origin(storage) or storage
    while isinstance(origin, TypeAliasType):
        origin = get_origin(origin.__value__) or origin.__value__
    return origin


def _numpy(value: Any, storage: Any, dtype: Any, scale: float, offset: float) -> Any:
    import numpy as np

    array = np.asarray(value)
    if array.dtype.kind not in "iuf":
        raise ValueError("Quantity magnitudes must be real numbers")
    origin = storage_origin(storage)
    if origin is not np.ndarray:
        if dtype is not None:
            raise TypeError("Scalar dtype is already specified by the storage type")
        if array.ndim != 0:
            raise ValueError("Expected scalar storage, received an array")
        working = _numpy_units(array, origin, scale, offset)
        scalar_result = origin(working)
        warn_if_out_of_range(working, scalar_result)
        return scalar_result
    arguments = get_args(storage)
    scalar = arguments[-1] if arguments else np.float64
    if get_origin(scalar) is np.dtype:
        scalar = get_args(scalar)[0]
    if scalar is Any:
        scalar = np.float64
    if np.dtype(scalar).kind != "f":
        raise ValueError("Quantity storage must use a real floating dtype")
    if dtype is not None and np.dtype(dtype) != np.dtype(scalar):
        raise ValueError("dtype conflicts with the NumPy storage annotation")
    working = _numpy_units(array, scalar, scale, offset)
    result = np.asarray(working, dtype=scalar)
    warn_if_out_of_range(working, result)
    return result


def _numpy_units(value: Any, dtype: Any, scale: float, offset: float) -> Any:
    import numpy as np

    if scale == 1 and offset == 0:
        return value
    raw = np.asarray(value, dtype=np.result_type(value.dtype, dtype, np.float64))
    return unit_conversion(raw, scale, offset)


def _torch(value: Any, dtype: Any, scale: float, offset: float) -> Any:
    import numpy as np
    import torch

    if isinstance(value, torch.Tensor):
        invalid = value.is_complex() or value.dtype == torch.bool
    else:
        invalid = np.asarray(value).dtype.kind not in "iuf"
    if invalid:
        raise ValueError("Quantity magnitudes must be real numbers")
    if dtype is not None and not torch.empty((), dtype=dtype).is_floating_point():
        raise ValueError("Quantity storage must use a real floating dtype")
    if scale == 1 and offset == 0:
        tensor = torch.as_tensor(value, dtype=dtype)
        if not tensor.is_floating_point():
            tensor = tensor.to(torch.get_default_dtype())
        return tensor
    # Host inputs must not round to the target dtype before unit conversion.
    tensor = (
        value
        if isinstance(value, torch.Tensor)
        else torch.as_tensor(value, dtype=torch.float64)
    )
    inferred = torch.as_tensor(value)
    target_dtype = dtype or (
        inferred.dtype if inferred.is_floating_point() else torch.get_default_dtype()
    )
    work_dtype = torch.float32 if tensor.device.type == "mps" else torch.float64
    tensor = tensor.to(work_dtype)
    return unit_conversion(tensor, scale, offset).to(target_dtype)


def _jax(value: Any, dtype: Any, scale: float, offset: float) -> Any:
    import jax
    import jax.numpy as jnp
    import numpy as np

    # Inspect dtype without transferring existing backend arrays to the host.
    source_dtype = getattr(value, "dtype", None)
    if source_dtype is None:
        source_dtype = np.asarray(value).dtype
    if not (
        jnp.issubdtype(source_dtype, jnp.floating)
        or jnp.issubdtype(source_dtype, jnp.integer)
    ):
        raise ValueError("Quantity magnitudes must be real numbers")
    if dtype is not None and not jnp.issubdtype(dtype, jnp.floating):
        raise ValueError("Quantity storage must use a real floating dtype")
    target_dtype = dtype
    if target_dtype is None:
        target_dtype = (
            jax.dtypes.canonicalize_dtype(source_dtype)
            if jnp.issubdtype(source_dtype, jnp.floating)
            else jnp.float32
        )
    if dtype is not None and np.dtype(jax.dtypes.canonicalize_dtype(dtype)) != np.dtype(
        dtype
    ):
        raise ValueError("Requested JAX dtype is unavailable; check jax_enable_x64")
    # Integer inputs go straight to floating storage, never through int32.
    if scale == 1 and offset == 0:
        return cast("Any", jnp).asarray(value, dtype=target_dtype)
    work_dtype = jnp.float64 if jax.config.x64_enabled else jnp.float32
    array = cast("Any", jnp).asarray(value, dtype=work_dtype)
    return unit_conversion(array, scale, offset).astype(target_dtype)


def convert(
    value: Any,
    storage: Any,
    *,
    dtype: Any = None,
    scale: float = 1.0,
    offset: float = 0.0,
) -> Any:
    """Validate, convert units in working precision, then cast to target storage."""
    import numpy as np

    reject_booleans(value)
    origin = storage_origin(storage)
    if origin in (float, np.ndarray) or (
        isinstance(origin, type) and issubclass(origin, np.floating)
    ):
        return _numpy(value, storage, dtype, scale, offset)
    module = getattr(cast("Any", origin), "__module__", "")
    if module.startswith("torch"):
        return _torch(value, dtype, scale, offset)
    if module.startswith(("jax", "jaxlib")):
        return _jax(value, dtype, scale, offset)
    raise TypeError(f"Unsupported quantity storage {storage!r}")


def unit_conversion(
    value: Any, scale: float, offset: float, *, inverse: bool = False
) -> Any:
    """Apply an affine conversion in working precision, retaining floating storage.

    Existing low-precision input rounding is irreversible. Working precision
    avoids additional overflow/underflow from casting the conversion factors.
    Backend casts stay on device and retain tracers and differentiation graphs.
    """
    if scale == 1 and offset == 0:
        return value
    if not hasattr(value, "dtype"):
        return _affine(value, scale, offset, None, inverse=inverse)
    module = type(value).__module__
    if module.startswith("torch"):
        import torch

        dtype = torch.float32 if value.device.type == "mps" else torch.float64
        raw = _affine(
            value.to(dtype), scale, offset, torch.finfo(dtype), inverse=inverse
        )
        return raw.to(
            value.dtype if value.is_floating_point() else torch.get_default_dtype()
        )
    if module.startswith(("jax", "jaxlib")):
        return _jax_affine(value, scale, offset, inverse=inverse)

    import numpy as np

    if isinstance(value, (np.ndarray, np.generic)):
        source_dtype = cast("Any", value).dtype
        work_dtype = np.result_type(source_dtype, np.float64)
        raw = _affine(
            np.asanyarray(value, dtype=work_dtype),
            scale,
            offset,
            np.finfo(work_dtype),
            inverse=inverse,
        )
        target = source_dtype if source_dtype.kind == "f" else work_dtype
        return (
            np.asanyarray(raw, dtype=target)
            if isinstance(value, np.ndarray)
            else target.type(raw)
        )
    return _affine(value, scale, offset, None, inverse=inverse)


def _affine(raw: Any, scale: float, offset: float, limit: Any, *, inverse: bool) -> Any:
    if limit is not None:
        # Compare Python scalars: NumPy weak-scalar comparisons can themselves
        # overflow by narrowing a large Python factor to a float32 finfo value.
        maximum = float(limit.max)
        minimum = float(limit.tiny * limit.eps)
        if (
            float(scale) > maximum
            or float(scale) < minimum
            or abs(float(offset)) > maximum
            or (offset != 0 and abs(float(offset)) < minimum)
        ):
            raise ValueError(
                "Unit conversion factors exceed available working precision"
            )
    if inverse:
        if offset != 0:
            raw = raw - offset
        if scale != 1:
            raw = raw / scale
    else:
        if scale != 1:
            raw = raw * scale
        if offset != 0:
            raw = raw + offset
    return raw


def scale_ratio(source: float, target: float) -> tuple[float, bool]:
    """Return a factor of at least one and whether to divide by it."""
    # NumPy scalar arithmetic can narrow even a Python float to float16.
    source, target = float(source), float(target)
    if source == target:
        return 1.0, False
    if source > target:
        return source / target, False
    return target / source, True


def rescale(value: Any, source: float, target: float) -> Any:
    """Numbers in a unit of scale ``source`` as numbers in one of scale ``target``.

    The factor is a ratio of at least 1, multiplied or divided by, so an exact
    ratio such as 10 stays exact both ways: 0.7 nm is 7.0 Å, not 6.999999999999999.
    """
    factor, inverse = scale_ratio(source, target)
    return unit_conversion(value, factor, 0.0, inverse=inverse)


def _jax_affine(value: Any, scale: float, offset: float, *, inverse: bool) -> Any:
    import jax
    import jax.numpy as jnp

    dtype = jnp.float64 if jax.config.x64_enabled else jnp.float32
    limit = cast("Any", jnp).finfo(dtype)
    # Explicit casts strengthen weak operands. Weak floats and integers promote
    # to the available floating precision through arithmetic with Python floats.
    if value.weak_type or not jnp.issubdtype(value.dtype, jnp.floating):
        return _affine(value, float(scale), float(offset), limit, inverse=inverse)
    work = value if value.dtype == dtype else value.astype(dtype)
    raw = _affine(work, float(scale), float(offset), limit, inverse=inverse)
    return raw if raw.dtype == value.dtype else raw.astype(value.dtype)


def host_array(value: Any) -> Any:
    """Serialization only: intentionally detach and transfer to host."""
    import numpy as np

    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    array = np.asarray(value)
    if array.dtype.kind not in "fiu":
        raise ValueError(f"Unsupported wire dtype {array.dtype}")
    return array


def backend_name(value: object) -> str:
    module = type(value).__module__
    if module.startswith("torch"):
        return "torch"
    if module.startswith(("jax", "jaxlib")):
        return "jax"
    if module.startswith("numpy"):
        return "numpy"
    return "python"
