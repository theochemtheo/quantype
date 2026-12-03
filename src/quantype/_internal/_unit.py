"""Immutable conversion definitions and explicit catalogue lookup."""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from typing import TYPE_CHECKING, Any, ClassVar, NoReturn, cast, override

from quantype._internal._semantics import KINDS, Kind, Semantic

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from quantype.core import Quantity

# Numerical dispatch is intentionally dynamic; importing core is deferred to
# construction to keep unit definitions independent of quantity implementation.
# ruff: noqa: ANN401, PLC0415
# pyright: reportPrivateUsage=false


@dataclass(frozen=True, init=False, repr=False, match_args=False)
class Unit[K]:
    name: str
    kind: str
    semantic: Semantic
    scale: float
    offset: float
    symbol: str
    # Definition before binary64 rounding. None means it involves an
    # approximation (e.g. pi), not a measured tolerance on the public scale.
    _scale_identity: Fraction | float | None
    __array_priority__: ClassVar[int] = 10000

    def __init__(
        self,
        name: str,
        kind: str | Semantic,
        scale: float = 1.0,
        offset: float = 0.0,
        symbol: str | None = None,
    ) -> None:
        if not name.strip():
            raise ValueError("Unit identifier must not be empty")
        if (
            isinstance(scale, bool)
            or not math.isfinite(scale)
            or scale <= 0
            or not math.isfinite(offset)
        ):
            raise ValueError(
                "Unit scale must be finite and positive; offset must be finite"
            )
        semantic = KINDS[kind] if isinstance(kind, str) else kind
        if offset and not (isinstance(semantic, Kind) and semantic.affine):
            raise ValueError("Only absolute-temperature units may have an offset")
        for attribute, value in (
            ("name", name),
            ("kind", str(semantic)),
            ("semantic", semantic),
            ("scale", scale),
            (
                "_scale_identity",
                scale if isinstance(scale, (int, Fraction)) else float(scale),
            ),
            ("offset", offset),
            ("symbol", symbol if symbol is not None else name),
        ):
            object.__setattr__(self, attribute, value)

    @override
    def __hash__(self) -> int:
        # Units key the caches every product consults; hash each once.
        cached = self.__dict__.get("_hash")
        if isinstance(cached, int):
            return cached
        fields = (self.name, self.semantic, self.scale, self.offset, self.symbol)
        computed = hash(fields)
        object.__setattr__(self, "_hash", computed)
        return computed

    @override
    def __getstate__(self) -> dict[str, Any]:
        # String hashes vary between processes, so the cached hash stays behind.
        return {key: value for key, value in self.__dict__.items() if key != "_hash"}

    def __call__[V](self, value: V) -> Quantity[K, V, Any]:
        """Unit-first construction without a system: stored and shown in this unit.

        Units with an offset (°C) store kelvin.
        """
        from quantype._internal._storage import unit_conversion
        from quantype._internal._storage_units import reference_unit
        from quantype._internal._systems import NoSystem
        from quantype.core import _wrap

        raw: Any = value
        echo: float | None = None
        if isinstance(raw, bool):
            raise TypeError("Boolean values are not physical magnitudes")
        # NumPy float64 is also a Python float: inspect numerical storage first.
        if hasattr(raw, "shape") and hasattr(raw, "dtype"):
            from quantype._internal._storage import validate_floating_storage

            validate_floating_storage(raw)
        elif isinstance(raw, (int, float)):
            raw = echo = float(raw)
        elif isinstance(raw, Unit):
            raise TypeError(_UNIT_ARITHMETIC)
        else:
            raise TypeError(
                "Use a real scalar or numerical array as a magnitude; "
                "for lists, use a typed quantity constructor or numpy.asarray "
                "with a floating dtype first"
            )
        storage: Any = self
        if self.offset:
            raw = unit_conversion(raw, self.scale, self.offset)
            storage = reference_unit(self.semantic)
        return cast(
            "Quantity[K, V, Any]",
            _wrap(
                self.semantic,
                raw,
                NoSystem,
                display=cast("Any", self),
                echo=echo,
                storage=storage,
            ),
        )

    def __mul__(self, value: Any) -> Quantity[K, Any, Any]:
        return self(value)

    def __rmul__(self, value: Any) -> Quantity[K, Any, Any]:
        return self(value)

    def __truediv__(self, other: object) -> NoReturn:
        raise TypeError(_UNIT_ARITHMETIC)

    def __rtruediv__(self, other: object) -> NoReturn:
        raise TypeError(_UNIT_ARITHMETIC)

    def __pow__(self, exponent: object) -> NoReturn:
        raise TypeError(_UNIT_ARITHMETIC)

    def __array_ufunc__(
        self, ufunc: Any, method: str, *inputs: Any, **kwargs: Any
    ) -> Any:
        if ufunc.__name__ == "multiply" and method == "__call__" and not kwargs:
            other = inputs[1] if inputs[0] is self else inputs[0]
            return self(other)
        return NotImplemented

    @override
    def __repr__(self) -> str:
        return self.symbol


def scale_identity(unit: Unit[Any]) -> Fraction | float | None:
    """Definition for scale matching; unlike ``Unit.scale`` it may be unknown."""
    return unit._scale_identity  # noqa: SLF001 -- internal unit metadata


_MAX_IDENTITY_POWER = 16
_MAX_IDENTITY_BITS = 4096


def _times_power(left: Fraction, base: Fraction, power: int) -> Fraction | None:
    # Aliasing a composed unit can make it a leaf again. Bound both integers
    # before raising or multiplying, not just the exponent at this level.
    left_bits = max(left.numerator.bit_length(), left.denominator.bit_length())
    base_bits = max(base.numerator.bit_length(), base.denominator.bit_length())
    if left_bits + abs(power) * base_bits > _MAX_IDENTITY_BITS:
        return None
    return left * base**power


def product_identity(factors: Iterable[tuple[Unit[Any], float]]) -> Fraction | None:
    """Prove scale identity only for small integer powers of known definitions."""
    result = Fraction(1)
    for leaf, exponent in factors:
        identity = scale_identity(leaf)
        # Public powers and parsed wire exponents are unbounded. Beyond the
        # catalogue's needs, keep the composed unit rather than build huge ints.
        if (
            identity is None
            or abs(exponent) > _MAX_IDENTITY_POWER
            or not float(exponent).is_integer()
        ):
            return None
        bounded = _times_power(result, Fraction(identity), int(exponent))
        if bounded is None:
            return None
        result = bounded
    return result


def named_scale(kind: Semantic, identity: Fraction | float | None) -> Unit[Any] | None:
    """A catalogue unit of exactly this scale, preferring the canonical unit."""
    if not isinstance(kind, Kind) or identity is None:
        return None
    first = None
    for unit in units_of(kind):
        if not unit.offset and scale_identity(unit) == identity:
            if unit.name == kind.canonical_unit:
                return unit
            if first is None:
                first = unit
    return first


def relative_unit[K](
    name: str, reference: Unit[K], scale: float, offset: float, symbol: str | None
) -> Unit[K]:
    unit: Unit[K] = Unit(
        name,
        reference.semantic,
        reference.scale * scale,
        reference.scale * offset + reference.offset,
        symbol,
    )
    base = scale_identity(reference)
    identity = (
        None
        if base is None
        else _times_power(Fraction(base), Fraction(float(scale)), 1)
    )
    # define_unit's numeric scale is a product of binary64 values. Do not
    # claim an identity if that product and the rounded definition disagree.
    if identity is not None:
        try:
            if float(identity) != unit.scale:
                identity = None
        except OverflowError:
            identity = None
    object.__setattr__(unit, "_scale_identity", identity)
    return unit


_UNIT_ARITHMETIC = (
    "Units only scale magnitudes; combine quantities instead, as in "
    "(1.0 * u.eV) / (1.0 * u.angstrom), or name a composed unit, as in "
    "Force.unit_named('eV/Å')"
)
_UNIT_LOOKUPS: dict[Kind, Callable[[str], Unit[Any]]] = {}
# Units of kinds from explicitly imported generated catalogues, in catalogue order.
_CATALOGUE_UNITS: dict[Kind, tuple[Unit[Any], ...]] = {}


_BUILTIN: dict[None, dict[str, Unit[Any]]] = {}


def _builtin_units() -> dict[str, Unit[Any]]:
    units = _BUILTIN.get(None)
    return units if units is not None else _build_builtin_units()


def _build_builtin_units() -> dict[str, Unit[Any]]:
    from quantype import codata
    from quantype._internal._registry import definitions

    units: dict[str, Unit[Any]] = {}
    for name, spec in definitions(codata.values()).items():
        unit: Unit[Any] = Unit(
            name, spec.kind, float(spec.scale), float(spec.offset), spec.symbol
        )
        identity = None if isinstance(spec.scale, float) else spec.scale
        object.__setattr__(unit, "_scale_identity", identity)
        for identifier in (name, *spec.aliases):
            units[identifier] = unit
    # Publish only the completed map. Building under a lock could deadlock
    # if a finalizer triggered by an allocation looks up a unit.
    return _BUILTIN.setdefault(None, units)


def get_unit(name: str, *, kind: Semantic | None = None) -> Unit[Any]:
    if isinstance(kind, Kind) and kind in _UNIT_LOOKUPS:
        return _UNIT_LOOKUPS[kind](name)
    try:
        return _builtin_units()[name]
    except KeyError as exc:
        raise ValueError(f"Unknown unit {name!r}") from exc


@cache
def _builtin_kind_units() -> dict[Kind, tuple[Unit[Any], ...]]:
    grouped: dict[Kind, list[Unit[Any]]] = {}
    for unit in dict.fromkeys(_builtin_units().values()):
        grouped.setdefault(cast("Kind", unit.semantic), []).append(unit)
    return {kind: tuple(units) for kind, units in grouped.items()}


def units_of(kind: Kind) -> tuple[Unit[Any], ...]:
    """Every named catalogue unit of a kind, in catalogue order."""
    if kind in _CATALOGUE_UNITS:
        return _CATALOGUE_UNITS[kind]
    return _builtin_kind_units().get(kind, ())


def known_kinds() -> tuple[Kind, ...]:
    """Built-in kinds, then kinds of generated catalogues imported so far."""
    builtin = tuple(KINDS.values())
    # An application catalogue imported in another thread adds kinds; copy()
    # holds the dict's lock, where iterating it directly could see it resize.
    imported = _CATALOGUE_UNITS.copy()
    return builtin + tuple(kind for kind in imported if kind not in builtin)
