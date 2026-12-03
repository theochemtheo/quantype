"""Unit lookup by name at decoding boundaries, without mutating the catalogue."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from quantype._internal._semantics import CATALOGUES, Kind, dimensionless_kind
from quantype._internal._storage_units import has_operators, parsed, recast
from quantype._internal._systems import (
    BUILTIN_SYSTEMS,
    AnySystem,
    NoSystem,
    UnitSystem,
)
from quantype._internal._unit import (
    Unit,
    get_unit,
    known_kinds,
    scale_identity,
    units_of,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

    from quantype._internal._semantics import Semantic


def resolve_unit(
    name: str,
    units: Iterable[Unit[Any]] = (),
    *,
    kind: Kind | None = None,
    system: type[AnySystem] = NoSystem,
) -> Unit[Any]:
    """Resolve explicit definitions without mutating the builtin catalogue.

    The target system's own units (custom bases and derived identifiers such as
    ``gromacs:Force``) are found automatically after explicit definitions, as are
    a built-in system's derived units in any target, such as ``si:SurfaceTension``
    for an application kind.
    """
    if kind is not None:
        return unit_of_kind(name, kind, units, system)
    return _by_name(name, _definitions(units, kind).values(), kind, system)


def _by_name(
    name: str,
    units: Iterable[Unit[Any]],
    kind: Semantic | None,
    system: type[AnySystem],
) -> Unit[Any]:
    named = [unit for unit in units if unit.name == name]
    # Different kinds may share an identifier: prefer the requested kind.
    for unit in named:
        if unit.semantic is kind:
            return unit
    if kind is not None and (found := _system_unit(name, kind, system)) is not None:
        return found
    if named:
        return named[0]
    return get_unit(name, kind=kind)


def _system_unit(
    name: str, kind: Semantic, system: type[AnySystem]
) -> Unit[Any] | None:
    """The unit of ``kind`` named ``name`` in the target or a built-in system."""
    if issubclass(system, UnitSystem):
        for unit in (system.unit_for(kind), *system.units):
            if unit.name == name and unit.semantic is kind:
                return unit
    if not isinstance(kind, Kind):
        return None
    # A quantity without a system can display in a built-in system's unit, and
    # nothing records which system to look in when it is read back.
    for builtin in BUILTIN_SYSTEMS:
        unit = builtin.unit_for(kind)
        if unit.name == name:
            return unit
    return None


def unit_of_kind(
    name: str,
    kind: Semantic,
    units: Iterable[Unit[Any]] = (),
    system: type[AnySystem] = NoSystem,
) -> Unit[Any]:
    """The unit of ``kind`` that ``name`` names: an identifier, else a symbol.

    A name of another kind loses to a symbol of this one, and is otherwise an
    error that names both kinds.
    """
    definitions = _definitions(units, kind).values()
    try:
        unit = _by_name(name, definitions, kind, system)
    except ValueError:
        unit = None
    # A parenthesized leaf is the identifier of a recast. Its grouping is
    # syntax, not part of a candidate's display symbol.
    if not (name.startswith("(") and name.endswith(")")):
        if unit is not None and unit.semantic is kind:
            return unit
        try:
            return _by_symbol(name, kind, [*definitions, *_system_units(system)])
        except _UnknownSymbolError:
            if unit is not None:
                raise ValueError(
                    f"Expected {kind}; received {unit.kind} (unit {name!r})"
                ) from None
            if not has_operators(name):
                raise
    extra = (
        (*definitions, *system.units) if issubclass(system, UnitSystem) else definitions
    )
    if unit is not None and unit.semantic is kind:
        return _parenthesized_name(unit, kind, extra)
    return parsed(name, kind, lambda leaf: _leaf(leaf, kind, extra))


def _parenthesized_name(
    unit: Unit[Any], kind: Semantic, extra: Iterable[Unit[Any]]
) -> Unit[Any]:
    # A literal name and a recast can have the same wire spelling. Unlike a
    # display symbol, neither identifier can take precedence over the other.
    inner = unit.name[1:-1]
    if (
        isinstance(kind, Kind)
        and (leaf := _named_leaf(inner, kind, extra)) is not None
        and leaf.name == inner
        and leaf.semantic.dimensions == kind.dimensions
    ):
        other = recast(kind, leaf)
        if other.name == unit.name and other != unit:
            raise ValueError(f"Ambiguous unit identifier {unit.name!r}")
    return unit


def _leaf(name: str, kind: Semantic, extra: Iterable[Unit[Any]]) -> Unit[Any] | None:
    """Resolve a factor in the result's catalogue, not as the result's kind."""
    if not isinstance(kind, Kind):
        kind = dimensionless_kind(kind)
    return _named_leaf(name, kind, extra) or _symbolic_leaf(
        name, CATALOGUES[kind.catalogue].values(), extra
    )


def _named_leaf(name: str, kind: Kind, extra: Iterable[Unit[Any]]) -> Unit[Any] | None:
    named = {unit for unit in extra if unit.name == name}
    catalogue = CATALOGUES[kind.catalogue]
    prefix, _, suffix = name.rpartition(":")
    if (
        prefix
        and (source := catalogue.get(suffix)) is not None
        and (unit := _system_unit(name, source, NoSystem)) is not None
    ):
        named.add(unit)
    if len(named) > 1:
        raise ValueError(f"Ambiguous unit identifier {name!r} in a composition")
    if named:
        return named.pop()
    try:
        return get_unit(name, kind=kind)
    except ValueError:
        return None


def _symbolic_leaf(
    name: str, kinds: Iterable[Kind], extra: Iterable[Unit[Any]]
) -> Unit[Any] | None:
    catalogue = [
        unit for kind in kinds for unit in units_of(kind) if unit.symbol == name
    ]
    custom = {unit for unit in extra if unit.symbol == name and unit not in catalogue}
    if custom:
        if not catalogue and len(custom) == 1:
            return custom.pop()
    elif catalogue:
        first = catalogue[0]
        # A factor contributes dimensions and conversion, not a nominal kind.
        # Preserve catalogue order when several kinds spell that factor alike.
        identity = scale_identity(first)
        if len(catalogue) == 1 or (
            identity is not None
            and all(
                unit.semantic.dimensions == first.semantic.dimensions
                and unit.scale == first.scale
                and unit.offset == first.offset
                and scale_identity(unit) == identity
                for unit in catalogue
            )
        ):
            return first
    else:
        return None
    raise ValueError(f"Ambiguous unit symbol {name!r} in a composition")


def _system_units(system: type[AnySystem]) -> list[Unit[Any]]:
    if not issubclass(system, UnitSystem):
        return []
    return [*system.units, *(system.unit_for(kind) for kind in known_kinds())]


class _UnknownSymbolError(ValueError):
    """No whole symbol matched; the text may still be a composition."""


def _by_symbol(name: str, kind: Semantic, extra: Iterable[Unit[Any]]) -> Unit[Any]:
    """A unit of ``kind`` whose display symbol is ``name``, so printed values parse."""
    available = units_of(kind) if isinstance(kind, Kind) else ()
    candidates = list(
        dict.fromkeys(unit for unit in (*extra, *available) if unit.semantic == kind)
    )
    found = [unit for unit in candidates if unit.symbol == name]
    if len(found) > 1:
        names = ", ".join(unit.name for unit in found)
        raise ValueError(f"Unit symbol {name!r} is ambiguous; use one of {names}")
    if not found:
        known = ", ".join(unit.name for unit in candidates)
        raise _UnknownSymbolError(
            f"Unknown unit {name!r} for {kind}"
            + (f"; use one of {known}" if known else "")
        )
    return found[0]


def _definitions(
    units: Iterable[Unit[Any]], kind: Semantic | None
) -> dict[tuple[str, Semantic], Unit[Any]]:
    definitions: dict[tuple[str, Semantic], Unit[Any]] = {}
    for unit in units:
        if (unit.name, unit.semantic) in definitions:
            raise ValueError(f"Duplicate unit definition {unit.name!r}")
        try:
            builtin = get_unit(unit.name, kind=kind)
        except ValueError:
            builtin = None
        if builtin is not None and builtin is not unit:
            raise ValueError(f"Custom unit shadows builtin {unit.name!r}")
        definitions[unit.name, unit.semantic] = unit
    return definitions
