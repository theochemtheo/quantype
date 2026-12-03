"""Unit lookup by name at decoding boundaries, without mutating the catalogue."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from quantype._internal._semantics import CATALOGUES, Kind
from quantype._internal._storage_units import parsed
from quantype._internal._systems import (
    BUILTIN_SYSTEMS,
    AnySystem,
    NoSystem,
    UnitSystem,
)
from quantype._internal._unit import Unit, get_unit, known_kinds, units_of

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
    definitions = _definitions(units, kind)
    named = [unit for (key, _), unit in definitions.items() if key == name]
    # Different kinds may share an identifier: prefer the requested kind.
    for unit in named:
        if unit.semantic is kind:
            return unit
    if kind is not None and (found := _system_unit(name, kind, system)) is not None:
        return found
    if named:
        return named[0]
    try:
        return get_unit(name, kind=kind)
    except ValueError:
        if kind is None:
            raise
        return _by_symbol(name, kind, [*definitions.values(), *_system_units(system)])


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
    kind: Kind,
    units: Iterable[Unit[Any]] = (),
    system: type[AnySystem] = NoSystem,
) -> Unit[Any]:
    """The unit of ``kind`` that ``name`` names: an identifier, else a symbol.

    A name of another kind loses to a symbol of this one, and is otherwise an
    error that names both kinds.
    """
    definitions = tuple(units)
    try:
        unit = resolve_unit(name, definitions, kind=kind, system=system)
    except ValueError:
        try:
            composed = parsed(
                name, kind, lambda leaf: _leaf(leaf, kind, definitions, system)
            )
        except ValueError as error:
            raise error from None
        if composed is None:
            raise
        return composed
    if unit.semantic is kind:
        return unit
    try:
        return _by_symbol(name, kind, [*definitions, *_system_units(system)])
    except ValueError:
        raise ValueError(
            f"Expected {kind}; received {unit.kind} (unit {name!r})"
        ) from None


def _leaf(
    name: str, kind: Kind, units: Iterable[Unit[Any]], system: type[AnySystem]
) -> Unit[Any]:
    """A unit of any kind in a composed symbol: a name or alias, else a symbol."""
    definitions = tuple(units)
    try:
        return resolve_unit(name, definitions, kind=kind, system=system)
    except ValueError:
        pass
    found = list(
        dict.fromkeys(
            unit
            for unit in (
                *definitions,
                *_system_units(system),
                *(
                    unit
                    for leaf_kind in CATALOGUES[kind.catalogue].values()
                    for unit in units_of(leaf_kind)
                ),
            )
            if unit.symbol == name
        )
    )
    if len(found) != 1:
        raise ValueError(f"Unknown or ambiguous unit {name!r}")
    return found[0]


def _system_units(system: type[AnySystem]) -> list[Unit[Any]]:
    if not issubclass(system, UnitSystem):
        return []
    return [*system.units, *(system.unit_for(kind) for kind in known_kinds())]


def _by_symbol(name: str, kind: Kind, extra: Iterable[Unit[Any]]) -> Unit[Any]:
    """A unit of ``kind`` whose display symbol is ``name``, so printed values parse."""
    candidates = list(
        dict.fromkeys(
            unit for unit in (*extra, *units_of(kind)) if unit.semantic is kind
        )
    )
    found = [unit for unit in candidates if unit.symbol == name]
    if len(found) > 1:
        names = ", ".join(unit.name for unit in found)
        raise ValueError(f"Unit symbol {name!r} is ambiguous; use one of {names}")
    if not found:
        known = ", ".join(unit.name for unit in candidates)
        raise ValueError(
            f"Unknown unit {name!r} for {kind}"
            + (f"; use one of {known}" if known else "")
        )
    return found[0]


def _definitions(
    units: Iterable[Unit[Any]], kind: Kind | None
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
