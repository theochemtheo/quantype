from collections.abc import Callable, Iterable
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from quantype._internal._semantics import Kind, Semantic

@dataclass(frozen=True, init=False, repr=False, match_args=False)
class Unit[K]:
    name: str
    kind: str
    scale: float
    offset: float
    symbol: str
    semantic: Semantic
    _scale_identity: Fraction | float | None
    def __init__(
        self,
        name: str,
        kind: str | Semantic,
        scale: float = ...,
        offset: float = ...,
        symbol: str | None = ...,
    ) -> None: ...

def named_scale(
    kind: Semantic, identity: Fraction | float | None
) -> Unit[Any] | None: ...
def relative_unit[K](
    name: str, reference: Unit[K], scale: float, offset: float, symbol: str | None
) -> Unit[K]: ...
def scale_identity(unit: Unit[Any]) -> Fraction | float | None: ...
def product_identity(factors: Iterable[tuple[Unit[Any], float]]) -> Fraction | None: ...
def get_unit(name: str, *, kind: Semantic | None = ...) -> Unit[Any]: ...
def units_of(kind: Kind) -> tuple[Unit[Any], ...]: ...
def known_kinds() -> tuple[Kind, ...]: ...

_UNIT_LOOKUPS: dict[Kind, Callable[[str], Unit[Any]]]
_CATALOGUE_UNITS: dict[Kind, tuple[Unit[Any], ...]]
