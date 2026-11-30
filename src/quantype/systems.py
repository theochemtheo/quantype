"""Unit systems: what a quantity's raw numbers mean.

``Length[float]`` has no unit system (``NoSystem``): it keeps the unit it was
given in, and has no raw numbers. ``Length[float, SI]`` stores meters and
``Length[float, Atomistic]`` ångströms, and ``.value`` reads them. Systems
never mix implicitly; ``.to_system(...)`` is the explicit bridge. Subclass
``UnitSystem`` to define your own. ``system_named("ase")`` finds a built-in
system by name, and ``BUILTIN_SYSTEMS`` lists them.
"""

from quantype._internal._storage import StorageRangeWarning
from quantype._internal._systems import (
    ASE,
    BUILTIN_SYSTEMS,
    CGS,
    SI,
    AnySystem,
    Atomic,
    Atomistic,
    Metal,
    NoSystem,
    RangeIssue,
    Real,
    UnitSystem,
    system_named,
)

__all__ = [
    "ASE",
    "BUILTIN_SYSTEMS",
    "CGS",
    "SI",
    "AnySystem",
    "Atomic",
    "Atomistic",
    "Metal",
    "NoSystem",
    "RangeIssue",
    "Real",
    "StorageRangeWarning",
    "UnitSystem",
    "system_named",
]
