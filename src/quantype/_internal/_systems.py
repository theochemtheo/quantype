"""Coherent unit systems: what a quantity's raw numbers mean.

A system is a class. The same object is the static type parameter
(``Length[float, SI]``) and the runtime value (``q.to_system(SI)``). It names
one unit per base axis. Every kind's unit is the product of those units raised
to the kind's dimensions, so arithmetic inside one system does not convert.

A system may also store a few kinds in units of their own (``overrides``), as
LAMMPS stores pressure in bar. Only arithmetic producing or consuming those
kinds rescales, and only by a constant factor (see ``coherence``).

Systems are defined over the base axes, not over a list of kinds, so a kind
from a generated catalogue has a unit in every system automatically.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Self, cast, override

from quantype._internal._registry import ATOMISTIC_OVERRIDES, BASIS
from quantype._internal._semantics import KINDS, Kind
from quantype._internal._unit import (
    Unit,
    get_unit,
    known_kinds,
    named_scale,
    product_identity,
    scale_identity,
    units_of,
)
from quantype.kinds import (
    AtomCountKind,
    ChargeKind,
    ElectronCountKind,
    EnergyKind,
    LengthKind,
    MagneticMomentKind,
    TemperatureKind,
    TimeKind,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from numpy.typing import DTypeLike

    from quantype._internal._semantics import Semantic

# pyright: reportPrivateUsage=false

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
    "UnitSystem",
    "coherence",
    "factor",
    "into_system",
    "overridden_kinds",
    "require_system",
    "system_named",
]

AXIS_KINDS = dict(
    zip(
        BASIS,
        (
            "Length",
            "Energy",
            "Time",
            "Temperature",
            "MagneticMoment",
            "AtomCount",
            "ElectronCount",
            "Charge",
        ),
        strict=True,
    )
)
REQUIRED_AXES = ("length", "energy", "time")


class _CatalogueUnit:
    """A built-in base unit, resolved on first use so importing quantype stays light."""

    __slots__ = ("name",)

    def __init__(self, name: str) -> None:
        self.name = name

    def __get__(self, instance: object, owner: type | None = None) -> Unit[Any]:
        return get_unit(self.name)


class _CatalogueUnits:
    """Built-in overriding units, resolved on first use like ``_CatalogueUnit``."""

    def __init__(self, names: tuple[str, ...]) -> None:
        self.names = names

    def __get__(
        self, instance: object, owner: type | None = None
    ) -> tuple[Unit[Any], ...]:
        return tuple(get_unit(name) for name in self.names)


def _catalogue_overrides(*names: str) -> tuple[Unit[Any], ...]:
    """A class-body placeholder that the class attribute resolves to units."""
    return cast("tuple[Unit[Any], ...]", _CatalogueUnits(names))


def _catalogue[K](name: str, kind: type[K]) -> Unit[K]:
    """A class-body placeholder that the class attribute resolves to a unit."""
    del kind
    return cast("Unit[K]", _CatalogueUnit(name))


class _SystemUnits:
    """``System.units``: every non-catalogue unit a system defines, for decoding."""

    def __get__(
        self, instance: object, owner: type[UnitSystem] | None = None
    ) -> tuple[Unit[Any], ...]:
        if owner is None or "_derived" not in owner.__dict__:
            return ()
        defined = [
            *_resolve(owner).values(),
            *_overrides(owner).values(),
            *(owner.unit_for(kind) for kind in known_kinds()),
        ]
        return tuple(
            unit for unit in dict.fromkeys(defined) if not _is_catalogue_unit(unit)
        )


def _is_catalogue_unit(unit: Unit[Any]) -> bool:
    if not isinstance(unit.semantic, Kind):
        return False
    try:
        return get_unit(unit.name, kind=unit.semantic) is unit
    except ValueError:
        return False


# Built-in systems name catalogue units, which resolve lazily. Their validation
# is deferred to first use and covered by the test suite instead.
_deferred_validation = False


class _System:
    """``NoSystem`` and every ``UnitSystem``, which are used as classes."""

    name: ClassVar[str]

    def __new__(cls) -> Self:
        raise TypeError(
            f"Unit systems are used as classes: write {cls.__name__}, "
            f"not {cls.__name__}()"
        )


class NoSystem(_System):
    """No unit system, the default: each quantity keeps the unit it was given in.

    A quantity without a system has no raw numbers (``.value``); read them with
    ``.magnitude(unit)``, or choose a system with ``.to_system(...)``.
    """

    name = "none"


class UnitSystem(_System):
    """Base class for unit systems.

    Subclass it with ``name=`` and a base unit for ``length``, ``energy`` and
    ``time``. Temperature (kelvin), magnetic moment (μB), charge (e) and the
    atom and electron counts have defaults. Nothing is registered globally: the
    class is usable as soon as it is defined, and it is checked when it is
    defined.

    ``overrides`` lists units that replace the derived unit of their kind, for
    codes that store some kinds outside the base units' coherent products.
    """

    name: ClassVar[str]
    length: ClassVar[Unit[LengthKind]]
    energy: ClassVar[Unit[EnergyKind]]
    time: ClassVar[Unit[TimeKind]]
    temperature: ClassVar[Unit[TemperatureKind]] = _catalogue("kelvin", TemperatureKind)
    magnetic_moment: ClassVar[Unit[MagneticMomentKind]] = _catalogue(
        "bohr_magneton", MagneticMomentKind
    )
    charge: ClassVar[Unit[ChargeKind]] = _catalogue("elementary_charge", ChargeKind)
    atom: ClassVar[Unit[AtomCountKind]] = _catalogue("atom", AtomCountKind)
    electron: ClassVar[Unit[ElectronCountKind]] = _catalogue(
        "electron", ElectronCountKind
    )
    #: Units that replace the derived unit of their kind in this system.
    overrides: ClassVar[tuple[Unit[Any], ...]] = ()
    #: Units to pass to decoders (``units=``) that the catalogue cannot name.
    units = _SystemUnits()

    _bases: ClassVar[dict[str, Unit[Any]] | None] = None
    _overridden: ClassVar[dict[Kind, Unit[Any]] | None] = None
    _derived: ClassVar[dict[Kind, Unit[Any]]]

    if TYPE_CHECKING:

        def __init_subclass__(cls, *, name: str, **kwargs: object) -> None: ...

    else:

        def __init_subclass__(
            cls, *, name: str | None = None, **kwargs: object
        ) -> None:
            super().__init_subclass__(**kwargs)
            _define(cls, name)

    @classmethod
    def unit_for(cls, kind: Semantic | str | type[Any]) -> Unit[Any]:
        """The unit that raw numbers of ``kind`` are stored in, in this system."""
        semantic = _kind_of(kind)
        derived = cast("dict[Kind, Unit[Any]] | None", cls.__dict__.get("_derived"))
        if derived is None:
            raise TypeError(
                "UnitSystem is abstract; use a concrete system such as Atomistic"
            )
        unit = derived.get(semantic)
        if unit is None:
            # Threads deriving at once agree on the first unit stored.
            unit = derived.setdefault(semantic, _derive(cls, semantic))
        return unit

    @classmethod
    def check_range(cls, dtype: DTypeLike) -> tuple[RangeIssue, ...]:
        """Report kinds whose typical magnitudes, or their squares, leave ``dtype``.

        Squares are included because variances and sums of squares are common.
        """
        import numpy as np  # noqa: PLC0415

        name = np.dtype(dtype).name
        info = np.finfo(name)
        maximum, tiny = float(info.max), float(info.tiny)
        issues: list[RangeIssue] = []
        for kind in known_kinds():
            unit = cls.unit_for(kind)
            for reference in _typical(kind):
                magnitude = reference / unit.scale
                for squared, value in (
                    (False, magnitude),
                    (True, magnitude * magnitude),
                ):
                    if abs(value) > maximum:
                        problem: Literal["overflow", "underflow"] = "overflow"
                    elif 0 < abs(value) < tiny:
                        problem = "underflow"
                    else:
                        continue
                    issues.append(
                        RangeIssue(
                            cls.__name__,
                            kind.name,
                            unit.symbol,
                            magnitude,
                            squared=squared,
                            problem=problem,
                            dtype=name,
                        )
                    )
        return tuple(issues)


# What a quantity's system parameter can be. Code that accepts quantities with
# or without a system is generic over [S: AnySystem]; code that reads raw
# numbers needs [S: UnitSystem]. An alias, not a class, so it names no system.
type AnySystem = UnitSystem | NoSystem


@dataclass(frozen=True)
class RangeIssue:
    """A typical magnitude of ``kind`` that ``dtype`` cannot hold in ``system``."""

    system: str
    kind: str
    symbol: str
    magnitude: float
    squared: bool
    problem: Literal["overflow", "underflow"]
    dtype: str

    @override
    def __str__(self) -> str:
        subject = f"({self.magnitude:.3g} {self.symbol})"
        if self.squared:
            subject += "²"
        return f"{self.system}: {self.kind} {subject} would {self.problem} {self.dtype}"


def _define(cls: type[UnitSystem], name: object) -> None:
    if not isinstance(name, str) or not name.strip():
        raise TypeError("UnitSystem subclass requires name=...")
    for base in cls.__mro__[1:]:
        if base.__dict__.get("name") == name:
            raise TypeError(
                f"{cls.__name__} reuses the system name {name!r} of "
                f"{base.__name__}; each system in a hierarchy needs its own name"
            )
    cls.name = name
    cls._bases = None
    cls._overridden = None
    cls._derived = {}
    if not _deferred_validation:
        _resolve(cls)
        _overrides(cls)


def _resolve(cls: type[UnitSystem]) -> dict[str, Unit[Any]]:
    """Validate and return the base units: at definition, or on first use."""
    resolved: dict[str, Unit[Any]] | None = cls.__dict__.get("_bases")
    if resolved is not None:
        return resolved
    bases: dict[str, Unit[Any]] = {}
    for axis in BASIS:
        unit = getattr(cls, axis, None)
        label = axis.replace("_", " ")
        if unit is None:
            raise TypeError(f"{cls.__name__} is missing a {label} unit")
        if not isinstance(unit, Unit):
            raise TypeError(
                f"{cls.__name__}.{axis} must be a unit; received {type(unit).__name__}"
            )
        expected = AXIS_KINDS[axis]
        # Compare kind names: a generated catalogue's units are equally valid.
        if unit.kind != expected:
            article = "an" if expected[0] in "AEIOU" else "a"
            raise TypeError(
                f"{cls.__name__}.{axis} must be {article} {expected} unit; "
                f"received {unit.kind} ({unit.name})"
            )
        if unit.offset:
            raise ValueError("Temperature base must not have an offset; use kelvin")
        bases[axis] = unit
    for kind in known_kinds():
        _checked_scale(cls, bases, kind)
    cls._bases = bases
    return bases


def _overrides(cls: type[UnitSystem]) -> dict[Kind, Unit[Any]]:
    """Validate and return the overriding units: at definition, or on first use."""
    resolved: dict[Kind, Unit[Any]] | None = cls.__dict__.get("_overridden")
    if resolved is not None:
        return resolved
    overridden: dict[Kind, Unit[Any]] = {}
    for unit in cls.overrides:
        if not isinstance(unit, Unit):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise TypeError(
                f"{cls.__name__}.overrides must contain units; "
                f"received {type(unit).__name__}"
            )
        if unit.kind in AXIS_KINDS.values():
            raise TypeError(
                f"{cls.__name__} overrides {unit.kind}, a base axis; "
                f"set its base unit instead"
            )
        semantic = unit.semantic
        if not isinstance(semantic, Kind):
            raise TypeError(
                f"{cls.__name__} overrides {unit.kind}, which is not a named kind"
            )
        if semantic in overridden:
            raise TypeError(f"{cls.__name__} overrides {unit.kind} twice")
        overridden[semantic] = unit
    cls._overridden = overridden
    return overridden


def overridden_kinds(system: type[AnySystem]) -> Mapping[Kind, Unit[Any]]:
    """The kinds ``system`` stores outside its derived units, and their units."""
    if not issubclass(system, UnitSystem):
        return {}
    return _overrides(system)


def coherence(system: type[AnySystem], semantic: Semantic) -> float:
    """Coherent units per stored unit of ``semantic``: 1 unless it is overridden.

    Arithmetic works in coherent units: a product's raw numbers are the
    operands' raw numbers times their coherence, divided by the result's.
    Structural (unnamed) quantities are always stored coherently, and
    ``NoSystem`` has no system units to be coherent with.
    """
    if not isinstance(semantic, Kind) or not issubclass(system, UnitSystem):
        return 1.0
    unit = _overrides(system).get(semantic)
    if unit is None:
        return 1.0
    return unit.scale / _scale(_resolve(system), semantic.dimensions)


def coherent_symbol(system: type[UnitSystem], kind: Kind) -> str:
    """The symbol of a kind's coherent unit, which structural quantities use."""
    if kind in _overrides(system):
        return _compose(_resolve(system), kind.dimensions)
    return system.unit_for(kind).symbol


def _scale(bases: dict[str, Unit[Any]], dimensions: Sequence[int]) -> float:
    scale = 1.0
    for axis, exponent in zip(BASIS, dimensions, strict=True):
        if exponent:
            try:
                scale *= float(bases[axis].scale ** exponent)
            except OverflowError:
                return math.inf
    return scale


def _checked_scale(
    cls: type[UnitSystem], bases: dict[str, Unit[Any]], kind: Kind
) -> float:
    scale = _scale(bases, kind.dimensions)
    if not math.isfinite(scale) or scale == 0:
        problem = "underflows" if scale == 0 else "overflows"
        raise ValueError(f"{cls.__name__} gives {kind} a scale that {problem} float64")
    return scale


def _kind_of(kind: Semantic | str | type[Any]) -> Kind:
    semantic: object = kind
    if isinstance(kind, str):
        semantic = KINDS.get(kind)
    elif isinstance(kind, type):
        semantic = getattr(kind, "_semantic", None)
    if not isinstance(semantic, Kind):
        raise TypeError(
            f"Expected a named quantity kind; received {kind!r}. "
            "Structural quantities have no named unit"
        )
    return semantic


def _conventional_unit(bases: dict[str, Unit[Any]], kind: Kind) -> Unit[Any] | None:
    """Names defined by a specific choice of bases, including in custom systems."""
    for system, names in _COHERENT_NAMES.items():
        name = names.get(kind.name)
        if name is None:
            continue
        conventional = get_unit(name)
        if kind.dimensions != conventional.semantic.dimensions:
            continue
        declared = _resolve(system)
        if any(
            bases[axis] != declared[axis]
            for axis, power in zip(BASIS, kind.dimensions, strict=True)
            if power
        ):
            continue
        if kind is conventional.semantic:
            return conventional
        # A generated catalogue may inherit this conversion or define its own.
        for unit in units_of(kind):
            if (
                unit.name == name
                and not unit.offset
                and unit.scale == conventional.scale
                and scale_identity(unit) == scale_identity(conventional)
            ):
                return unit
    return None


def _derive(cls: type[UnitSystem], kind: Kind) -> Unit[Any]:
    bases = _resolve(cls)
    scale = _checked_scale(cls, bases, kind)
    override = _overrides(cls).get(kind)
    if override is not None:
        return override
    for base in bases.values():
        if base.semantic is kind:
            return base
    identity = product_identity(
        (bases[axis], power)
        for axis, power in zip(BASIS, kind.dimensions, strict=True)
        if power
    )
    named = named_scale(kind, identity) or _conventional_unit(bases, kind)
    if named is not None:
        return named
    derived: Unit[Any] = Unit(
        f"{cls.name}:{kind}",
        kind,
        float(identity) if identity is not None else scale,
        symbol=_compose(bases, kind.dimensions),
    )
    object.__setattr__(derived, "_scale_identity", identity)
    return derived


def _compose(bases: dict[str, Unit[Any]], dimensions: Sequence[int]) -> str:
    def term(axis: str, power: int) -> str:
        symbol = bases[axis].symbol
        return symbol if power == 1 else f"{symbol}^{power}"

    pairs = tuple(zip(BASIS, dimensions, strict=True))
    numerator = [term(axis, power) for axis, power in pairs if power > 0]
    denominator = [term(axis, -power) for axis, power in pairs if power < 0]
    text = " ".join(numerator) or "1"
    for symbol in denominator:
        text += f"/{symbol}"
    return text


def factor(system: type[UnitSystem], semantic: Semantic) -> float:
    """Reference units per stored unit of ``semantic`` in ``system``."""
    if isinstance(semantic, Kind):
        return system.unit_for(semantic).scale
    return _scale(_resolve(system), semantic.dimensions)


def into_system(unit: Unit[Any], system: type[UnitSystem]) -> tuple[float, float]:
    """The affine map from magnitudes in ``unit`` to raw numbers in ``system``."""
    scale = factor(system, unit.semantic)
    if scale == 1:
        return unit.scale, unit.offset
    return unit.scale / scale, unit.offset / scale


def require_system(candidate: object) -> type[UnitSystem]:
    if (
        isinstance(candidate, type)
        and issubclass(candidate, UnitSystem)
        and "_derived" in candidate.__dict__
    ):
        return candidate
    raise TypeError(f"Expected a unit system class such as SI; received {candidate!r}")


def require_any_system(candidate: object) -> type[AnySystem]:
    """A unit system, or ``NoSystem``."""
    if candidate is NoSystem:
        return NoSystem
    try:
        return require_system(candidate)
    except TypeError:
        raise TypeError(
            "Expected a unit system class such as SI, or NoSystem; "
            f"received {candidate!r}"
        ) from None


# Representative magnitudes in reference units (Å, eV, fs, K, μB), used by
# check_range. Kinds without an entry combine the per-axis ranges below.
_TYPICAL: dict[str, tuple[float, float]] = {
    "Dimensionless": (1e-6, 1e6),
    "Length": (1e-2, 1e4),
    "Area": (1e-4, 1e8),
    "Volume": (1e-1, 1e9),
    "Time": (1e-1, 1e9),
    "Velocity": (1e-6, 1.0),
    "Energy": (1e-4, 1e6),
    "EnergyPerAtom": (1e-4, 1e3),
    "Force": (1e-4, 1e2),
    "ForceConstant": (1e-3, 1e3),
    "Pressure": (1e-7, 1.0),
    "EnergyDensity": (1e-7, 1.0),
    "EnergyPerVolume": (1e-7, 1.0),
    "Temperature": (1e-2, 1e5),
    "TemperatureDifference": (1e-3, 1e4),
    "TemperatureRate": (1e-9, 1e-1),
    "MagneticMoment": (1e-3, 1e3),
    "Magnetization": (1e-5, 1.0),
    "ParticleDensity": (1e-6, 1.0),
    "ElectronDensity": (1e-6, 10.0),
    "Angle": (1e-4, 10.0),
    "Frequency": (1e-9, 1.0),
    "InverseTime": (1e-9, 1.0),
    "AtomCount": (1.0, 1e8),
    "ElectronCount": (1.0, 1e9),
    # An electron (0.057) to a protein (1e8); 1 Da is 103.6 eV fs²/Å².
    "Mass": (1e-2, 1e8),
    # Gases to dense metals; 1 g/cm³ is 62.4 eV fs²/Å⁵.
    "MassDensity": (1e-2, 1e4),
    "Momentum": (1e-6, 1e4),
    "Acceleration": (1e-10, 1e2),
    "Charge": (1e-4, 1e3),
    "ElectricPotential": (1e-4, 1e4),
    "ElectricField": (1e-6, 10.0),
    "DipoleMoment": (1e-4, 1e3),
    # k_B is 8.6e-5 eV/K; ħ is 0.66 eV fs.
    "Entropy": (1e-6, 1e3),
    "Action": (1e-2, 1e6),
}
_AXIS_TYPICAL = (
    (1e-2, 1e4),
    (1e-4, 1e6),
    (1e-1, 1e9),
    (1e-2, 1e5),
    (1e-3, 1e3),
    (1.0, 1e8),
    (1.0, 1e9),
    (1e-3, 1e3),
)


def _typical(kind: Kind) -> tuple[float, float]:
    known = _TYPICAL.get(kind.name)
    if known is not None:
        return known
    low = high = 1.0
    for (axis_low, axis_high), exponent in zip(
        _AXIS_TYPICAL, kind.dimensions, strict=True
    ):
        if exponent > 0:
            low *= axis_low**exponent
            high *= axis_high**exponent
        elif exponent < 0:
            low *= axis_high**exponent
            high *= axis_low**exponent
    return low, high


def range_table(systems: Iterable[type[UnitSystem]], dtypes: Sequence[str]) -> str:
    """Markdown summary of check_range, as published in the documentation."""
    lines = [
        "| System | " + " | ".join(dtypes) + " |",
        "|---" * (len(dtypes) + 1) + "|",
    ]
    for system in systems:
        cells: list[str] = []
        for dtype in dtypes:
            flagged: dict[str, bool] = {}
            for issue in system.check_range(dtype):
                flagged[issue.kind] = flagged.get(issue.kind, True) and issue.squared
            names = [
                kind + ("²" if only_squared else "")
                for kind, only_squared in flagged.items()
            ]
            cells.append(", ".join(sorted(names)) or "safe")
        lines.append(f"| `{system.__name__}` | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


_deferred_validation = True


class Atomistic(UnitSystem, name="atomistic"):
    """Å, eV, fs, K, μB, e: the reference units; mass Da, density g/cm³."""

    length = _catalogue("angstrom", LengthKind)
    energy = _catalogue("electron_volt", EnergyKind)
    time = _catalogue("femtosecond", TimeKind)
    overrides = _catalogue_overrides(*ATOMISTIC_OVERRIDES)


class ASE(UnitSystem, name="ase"):
    """ASE's units: Å, eV, Å √(amu/eV) ≈ 10.18 fs, e; coherent, so mass is Da."""

    length = _catalogue("angstrom", LengthKind)
    energy = _catalogue("electron_volt", EnergyKind)
    time = _catalogue("ase_time", TimeKind)


class Metal(UnitSystem, name="metal"):
    """LAMMPS ``units metal``: Å, eV, ps, e; mass g/mol, pressure bar, g/cm³."""

    length = _catalogue("angstrom", LengthKind)
    energy = _catalogue("electron_volt", EnergyKind)
    time = _catalogue("picosecond", TimeKind)
    overrides = _catalogue_overrides(
        "gram_per_mole", "bar", "gram_per_cubic_centimeter"
    )


class Real(UnitSystem, name="real"):
    """LAMMPS ``units real``: Å, kcal/mol, fs, e; g/mol, atm, V/Å, g/cm³."""

    length = _catalogue("angstrom", LengthKind)
    energy = _catalogue("kcal_per_mol", EnergyKind)
    time = _catalogue("femtosecond", TimeKind)
    overrides = _catalogue_overrides(
        "gram_per_mole", "atmosphere", "volt_per_angstrom", "gram_per_cubic_centimeter"
    )


class SI(UnitSystem, name="si"):
    """m, J, s, A·m², C."""

    length = _catalogue("meter", LengthKind)
    energy = _catalogue("joule", EnergyKind)
    time = _catalogue("second", TimeKind)
    magnetic_moment = _catalogue("ampere_meter_squared", MagneticMomentKind)
    charge = _catalogue("coulomb", ChargeKind)


class CGS(UnitSystem, name="cgs"):
    """cm, erg, s, erg/G, statC."""

    length = _catalogue("centimeter", LengthKind)
    energy = _catalogue("erg", EnergyKind)
    time = _catalogue("second", TimeKind)
    magnetic_moment = _catalogue("erg_per_gauss", MagneticMomentKind)
    charge = _catalogue("statcoulomb", ChargeKind)


class Atomic(UnitSystem, name="atomic"):
    """Hartree atomic units: a0, Ha, ħ/Eh, eħ/me, e."""

    length = _catalogue("bohr", LengthKind)
    energy = _catalogue("hartree", EnergyKind)
    time = _catalogue("atomic_time", TimeKind)
    magnetic_moment = _catalogue("atomic_magnetic_moment", MagneticMomentKind)


_deferred_validation = False

# These are the units the systems are defined to use coherently (not overrides).
_COHERENT_NAMES: dict[type[UnitSystem], dict[str, str]] = {
    ASE: {
        "Velocity": "ase_velocity",
        "TemperatureRate": "kelvin_per_ase_time",
        "Frequency": "frequency_per_ase_time",
        "InverseTime": "per_ase_time",
        "Mass": "dalton",
        "MassDensity": "dalton_per_cubic_angstrom",
        "Momentum": "ase_momentum",
        "Acceleration": "ase_acceleration",
        "Action": "ase_action",
    },
    Atomic: {
        "Mass": "electron_mass",
        "MassDensity": "electron_mass_per_bohr_cubed",
        "Momentum": "atomic_momentum",
        "Action": "atomic_action",
    },
}

BUILTIN_SYSTEMS: tuple[type[UnitSystem], ...] = (
    Atomistic,
    ASE,
    Metal,
    Real,
    SI,
    CGS,
    Atomic,
)

# A product without a system shows in the first of these that stores each
# operand's kind in that operand's unit, else in Atomistic. ASE is left out: it
# is the only one that derives Da from its base units, so simplified() would
# rewrite every dalton in ASE's time unit.
DISPLAY_SYSTEMS: tuple[type[UnitSystem], ...] = tuple(
    system for system in BUILTIN_SYSTEMS if system is not ASE
)


def system_named(name: str) -> type[UnitSystem]:
    """The built-in unit system whose ``name`` this is, ignoring case.

    ``system_named("ase") is ASE`` and ``system_named("SI") is SI``. Only the
    systems in ``BUILTIN_SYSTEMS`` match; pass a custom system's class instead.
    An unknown name raises ``ValueError``, as does ``"none"``, the name of
    ``NoSystem``, and a name that is not a string raises ``TypeError``.
    """
    if not isinstance(name, str):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise TypeError(
            f"Unit system names are strings; received {type(name).__name__}"
        )
    wanted = name.lower()
    for system in BUILTIN_SYSTEMS:
        if system.name == wanted:
            return system
    names = ", ".join(system.name for system in BUILTIN_SYSTEMS)
    if wanted == NoSystem.name:
        raise ValueError(
            f"{name!r} names NoSystem, which isn't a unit system; choose one of {names}"
        )
    raise ValueError(f"Unknown unit system {name!r}; choose one of {names}")
