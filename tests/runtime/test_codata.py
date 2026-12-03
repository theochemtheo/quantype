"""Unit conversions come from a vendored CODATA table, one edition per process."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from dataclasses import fields
from fractions import Fraction
from typing import TYPE_CHECKING, assert_type, cast

import numpy as np
import numpy.typing as npt
import pytest

from quantype import Length, codata, u
from quantype._internal._registry import definitions, unit_specs
from quantype.serialization import load_npz, save_npz

if TYPE_CHECKING:
    from pathlib import Path


def _run(code: str, **environment: str) -> subprocess.CompletedProcess[str]:
    env = {
        key: value
        for key, value in os.environ.items()
        if key != codata.ENVIRONMENT_VARIABLE
    }
    return subprocess.run(  # noqa: S603 -- a fixed interpreter and test source
        [sys.executable, "-c", code],
        env={**env, **environment},
        capture_output=True,
        text=True,
        check=False,
    )


def test_editions_are_typed() -> None:
    assert codata.EDITIONS == ("2014", "2018", "2022")
    assert codata.DEFAULT == "2022"
    values = codata.values("2018")
    assert_type(values, codata.Codata)
    assert_type(values.edition, codata.Edition)
    assert values.edition == "2018"
    assert values.boltzmann_constant == 1.380649e-23


def test_units_use_the_process_edition() -> None:
    values = codata.values()
    assert values.edition == codata.edition() == codata.DEFAULT
    assert u.bohr.scale == float(Fraction(repr(values.bohr_radius)) * 10**10)
    assert u.hartree.scale == values.hartree_energy_in_ev
    assert u.joule.scale == float(1 / Fraction(repr(values.elementary_charge)))
    assert u.celsius.offset == 273.15


def test_editions_differ_where_codata_changed() -> None:
    bohr = {edition: unit_specs(edition)["bohr"].scale for edition in codata.EDITIONS}
    assert len(set(bohr.values())) == len(bohr)
    # Exact since the 2019 SI redefinition, so 2018 and 2022 agree.
    joule = {edition: unit_specs(edition)["joule"].scale for edition in codata.EDITIONS}
    assert joule["2018"] == joule["2022"] != joule["2014"]


@pytest.mark.parametrize("requested", ["2010", "latest", ""])
def test_unknown_edition_is_rejected(requested: str) -> None:
    assert not codata.is_edition(requested)
    # Statically rejected; this checks the runtime guard for untyped callers.
    edition = cast("codata.Edition", requested)
    with pytest.raises(ValueError, match="Unknown CODATA edition"):
        codata.values(edition)


def test_every_edition_has_every_value() -> None:
    for edition in codata.EDITIONS:
        values = codata.values(edition)
        for field in fields(values):
            value = getattr(values, field.name)
            assert field.name == "edition" or (math.isfinite(value) and value > 0)


def test_exact_values_are_computed_not_truncated() -> None:
    # NIST prints the pre-2019 electric constant as 8.854 187 817... e-12.
    values = codata.values("2014")
    c = values.speed_of_light_in_vacuum
    assert values.vacuum_electric_permittivity == 1 / (4e-7 * math.pi * c**2)


@pytest.mark.parametrize("edition", codata.EDITIONS)
def test_unit_scales_are_rounded_once(edition: codata.Edition) -> None:
    defined = definitions(codata.values(edition))
    inexact = {name for name, unit in defined.items() if type(unit.scale) is float}
    assert inexact == {
        "degree",
        "ase_time",
        "ase_velocity",
        "ase_momentum",
        "ase_action",
        "per_ase_time",
        "frequency_per_ase_time",
        "kelvin_per_ase_time",
        "atomic_momentum",
        "atomic_action",
    }
    for name, unit in defined.items():
        assert type(unit.offset) is not float, name
        assert unit_specs(edition)[name].scale == float(unit.scale), name


def test_unit_identities_hold() -> None:
    scale = {name: spec.scale for name, spec in unit_specs().items()}
    assert scale["newton"] == scale["kilogram"] * scale["meter"] / scale["second"] ** 2
    assert scale["pascal"] == scale["newton"] / scale["meter"] ** 2
    assert scale["nanosecond"] == 1000 * scale["picosecond"]
    assert scale["second"] == 1000 * scale["millisecond"]
    assert scale["picosecond"] == 1000


@pytest.mark.parametrize("edition", codata.EDITIONS)
def test_composed_unit_identity_in_each_edition(edition: codata.Edition) -> None:
    result = _run(
        """\
import math
import os
from quantype import Energy, EnergyDensity, Force, Length, Mass, Pressure, codata, u
from quantype.systems import ASE, Atomistic

assert codata.edition() == os.environ["QUANTYPE_CODATA"]

class LabASE(ASE, name="lab:ase"):
    pass
assert LabASE.unit_for(Mass) is u.dalton

scale = 1 + 8 * math.ulp(1.0)
near = Length.define_unit("lab:near", reference=u.angstrom, scale=scale)
force = u.eV(1.0) / near(1.0)
expected = float.fromhex("0x1.ffffffffffff0p-1")
assert force.magnitude(u.eV_per_angstrom) == expected
restored = Force.parse(force.to_dict(), units=(near,))
assert restored.magnitude(u.eV_per_angstrom) == expected
assert (near(1.0)**2).magnitude(u.angstrom_squared) == scale**2

near_pa = Pressure.define_unit("lab:near_Pa", reference=u.pascal, scale=scale)
recast = EnergyDensity.reinterpret(near_pa(1.0))
assert recast.unit.scale == near_pa.scale
assert EnergyDensity.parse(recast.to_dict(), units=(near_pa,)).unit == recast.unit

class Lab(Atomistic, name="lab"):
    length = near
assert Force.from_value(1.0, Lab).magnitude(u.eV_per_angstrom) == expected

newton = u.J(1.0) / u.m(1.0)
assert newton.unit is u.newton and newton.magnitude() == 1.0
assert (newton * u.m(1.0)).unit is u.J
alias = Energy.define_unit("lab:joule", reference=u.J)
assert (alias(1.0) / u.m(1.0)).unit is u.newton

# These square-root scales give no rational proof, even if the binary64
# product rounds to one. Keep the actual product and its wire identifier.
distance = u.ase_velocity(1.0) * u.ase_time(1.0)
assert distance.unit is not u.angstrom
assert distance.unit.scale == u.ase_velocity.scale * u.ase_time.scale
assert Length.parse(distance.to_dict()).unit == distance.unit
""",
        QUANTYPE_CODATA=edition,
    )
    assert result.returncode == 0, result.stderr


def test_default_edition_matches_scipy_when_scipy_carries_it() -> None:
    constants = pytest.importorskip("scipy.constants")
    scipy_codata = pytest.importorskip("scipy.constants._codata")
    if getattr(scipy_codata, "_current_codata", None) != f"CODATA {codata.DEFAULT}":
        pytest.skip("the installed SciPy uses another CODATA edition")
    values = codata.values(codata.DEFAULT)
    physical = constants.physical_constants
    assert values.bohr_radius == physical["Bohr radius"][0]
    assert values.hartree_energy_in_ev == physical["Hartree energy in eV"][0]
    assert values.bohr_magneton == physical["Bohr magneton"][0]


def test_environment_chooses_the_edition() -> None:
    code = (
        "from quantype import codata, u\n"
        "assert codata.edition() == '2014'\n"
        "assert u.bohr.scale == codata.values('2014').bohr_radius / 1e-10\n"
    )
    result = _run(code, QUANTYPE_CODATA="2014")
    assert result.returncode == 0, result.stderr


def test_environment_rejects_unknown_editions() -> None:
    result = _run("from quantype import u; u.bohr.scale", QUANTYPE_CODATA="2010")
    assert result.returncode != 0
    assert "Unknown CODATA edition '2010' from QUANTYPE_CODATA" in result.stderr


def test_use_chooses_the_edition_before_first_unit_use() -> None:
    code = (
        "from quantype import codata, u\n"
        "codata.use('2018')\n"
        "assert u.bohr.scale == codata.values('2018').bohr_radius / 1e-10\n"
        "codata.use('2018')  # repeating the same choice is harmless\n"
        "try:\n"
        "    codata.use('2022')\n"
        "except RuntimeError as error:\n"
        "    assert 'already fixed at 2018' in str(error)\n"
        "else:\n"
        "    raise AssertionError('the edition changed after use')\n"
    )
    result = _run(code, QUANTYPE_CODATA="2014")
    assert result.returncode == 0, result.stderr


def test_edition_cannot_change_after_units_are_used() -> None:
    code = "from quantype import codata, u\nu.bohr.scale\ncodata.use('2014')\n"
    result = _run(code)
    assert result.returncode != 0
    assert "already fixed at 2022" in result.stderr


def test_conversions_never_import_scipy() -> None:
    code = (
        "import sys; from quantype import u; u.bohr.scale; "
        "assert 'scipy' not in sys.modules"
    )
    result = _run(code)
    assert result.returncode == 0, result.stderr


def test_archives_record_the_edition(tmp_path: Path) -> None:
    path = tmp_path / "frame.npz"
    save_npz(path, cutoff=Length[npt.NDArray[np.float64]]([1.0], u.bohr))
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata"]))
    assert metadata["codata"] == codata.edition()
    restored = load_npz(path, "cutoff", Length[npt.NDArray[np.float64]])
    np.testing.assert_array_equal(restored.magnitude(u.bohr), [1.0])


@pytest.mark.parametrize(("recorded", "loads"), [(None, True), (2022, False)])
def test_archive_edition_is_optional_provenance(
    tmp_path: Path, recorded: object, *, loads: bool
) -> None:
    metadata: dict[str, object] = {
        "version": 1,
        "quantities": {"x": {"kind": "Length", "unit": "angstrom", "array": "a"}},
    }
    if recorded is not None:
        metadata["codata"] = recorded
    path = tmp_path / "frame.npz"
    np.savez(path, a=np.ones(2), metadata=np.asarray(json.dumps(metadata)))
    if loads:
        assert load_npz(path, "x", Length[npt.NDArray[np.float64]]).shape == (2,)
    else:
        with pytest.raises(ValueError, match="metadata fields"):
            load_npz(path, "x", Length[npt.NDArray[np.float64]])
