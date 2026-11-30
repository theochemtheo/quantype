"""First use from many threads at once, as a multithreaded reader causes."""

from __future__ import annotations

import subprocess
import sys
import textwrap

import pytest

# Each program runs in a new interpreter, so every lazy table, class, unit and
# constant is built by the racing threads themselves. A short switch interval
# makes the races likely on a GIL build too.
PREAMBLE = """\
import sys
import threading

sys.setswitchinterval(1e-6)
THREADS = 16
barrier = threading.Barrier(THREADS)
results = [None] * THREADS


def race(work):
    def run(index):
        barrier.wait()
        results[index] = work()

    threads = [threading.Thread(target=run, args=(i,)) for i in range(THREADS)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    for result in results:
        for got, first in zip(result, results[0], strict=True):
            assert got is first, (got, first)
"""

PROGRAMS = {
    "product classes": """\
from quantype import Length, Time, u

race(lambda: (
    type(Length[float](1.0, u.nm) * Time[float](1.0, u.fs)),
    type(Time[float](1.0, u.ps) * Length[float](1.0, u.angstrom)),
))
assert results[0][0].__name__ == "LengthTime"
""",
    "catalogue units": """\
from quantype import Force, Pressure
from quantype._internal._unit import get_unit
from quantype.systems import Real

race(lambda: (
    get_unit("nanometer"),
    get_unit("kcal_per_mol"),
    Real.unit_for(Force),
    Real.unit_for(Pressure),
))
""",
    "constants": """\
from quantype import constants

race(lambda: (
    constants.hbar,
    constants.k_B,
    type(constants.hbar * constants.k_B),
))
""",
}


@pytest.mark.parametrize("program", PROGRAMS.values(), ids=PROGRAMS.keys())
def test_threads_racing_through_first_use_agree(program: str) -> None:
    source = PREAMBLE + textwrap.dedent(program)
    subprocess.run([sys.executable, "-c", source], check=True)  # noqa: S603
