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
from quantype._internal._unit import get_unit

race(lambda: (get_unit("nanometer"), get_unit("kcal_per_mol")))
""",
    "inherited unit specifications": """\
from quantype._internal._registry import unit_specs
from quantype.catalogue import builtin_catalogue

race(lambda: (unit_specs(), builtin_catalogue().units["joule"]))
assert results[0][0]["joule"] is results[0][1]
""",
    "reentrant catalogue lookup": """\
from quantype import u
from quantype._internal import _registry

definitions = _registry.definitions
seen = []


def reenter(values):
    _registry.definitions = definitions
    seen.append(u.nm)
    return definitions(values)


_registry.definitions = reenter
assert u.nm is seen[0]
""",
    "synthetic system unit": """\
from quantype import Force, Length, u
from quantype.systems import UnitSystem


class Lab(UnitSystem, name="thread-probe"):
    length = Length.define_unit("lab_length", reference=u.nm, scale=3.0)
    energy = u.eV
    time = u.ps


race(lambda: (Lab.unit_for(Force),))
assert results[0][0].name == "thread-probe:Force"
""",
    "kinds while a catalogue registers": """\
from quantype._internal import _unit

stop = threading.Event()
errors = []


def list_kinds():
    while not stop.is_set():
        try:
            _unit.known_kinds()
        except RuntimeError as error:
            errors.append(error)
            return


readers = [threading.Thread(target=list_kinds) for _ in range(4)]
for reader in readers:
    reader.start()
# Stands in for application catalogues registering their kinds.
for index in range(20_000):
    _unit._CATALOGUE_UNITS[("probe", index)] = ()
stop.set()
for reader in readers:
    reader.join()
assert not errors, errors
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


def _run_program(source: str) -> None:
    gil_check = """
import os
import sys

if os.environ.get("PYTHON_GIL") == "0":
    assert not sys._is_gil_enabled(), "concurrency subprocess enabled the GIL"
"""
    subprocess.run(  # noqa: S603
        [sys.executable, "-c", source + gil_check], check=True, timeout=30
    )


@pytest.mark.parametrize("program", PROGRAMS.values(), ids=PROGRAMS.keys())
def test_threads_racing_through_first_use_agree(program: str) -> None:
    _run_program(PREAMBLE + textwrap.dedent(program))


JAX_PREAMBLE = """\
import threading
from concurrent.futures import ThreadPoolExecutor

import jax

from quantype import Length, Time, u
from quantype._internal import _products


class WatchedLock:
    def __init__(self):
        self.lock = threading.RLock()
        self.blocked_or_done = threading.Event()

    def __enter__(self):
        if not self.lock.acquire(blocking=False):
            self.blocked_or_done.set()
            self.lock.acquire()

    def __exit__(self, *exc):
        self.lock.release()

    def race(self, pool, work):
        future = pool.submit(work)
        future.add_done_callback(lambda _: self.blocked_or_done.set())
        # Let the importing thread continue only once the racer has blocked on
        # the creation lock or has already finished without blocking.
        assert self.blocked_or_done.wait(5)
        return future


lock = _products.CREATION_LOCK = WatchedLock()
left = Length.from_magnitude(1.0, u.nm)
right = Time.from_magnitude(1.0, u.fs)


def product():
    return left * right


def assert_pytree(quantity):
    assert type(quantity).__name__ == "LengthTime"
    assert jax.tree_util.tree_leaves(quantity)[0] is not quantity, "not a pytree"
"""

JAX_PROGRAMS = {
    "during-adapter-import": """\
created = _products.created
racers = []

with ThreadPoolExecutor(max_workers=1) as pool:
    def created_then_race():
        classes = created()
        racers.append(lock.race(pool, product))
        return classes

    _products.created = created_then_race
    import quantype.ujax

    assert_pytree(racers[0].result(timeout=5))
""",
    "during-class-registration": """\
import quantype.ujax

(register,) = _products.CLASS_HOOKS
racers = []


def use_product():
    assert_pytree(product())


with ThreadPoolExecutor(max_workers=1) as pool:
    def register_then_publish(cls):
        racers.append(lock.race(pool, use_product))
        register(cls)

    _products.CLASS_HOOKS[:] = [register_then_publish]
    use_product()
    racers[0].result(timeout=5)
""",
}


@pytest.mark.parametrize("program", JAX_PROGRAMS.values(), ids=JAX_PROGRAMS.keys())
def test_pair_class_created_during_jax_registration_is_a_pytree(program: str) -> None:
    pytest.importorskip("jax")
    _run_program(JAX_PREAMBLE + textwrap.dedent(program))
