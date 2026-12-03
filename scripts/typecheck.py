"""Run type checkers on the project, the negative fixture, and a generated consumer.

Usage: typecheck.py [--contract] [CHECKER ...], with CHECKER from CHECKERS;
default all. --contract checks the positive typing tests instead of the whole
project: what a user's checker sees, without quantype's own source.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tomllib
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".mypy_cache"
CONFIG = ROOT / "pyproject.toml"
INVALID = ROOT / "tests/typing/negative/invalid.py"
POSITIVE = ROOT / "tests/typing/positive"
CONSUMER = "tests/typing/test_generated_consumer.py::test_generated_consumer"
# mypy 2.4 switches to the native parser whenever it runs parallel workers, so
# the standard parser runs without them. The project and the invalid fixture
# share each parser's flags, or mypy discards the cache between them.
PARSERS = {
    "mypy-standard": ("--no-native-parser", "--num-workers", "0"),
    "mypy-native": ("--native-parser",),
}
CHECKERS = ("ty", "pyrefly", *PARSERS, "pyright")


def _mypy(checker: str, *paths: Path) -> list[str]:
    # Parallel mypy writes .mypy_worker.*.json IPC status files in its cwd,
    # independently of --cache-dir. Run it from CACHE to keep them out of ROOT.
    CACHE.mkdir(exist_ok=True)
    return [
        sys.executable,
        "-m",
        "mypy",
        "--config-file",
        str(CONFIG),
        *PARSERS[checker],
        "--cache-dir",
        # A cache per version keeps a floor run from evicting the locked one.
        str(CACHE / f"{checker.removeprefix('mypy-')}-{version('mypy')}"),
        *map(str, paths),
    ]


def _check(checker: str, *paths: Path) -> bool:
    """Check paths, or with none, the files the checker's configuration names."""
    if checker in PARSERS:
        if not paths:
            files = tomllib.loads(CONFIG.read_text())["tool"]["mypy"]["files"]
            paths = tuple(ROOT / path for path in files)
        command = _mypy(checker, *paths)
        result = subprocess.run(command, cwd=CACHE, check=False)  # noqa: S603
    elif checker == "pyright":
        # Checking all ~1,800 generated stub modules needs more than Node's
        # default heap.
        env = os.environ | {"NODE_OPTIONS": "--max-old-space-size=12288"}
        command = ["pyright", *map(str, paths)]
        result = subprocess.run(command, cwd=ROOT, env=env, check=False)  # noqa: S603
    else:
        command = [checker, "check", *map(str, paths)]
        result = subprocess.run(command, cwd=ROOT, check=False)  # noqa: S603
    return result.returncode == 0


def _project(checker: str) -> bool:
    return _check(checker)


def _positive(checker: str) -> bool:
    return _check(checker, POSITIVE)


def _invalid_command(checker: str) -> list[str]:
    if checker in PARSERS:
        return _mypy(checker, INVALID)
    if checker == "ty":
        return ["ty", "check", "--output-format", "concise", str(INVALID)]
    if checker == "pyrefly":
        return ["pyrefly", "check", str(INVALID)]
    return ["pyright", str(INVALID)]


def _invalid(checker: str) -> bool:
    expected = {
        index
        for index, line in enumerate(INVALID.read_text().splitlines(), start=1)
        if line.endswith("# error")
    }
    result = subprocess.run(  # noqa: S603 - fixed repository commands, no shell
        _invalid_command(checker),
        cwd=CACHE if checker in PARSERS else ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    # Checkers color their output when FORCE_COLOR is set, even into a pipe.
    output = re.sub(r"\x1b\[[0-9;]*m", "", result.stdout)
    reported = {int(match) for match in re.findall(r"invalid\.py:(\d+):", output)}
    missing = expected - reported
    if result.returncode != 1 or missing:
        print(f"{checker}: unreported invalid lines: {sorted(missing)}")
        print(result.stdout)
        return False
    print(f"{checker}: rejected all {len(expected)} invalid expressions")
    return True


def _consumers(checkers: tuple[str, ...]) -> bool:
    # One pytest run, so the catalogue is generated once for every checker.
    tests = [f"{CONSUMER}[{checker}]" for checker in checkers]
    command = [sys.executable, "-m", "pytest", "-q", *tests]
    return subprocess.run(command, cwd=ROOT, check=False).returncode == 0  # noqa: S603


def main(arguments: list[str]) -> int:
    contract = "--contract" in arguments
    arguments = [argument for argument in arguments if argument != "--contract"]
    unknown = sorted(set(arguments) - set(CHECKERS))
    if unknown:
        print(f"Unknown checkers {unknown}; choose from {', '.join(CHECKERS)}")
        return 2
    checkers = tuple(arguments) or CHECKERS
    failed = []
    for checker in checkers:
        for step in (_positive if contract else _project, _invalid):
            label = f"{checker} {step.__name__.lstrip('_')}"
            print(f"==> {label}", flush=True)
            if not step(checker):
                failed.append(label)
    print("==> generated consumers", flush=True)
    if not _consumers(checkers):
        failed.append("generated consumers")
    if failed:
        print(f"Failed: {', '.join(failed)}")
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
