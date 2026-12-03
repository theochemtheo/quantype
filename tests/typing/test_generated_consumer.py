"""Check a generated application catalogue's consumers with each type checker."""

from __future__ import annotations

import re
import subprocess
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from pathlib import Path

COMMANDS = {
    "ty": ("ty", "check"),
    "pyrefly": ("pyrefly", "check"),
    "mypy-standard": ("mypy", "--no-native-parser"),
    "mypy-native": ("mypy", "--native-parser"),
    "pyright": ("pyright",),
}


def _check(project: Path, command: tuple[str, ...], *paths: str) -> tuple[int, str]:
    result = subprocess.run(  # noqa: S603 -- fixed checker commands, no shell
        (*command, *paths),
        cwd=project,
        capture_output=True,
        text=True,
        check=False,
    )
    # Checkers color their output when FORCE_COLOR is set, even into a pipe.
    return result.returncode, re.sub(
        r"\x1b\[[0-9;]*m", "", result.stdout + result.stderr
    )


@pytest.mark.parametrize("checker", COMMANDS)
def test_generated_consumer(generated_project: Path, checker: str) -> None:
    command = COMMANDS[checker]
    # ty's plain float return annotation includes int, even in a union.
    positives = (
        ("consumer.py",) if checker == "ty" else ("consumer.py", "float_union.py")
    )
    returncode, output = _check(generated_project, command, *positives)
    assert returncode == 0, output

    # Negative generated consumers need per-line diagnostics, not just a
    # nonzero checker exit that could hide a different generation failure.
    expected = {
        index
        for index, line in enumerate(
            (generated_project / "invalid.py").read_text().splitlines(), start=1
        )
        if line.endswith("# error")
    }
    returncode, output = _check(generated_project, command, "invalid.py")
    reported = {int(line) for line in re.findall(r"invalid\.py:(\d+):", output)}
    assert returncode == 1, output
    assert expected <= reported, output
