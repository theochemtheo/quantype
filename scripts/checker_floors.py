"""Print the checkers group's floors as pins for `uv run --with`.

`mypy>=2.2.0` in the group prints as `mypy==2.2.0`, comma-separated.
"""

import re
import tomllib
from pathlib import Path

CONFIG = Path(__file__).resolve().parents[1] / "pyproject.toml"


def floors() -> list[str]:
    group = tomllib.loads(CONFIG.read_text())["dependency-groups"]["checkers"]
    pins = []
    for requirement in group:
        match = re.fullmatch(r"([A-Za-z0-9_.-]+)>=([^,;\s]+)", requirement)
        if match is None:
            raise SystemExit(f"Expected NAME>=VERSION in checkers: {requirement!r}")
        pins.append(f"{match[1]}=={match[2]}")
    return pins


if __name__ == "__main__":
    print(",".join(floors()))
