"""Freeze a generated package's runtime files as the current format's fixture.

Run once after incrementing quantype.catalogue.GENERATED_FORMAT. Existing
archives are never rewritten: each stands for packages users generated in its
format, which later quantype releases must refuse with a clear message.
"""

import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from quantype.catalogue import (
    GENERATED_FORMAT,
    QuantitySpec,
    UnitSpec,
    builtin_catalogue,
)
from quantype.codegen import generate

PACKAGE = "frozencatalogue"
TARGET = Path(__file__).resolve().parents[1] / "tests/fixtures/generated_formats"


def main() -> int:
    archive = TARGET / f"format-{GENERATED_FORMAT}.zip"
    if archive.exists():
        print(f"{archive.name} already exists; increment GENERATED_FORMAT first")
        return 1
    catalogue = builtin_catalogue().extend(
        quantities={
            "SurfaceTension": QuantitySpec((-2, 1, 0, 0, 0, 0, 0, 0), "surface_tension")
        },
        units={
            "surface_tension": UnitSpec("SurfaceTension"),
            "lab_sqrt2": UnitSpec("Length", scale=np.sqrt(2.0)),
            "lab_point": UnitSpec("Temperature", offset=np.float64(1.5)),
        },
        relations={("mul", "Pressure", "Length"): "SurfaceTension"},
    )
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        generate(catalogue, root / PACKAGE, package=PACKAGE)
        sources = sorted(root.glob(f"{PACKAGE}/**/*.py"))
        TARGET.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as frozen:
            for source in sources:
                name = source.relative_to(root).as_posix()
                info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                frozen.writestr(info, source.read_bytes())
    print(f"Wrote {archive.relative_to(TARGET.parents[2])} ({len(sources)} files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
