"""Check a generated package against its catalogue without rewriting it."""

from __future__ import annotations

import shutil
from typing import TYPE_CHECKING

from quantype.codegen import generate

if TYPE_CHECKING:
    from pathlib import Path

    from quantype.catalogue import Catalogue


def test_generated_files_are_current(
    generated_project: Path, catalogue: Catalogue
) -> None:
    assert not generate(
        catalogue,
        generated_project / "labquantities",
        package="labquantities",
        check=True,
    )


def test_stale_check_does_not_rewrite_files(
    tmp_path: Path, generated_project: Path, catalogue: Catalogue
) -> None:
    # Modify a private copy so this test cannot affect runtime/checker consumers.
    package = tmp_path / "labquantities"
    shutil.copytree(generated_project / "labquantities", package)
    stale_file = package / "units.pyi"
    stale_source = "# Deliberately stale unit definitions.\n"
    stale_file.write_text(stale_source)

    stale = generate(catalogue, package, package="labquantities", check=True)

    assert stale == ["units.pyi"]
    assert stale_file.read_text() == stale_source


def test_unrendered_product_modules_are_stale_and_removed(
    tmp_path: Path, generated_project: Path, catalogue: Catalogue
) -> None:
    package = tmp_path / "labquantities"
    shutil.copytree(generated_project / "labquantities", package)
    leftover = package / "_products" / "RenamedQuantityTime.pyi"
    leftover.write_text("# A product class from an older catalogue.\n")

    assert generate(catalogue, package, package="labquantities", check=True) == [
        "_products/RenamedQuantityTime.pyi"
    ]
    assert leftover.exists()
    generate(catalogue, package, package="labquantities")
    assert not leftover.exists()
