"""Validate catalogue definitions and render the generated sources."""

from __future__ import annotations

import ast
import io
import shutil
import subprocess
import tokenize
from pathlib import Path

import pytest

from quantype.catalogue import Catalogue, QuantitySpec, UnitSpec, builtin_catalogue
from quantype.codegen import generate, render
from quantype.codegen._compact import minify

REPOSITORY = Path(__file__).parents[2]


def test_invalid_catalogue_extension() -> None:
    builtin = builtin_catalogue()
    with pytest.raises(ValueError, match="replace"):
        builtin.extend(quantities={"Length": builtin.quantities["Length"]}, units={})
    with pytest.raises(ValueError, match="inconsistent"):
        builtin.extend(
            quantities={}, units={}, relations={("mul", "Pressure", "Length"): "Energy"}
        )


@pytest.mark.parametrize(
    "name",
    [
        "_typing",
        "_get_unit",
        "_runtime",
        "_NAMES",
        "overload",
        "Unit",
        "np",
        "Any",
        "globals",
        "__name__",
        "__init__",
        "__new__",
        "__getattribute__",
        "__setattr__",
        "__class__",
        "__dict__",
        "Length",
        "LengthKind",
        "_LengthNamespace",
    ],
)
@pytest.mark.parametrize("as_alias", [False, True])
def test_unit_identifiers_cannot_shadow_generated_bindings(
    name: str, *, as_alias: bool
) -> None:
    units = (
        {"lab_length": UnitSpec("Length", aliases=(name,))}
        if as_alias
        else {name: UnitSpec("Length")}
    )
    with pytest.raises(
        ValueError, match=f"{name!r} conflicts with a generated API binding"
    ):
        builtin_catalogue().extend(quantities={}, units=units)


@pytest.mark.parametrize("kind", ["Overload", "Np", "Globals"])
def test_quantity_namespaces_cannot_shadow_generated_bindings(kind: str) -> None:
    with pytest.raises(ValueError, match="Conflicting quantity namespace"):
        builtin_catalogue().extend(
            quantities={kind: QuantitySpec((1, 0, 0, 0, 0, 0, 0, 0), "lab_unit")},
            units={"lab_unit": UnitSpec(kind)},
        )


@pytest.mark.parametrize(
    "kind",
    [
        "u",
        "LengthKind",
        "Any",
        "Literal",
        "override",
        "np",
        "npt",
        "_units",
        "_BaseQuantity",
        "_StructuralQuantity",
        "Quantity",
        "units",
        "kinds",
        "ujax",
        "utorch",
        "_generated",
        "_catalogue",
        "numpy",
        "Callable",
        "Array",
        "Tensor",
        "__name__",
        "__init__",
        "V",
        "W",
        "_LengthUnit",
        "_LengthNamespace",
    ],
)
def test_quantity_names_cannot_shadow_generated_bindings(kind: str) -> None:
    with pytest.raises(ValueError, match="Invalid quantity definition"):
        builtin_catalogue().extend(
            quantities={kind: QuantitySpec((1, 0, 0, 0, 0, 0, 0, 0), "lab_unit")},
            units={"lab_unit": UnitSpec(kind)},
        )


def test_quantity_marker_collision_is_order_independent() -> None:
    for names in (("Sample", "SampleKind"), ("SampleKind", "Sample")):
        with pytest.raises(
            ValueError, match="Invalid quantity definition 'SampleKind'"
        ):
            builtin_catalogue().extend(
                quantities={
                    name: QuantitySpec((1, 0, 0, 0, 0, 0, 0, 0), f"lab_{name}")
                    for name in names
                },
                units={f"lab_{name}": UnitSpec(name) for name in names},
            )


def test_quantity_namespaces_are_unique() -> None:
    with pytest.raises(ValueError, match="Conflicting quantity namespace 'length'"):
        builtin_catalogue().extend(
            quantities={"length": QuantitySpec((1, 0, 0, 0, 0, 0, 0, 0), "lab_unit")},
            units={"lab_unit": UnitSpec("length")},
        )


def test_canonical_unit_cannot_override_namespace_constructor() -> None:
    with pytest.raises(ValueError, match="conflicts with a generated API binding"):
        builtin_catalogue().extend(
            quantities={"Sample": QuantitySpec((0, 0, 0, 0, 0, 0, 0, 0), "__init__")},
            units={"__init__": UnitSpec("Sample")},
        )


@pytest.mark.parametrize(
    ("scale", "offset"),
    [(True, 0.0), (1.0, True), (float("inf"), 0.0), (1.0, float("nan"))],
)
def test_unit_factors_require_portable_real_numbers(
    scale: float, offset: float
) -> None:
    with pytest.raises(ValueError, match="Invalid conversion"):
        builtin_catalogue().extend(
            quantities={},
            units={"lab_point": UnitSpec("Temperature", scale=scale, offset=offset)},
        )


def test_rendering_is_deterministic(catalogue: Catalogue) -> None:
    assert render(catalogue, package="labquantities") == render(
        catalogue, package="labquantities"
    )


def _checker_comments(source: str) -> list[str]:
    return [
        token.string
        for token in tokenize.generate_tokens(io.StringIO(source).readline)
        if token.type == tokenize.COMMENT
        and token.string.startswith(("# mypy:", "# pyright:", "# pyrefly:", "# ty:"))
    ]


def _unminified(tree: ast.Module) -> ast.Module:
    """Undo minification's short names for ``overload`` and ``override``."""
    names = {"_o": "overload", "_v": "override"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            node.id = names.get(node.id, node.id)
        elif isinstance(node, ast.alias) and node.asname in names:
            node.asname = None
    return tree


def test_minifying_keeps_each_private_stub_module() -> None:
    sources = render(builtin_catalogue())
    private = [
        name
        for name in sources
        if name.startswith(("_products/", "_constants/")) or name == "_generated.pyi"
    ]
    assert len(private) > 1700
    for name in private:
        source = sources[name]
        minified = minify(source)
        assert len(minified) <= len(source)
        assert ast.dump(_unminified(ast.parse(minified))) == ast.dump(
            ast.parse(source)
        ), name
        assert _checker_comments(minified) == _checker_comments(source), name


def _git(*arguments: str, stdin: str = "") -> list[str]:
    result = subprocess.run(  # noqa: S603 -- fixed git commands, no shell
        ("git", *arguments),  # noqa: S607 -- whichever git runs the checkout
        cwd=REPOSITORY,
        input=stdin,
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.split("\0")[:-1]


def test_gitattributes_marks_exactly_the_generated_files() -> None:
    generated = {f"src/quantype/{name}" for name in render(builtin_catalogue())} | {
        "docs/reference/catalogue.md",
        "src/quantype/_internal/_codata.py",
    }
    paths = generated.union(_git("ls-files", "-z"))
    attributes = _git(
        "check-attr", "-z", "--stdin", "linguist-generated", stdin="\0".join(paths)
    )
    marked = {
        path
        for path, value in zip(attributes[::3], attributes[2::3], strict=True)
        if value == "set"
    }
    assert marked == generated


def test_checking_an_empty_directory_reports_every_file(tmp_path: Path) -> None:
    stale = generate(builtin_catalogue(), tmp_path, check=True)
    assert {"_generated.pyi", "products.py", "numpy.pyi"} <= set(stale)
    assert not any(tmp_path.iterdir())


def _missing(name: str) -> None:
    del name


def test_generation_needs_a_package_name_ruff_and_the_core_kinds(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="Expected a Python package name"):
        render(builtin_catalogue(), package="lab-quantities")
    alone = Catalogue(
        quantities={"Length": QuantitySpec((1, 0, 0, 0, 0, 0, 0, 0), "angstrom")},
        units={"angstrom": UnitSpec("Length")},
    )
    with pytest.raises(ValueError, match="combined builtin catalogue"):
        render(alone, package="lengths")
    monkeypatch.setattr(shutil, "which", _missing)
    with pytest.raises(RuntimeError, match="Ruff on PATH"):
        generate(builtin_catalogue(), tmp_path)
