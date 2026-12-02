# Architecture

Where each concern lives, which files are generated, and which tests cover them.
Paths are relative to the repository root. The reasons behind the structure are
in
[decisions](https://github.com/theochemtheo/quantype/tree/main/docs/decisions).

| Concern | Authoritative source | Relevant checks |
| --- | --- | --- |
| Built-in kinds, dimensions, conversions, relations and powers | `src/quantype/_internal/_registry.py` | `test_core.py`, `test_refactor.py`, `test_codegen.py` |
| Catalogue definition validation and immutable extension | `src/quantype/catalogue.py` | `test_codegen.py` |
| Source rendering and formatted write/check | `src/quantype/codegen/_render.py`, `_package.py`, `__init__.py`; `scripts/generate.py` | `test_codegen.py`, `test_codegen_freshness.py`, `scripts/generate.py --check` |
| Runtime semantic identities and expression trees | `src/quantype/_internal/_semantics.py` | `test_core.py`, `test_validation.py` |
| Naming products by their factors ([ADR-005](https://github.com/theochemtheo/quantype/blob/main/docs/decisions/ADR-005-products-named-by-factors.md), [ADR-006](https://github.com/theochemtheo/quantype/blob/main/docs/decisions/ADR-006-protocol-dispatch-for-product-stubs.md), [ADR-011](https://github.com/theochemtheo/quantype/blob/main/docs/decisions/ADR-011-constant-product-classes.md)) | `src/quantype/codegen/_table.py` (the table), `codegen/_products.py` (product stubs and `products.py`), `_internal/_products.py` (runtime product classes), `_internal/_semantics.py` (lookups) | `test_naming_table.py`, `tests/typing/positive/products.py` |
| CODATA editions ([ADR-009](https://github.com/theochemtheo/quantype/blob/main/docs/decisions/ADR-009-vendored-codata-one-edition-per-process.md)) | `src/quantype/codata.py`; generated `_internal/_codata.py` | `test_codata.py` |
| Quantity wrapping, operators and reductions | `src/quantype/core.py`; handwritten `core.pyi` | `test_core.py`, `test_refactor.py`, typing fixtures |
| Unit definitions and catalogue lookup | `src/quantype/_internal/_unit.py`; handwritten `_unit.pyi` | `test_core.py`, `test_validation.py` |
| Unit lookup by name, alias, or symbol (`unit_named`, `parse`) | `src/quantype/_internal/_lookup.py` | `test_unit_lookup.py`, `test_validation.py` |
| Unit systems, `NoSystem`, derived units, range checks | `src/quantype/_internal/_systems.py`; public `systems.py` | `test_systems.py`, `test_scenarios.py`, typing fixtures |
| Storage units without a system: composed units, their names and parsing, `simplified()` ([ADR-014](https://github.com/theochemtheo/quantype/blob/main/docs/decisions/ADR-014-opt-in-unit-system.md)) | `src/quantype/_internal/_storage_units.py` | `test_core.py`, `test_quantities.py`, `test_numpy.py` |
| Typed constructors and backend conversion | `src/quantype/_internal/_construction.py`, `_storage.py` | `test_refactor.py`, `test_binary_failures.py` |
| NumPy functions and dispatch | `src/quantype/_internal/_numpy.py` (unit rules, backend namespaces, `UFUNCS`/`FUNCTIONS`/Torch names); generated `numpy.py`/`numpy.pyi` per catalogue; `Quantity.__array_ufunc__`/`__array_function__`/`__torch_function__` | `test_numpy.py`, `test_scenarios_jax.py`, `test_torch.py` |
| JSON, archive and Pydantic boundaries | `src/quantype/serialization.py`, `_internal/_validation.py` | `test_validation.py`, `test_binary_failures.py`, `test_refactor.py` |
| Reading quantity annotations (`quantity_type`) | `src/quantype/typing.py`; parsing in `_internal/_construction.py` | `test_annotations.py`, `tests/typing/positive/annotations.py` |
| NumPy forms of quantity types (`to_numpy`, `SupportsToNumpy`; [ADR-015](https://github.com/theochemtheo/quantype/blob/main/docs/decisions/ADR-015-storage-forms-are-plain-methods.md)) | `core.py` and `core.pyi`; generated per class by `codegen/_render.py` and `codegen/_products.py`; protocol in `src/quantype/typing.py` | `test_storage_guarantees.py`, `tests/typing/positive/storage.py` |
| Optional differentiation | `src/quantype/_internal/_jax.py`, `_torch.py`, re-exported by `ujax.py`, `utorch.py`; generated adjacent stubs | `test_autodiff.py`, `test_torch.py`, `test_optional_backends.py` |
| Application-catalogue runtime binding | `src/quantype/_internal/_runtime_catalogue.py`, `codegen/_package.py` | `test_generated_package.py`, `tests/typing/test_generated_consumer.py`, and `tests/fixtures/generated_catalogue/` |
| Public imports | `src/quantype/__init__.py` | stubtest, positive typing, runtime imports |

Test filenames in the table live under `tests/runtime/` unless a full path is
given.

## Generated versus handwritten

For the built-in package, `scripts/generate.py` uses `builtin_catalogue()` and
the public generator. The renderer owns `kinds.py`, `_generated.py`,
`_generated.pyi`, `units.py`, `units.pyi`, `numpy.py`, `numpy.pyi`,
`products.py`, `products.pyi`, `ujax.pyi`, `utorch.pyi`, the `_products/` and
`_constants/` stub folders, and `_kinds/`, which holds each named kind's stub
and a runtime module that re-exports its class, removing modules there that it
no longer renders. Inspect `render(...)` for the current output set. Handwritten
`core.pyi`, `constants.pyi` and `_internal/_unit.pyi` must be maintained
alongside their implementations. `scripts/generate_codata.py` and
`scripts/generate_docs.py` produce `_internal/_codata.py` and
`docs/reference/catalogue.md`. `.gitattributes` marks these outputs
`linguist-generated`, and `test_codegen.py` fails until a new output has a
matching line.

Adding a built-in quantity may also require a handwritten top-level export in
`src/quantype/__init__.py`. Generation does not update that file for the
built-in package.

External generation emits a combined, separate nominal API with its own package
scaffolding. `RuntimeCatalogue` binds its identities to shared internal lookup
tables; it does not make those identities equal to the built-in kinds. Custom
unit definitions for an existing kind instead remain explicit objects supplied
at decoding boundaries.

## Imports and numerical boundaries

`unit_specs()` lazily resolves and caches conversion constants from the vendored
CODATA table in `_internal/_codata.py` (generated by
`scripts/generate_codata.py`). Public unit lookup is also lazy. Moving heavy
imports into these modules' top level can break the base-import contract.

On Python 3.15, a module's `__lazy_modules__` defers imports it does not use
while executing: NumPy in `serialization`, `testing`, and
`_internal/_validation`, `json` in `serialization`, torch in `_internal/_torch`,
and codegen's process and file helpers. Older interpreters ignore the list.
Imports inside `try` stay eager, so `utorch` finds torch with `find_spec` before
importing its adapter. The package root stays eager, because importing
`_generated` registers the class that core looks up for each kind. Ruff's TID255
flags a listed module used at module level, and
`tests/runtime/test_lazy_imports.py` checks the deferrals on 3.15.

Several threads can reach a lazy table, class, or unit at once, with or without
the GIL. Product tables load by catalogue under Python's module import lock.
Pair and constant classes are created under `CREATION_LOCK`; a pair class is
published only after its registration hooks finish. Lazy units and constants
can be constructed concurrently, but every thread gets the first published
object.

Construction converts storage into the requested type, and units into the
target system; without a system, it keeps the input unit as the storage unit.
`_wrap`, `from_value`, and `from_magnitude` preserve raw objects already in a
system's units or a named unit. Arithmetic uses backend operators. `host_array`
intentionally detaches and transfers only at serialization. A change spanning
these boundaries needs checks for both values and the relevant graph, dtype or
storage behavior.
