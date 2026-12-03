---
name: quantype-typing
description: Maintain Quantype public stubs, operator overloads and static physical algebra across mypy, Pyright, Pyrefly and ty. Use for inferred-type errors, runtime/stub mismatches or positive and negative typing conformance.
---

# Quantype Typing

Parent: read [core physical semantics](../quantype-core/SKILL.md), including its
shared guidance.

## Find the owner of the signature

The API uses Python 3.12 generic syntax and `py.typed`, without a checker plugin
([ADR-002](../../../docs/decisions/ADR-002-generated-stubs-for-four-checkers.md)).
Quantity stubs are generic over storage `V` and unit system `S`; `S` is a
module-level `typing_extensions.TypeVar` bounded by `AnySystem` (the alias
`UnitSystem | NoSystem`) with `default=NoSystem` (PEP 695 cannot express
defaults before 3.13) and is invariant, so operands from two unit systems match
no overload. `codegen._render.adopting` widens each operand typed in `S` to also
take `NoSystem`, and adds an overload binding a `NoSystem` receiver to an
operand in any `T: AnySystem` (so a literal adopts an `[S: AnySystem]`
parameter), so a `NoSystem` operand adopts the other's system;
`quantype.numpy`'s same-kind functions get per-kind overloads (`same_kind`)
because checkers union a function's type variables. Each named kind's stub lives
in `_kinds/<Kind>.pyi` (Pyright's per-module complexity limit), with a runtime
re-export so stubtest still checks it. `NoSystem` is not a `UnitSystem`;
`Quantity.value` is the `_Value` descriptor in `core.pyi`, whose binding
overload requires `T: UnitSystem`, so all four checkers reject `.value` without
a system. Method-level parameters keep PEP 695 syntax. `core.py` is a dynamic
runtime dispatch boundary; adjacent `core.pyi` is its precise public contract.
`_internal/_unit.pyi` and `_internal/_math.pyi` are also handwritten. Quantity,
namespace and autodiff stubs are generated; see
[catalogue](../quantype-catalogue/SKILL.md) before changing those signatures.

Trace failures from the consumer expression to the selected overload and its
generating relation or template. Preserve:

- Named result kinds for declared operations and structural
  `Quantity[Mul/Div/Pow[...], V, S]` results for unlisted ones, with `S` passed
  through unchanged.
- Static rejection of mixed unit systems, including in functions generic over
  `[S: UnitSystem]`.
- Nominal separation of kinds with equal dimensions.
- Storage parameters: typed construction performs conversion; annotations are
  more than labels. Scalar/array operator overloads must preserve the existing
  storage contract: scaling (`scaling()` in `codegen/_render.py`) keeps storage
  for `_Scalar` operands, turns float storage into the operand's type for
  `_Numerical` arrays (anything with `__dlpack__`, which quantities lack), and
  keeps array storage. `__radd__` accepts `int` because `sum()` requires it;
  only zero works at runtime. `parse` is overloaded: a string gives float
  storage. A self-typed `cls` cannot type storage for a bare `Length.parse(...)`
  in pyright, so aliases do not select parse storage.
- Static rejection of incompatible addition/conversion, invalid helper inputs
  and missing constructor units.
- Bare constructors: `Quantity.__init__` overloads infer storage from `value: V`
  and never annotate `self`. mypy ignores explicit specialization
  (`Length[float, SI](...)`) when an `__init__` or `__new__` overload fixes the
  self or return type, and Pyrefly and ty reject class parameters in an
  `__init__` self type. Integers and lists therefore leave `V` open instead of
  claiming the float storage the unit gives them.
- Overload fallbacks after per-kind or protocol overloads must not also match
  named kinds: `qnp` fallbacks and named kinds' operator fallbacks
  (`unnamed_fallback`) take only structural `Mul`/`Div`/`Pow` kinds. An
  overlapping fallback makes Pyright infer `Any`, and ty `Unknown` for an
  operand without a system, whenever array storage has `Any` in its shape.
- A float `NoSystem` right operand in a declared product or quotient keeps
  the receiver's system, preserving array storage and promoting Python `int`
  storage to `float`. Direct overloads for `Catalogue.algebra` avoid relying
  on Pyright to solve a protocol member against a generic `S`.
  Keep the protocol path for other operands; see `docs/reference/systems.md`.

Generic left-operand fallback can hide a custom right operand's `__rmul__`.
`tests/typing/probes/extension_operators.py` documents this limitation and is
not a passing conformance fixture. For a supported extension, use a combined
generated catalogue instead of assuming subclass overloads alter the built-in
API.

## Verify the public contract

Use `assert_type` in `tests/typing/positive/` to specify the actual expected
result (these files are also executed by `tests/runtime/test_typing_probes.py`),
and marked expressions in `tests/typing/negative/invalid.py` to specify
rejection. Every negative line must end with `# error`;
`scripts/typecheck.py` checks that each checker reports every marked line. It
is not enough for a fixture to fail elsewhere.

`uv run just typecheck` runs ty, Pyrefly, both mypy parsers, and Pyright on the
project, negative conformance, and a generated consumer; `uv run just stubcheck`
runs runtime/stub agreement via stubtest. See
[checks](../quantype/references/checks.md) for environment details and running
one checker. A one-checker pass does not establish the supported static
contract.

`tests/typing/stubtest_allowlist.txt` contains intentional runtime/stub
differences. Diagnose a new mismatch before changing the allowlist; use a narrow
justified entry only for an intentional difference.

Generated API changes also need `tests/typing/test_generated_consumer.py`, whose
isolated `consumer.py` exercises all four checkers. Include corresponding
runtime behavior when changing algebra so checker acceptance cannot hide a
runtime disagreement.
