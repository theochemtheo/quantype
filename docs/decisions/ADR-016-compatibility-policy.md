# Semantic versioning covers runtime behavior and inferred types

## Context and Problem Statement

From 1.0.0, quantype follows Semantic Versioning, so a breaking change needs a
major release. For most libraries, breaking means a removed name or a changed
result. quantype also promises static types: code that type-checks against one
release can fail against the next with no runtime change. Generated application
catalogues copy the built-in definitions, and the JSON and NPZ formats hold
built-in kind and unit names. Each kind of change needs a rule before 1.0.0.

## Considered Options

* Version runtime behavior and inferred types; allow narrower inferred types
  and catalogue regeneration in minor releases, announced in the changelog
* Version runtime behavior only, and treat static types as unversioned
* Make every change to an inferred type a major release

## Decision Outcome

Chosen option: "version runtime behavior and inferred types; allow narrowing in
minor releases", because a type gaining a name is what most improvements to the
catalogue look like, and holding each one back for a major release would freeze
the catalogue. Unversioned types would break the main promise
([ADR-002](ADR-002-generated-stubs-for-four-checkers.md)).

### Public API

The public API is the names in the `__all__` of each module without a leading
underscore, and the behavior and types the documentation gives them. A name a
public module holds without listing it, such as one it imports for its own use,
is private. Modules named with a leading underscore, such as
`quantype._internal`, `quantype._kinds`, and `quantype._products`, are private,
even where a public stub names one of their classes.

### Static types

* A major release is needed to widen an inferred type, to change a result from
  one named kind to another, or to stop accepting an argument.
* A minor release may narrow an inferred type, which here means only an unnamed
  product gaining a named kind. The product's class leaves `quantype.products`
  in the same release: when `Length * Pressure` gains a name, `LengthPressure`
  is removed rather than kept as an alias, so the product types stay those of
  unnamed products. The changelog gives the old type and the new type of each,
  and how to update an annotation that names the old one.
* Correcting a stub that disagrees with the runtime is a fix, even when it
  changes an inferred type.

### Application catalogues

A generated package belongs to the quantype minor release that generated it,
and a minor release may require regenerating it. The changelog says so at the
top of that release's section. Generated packages record the format they were
generated in, `quantype.catalogue.GENERATED_FORMAT`, and refuse to import under
a quantype that can't use it, naming the fix.

A minor release may add built-in kinds, units, and relations. `Catalogue.extend`
refuses to replace a definition, so an addition can collide with an
application's own; the changelog lists every addition, and the application
drops or renames its definition when it regenerates. The `quantype.catalogue`
and `quantype.codegen` APIs follow the same rules as the rest of the package.

### Wire formats

Every 1.x release reads the JSON and NPZ data any earlier 1.x release wrote with
built-in kinds and units. An older release need not read newer data, which can
name kinds or units it lacks. NPZ archives carry a format version; a new layout
increments it, and readers keep accepting the earlier versions. Unnamed
products have no wire form, so a narrowed type never changes how existing data
reads.

### Physical constants

Changing the default CODATA edition is a major release, because it changes
every built-in conversion factor without changing any code
([ADR-009](ADR-009-vendored-codata-one-edition-per-process.md)). Adding an
edition that a process selects with `codata.use()` or `QUANTYPE_CODATA` is a
minor release.

### Python versions

quantype follows [SPEC 0](https://scientific-python.org/specs/spec-0000/), which
recommends dropping a Python feature release three years after it comes out.
quantype may stop supporting a version outside that window in a minor release,
which the changelog announces; it doesn't have to drop one when the window
closes. Python 3.12's window closed on 2026-10-01, and 3.12 stays supported.

### Type checkers

The lower bounds of the `checkers` dependency group are the oldest supported
checker versions. CI checks the typing contract, meaning the positive typing
tests, the negative fixture, and a generated consumer, with each checker at its
floor as well as at the locked version. The floors are not runtime dependencies,
which would install all four checkers for every user and still miss the
checkers editors bundle.

The floors chosen on 2026-12-03, and why:

| Checker | Floor | Below it |
| --- | --- | --- |
| mypy | 2.2.0 | 2.1.0 leaves the system of `load_npz(path, name, Length[NDArray])` unsolved |
| Pyrefly | 1.1.0 | 1.0.0 misses division across unit systems |
| Pyright | 1.1.408 | No failure back to 1.1.402; 1.1.408 was the first release of 2026 |
| ty | 1.0.0 | Versions before 1.0 were not considered |

Raising a floor is a minor release that the changelog announces. A new checker
release that misreads the stubs is handled in the next quantype release that
can work around it; quantype doesn't promise that a checker release works on
the day it comes out.

### Consequences

* Good, because each change has a rule, and the changelog tells users which
  annotations to update and when to regenerate a catalogue.
* Good, because the catalogue can keep naming products in minor releases.
* Good, because the supported checker versions are tested rather than assumed.
* Bad, because a minor release can still fail a user's type check, through an
  annotation of the narrower type's old form or a container of it.
* Bad, because a minor release can make an application catalogue fail to
  regenerate until its owner removes a definition the built-ins now provide.
* Bad, because CI runs each checker twice, and the generated-package format
  check adds an import-time comparison.
