# Releasing

A release is cut by pushing a version tag. The `release.yml` workflow then
builds the wheel and sdist, publishes them to PyPI through trusted publishing
with a SLSA provenance and a publish attestation for each file, and creates the
GitHub Release, with notes from this version's `CHANGELOG.md`
section and the built artifacts attached. The tag is the only manual trigger.

## Steps

1. Open a release PR that:
   - bumps the version in `pyproject.toml` (`uv version X.Y.Z` also refreshes
     `uv.lock`);
   - adds a `CHANGELOG.md` section under a `## [X.Y.Z] - YYYY-MM-DD` heading,
     with a matching link reference at the foot of the file.
2. Preview the release notes: `scripts/changelog-section.sh X.Y.Z`. Each entry
   should end with its pull request link.
3. Merge the PR.
4. Tag and push: `git tag vX.Y.Z && git push origin vX.Y.Z`.

The workflow refuses a tag that does not match the version in `pyproject.toml`.

## Prerequisites

PyPI trusted publishing must be configured for the `quantype` project with
owner `theochemtheo`, repository `quantype`, workflow `release.yml`, and
environment `pypi`.

## Versioning

quantype follows [Semantic Versioning](https://semver.org) as
[ADR-016](docs/decisions/ADR-016-compatibility-policy.md) applies it to inferred
types, application catalogues, wire formats, CODATA editions, Python versions,
and type checkers. Before 1.0.0, a minor release may make breaking changes.

A minor release's `CHANGELOG.md` section must name:

- each narrowed inferred type, old and new, with the `quantype.products` class
  it removes and how to update an annotation;
- whether application catalogues must be regenerated, at the top of the
  section;
- each built-in kind, unit, and relation added, since one can collide with an
  application catalogue's definition;
- each raised checker floor and each Python version no longer supported.
