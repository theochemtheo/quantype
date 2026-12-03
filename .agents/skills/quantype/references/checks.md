# Development and conformance checks

Run commands from the repository root. Consult `justfile`, `pyproject.toml`,
`docs/contributing/development.md`, and `.github/workflows/test.yml` for current
definitions.

## Environment

The project requires Python 3.12 or later and uses `uv`. `uv sync --all-extras`
installs development tools plus JAX and Torch. Core-only work can use `uv sync`;
unavailable optional backends skip their tests. The `just test`,
`just typecheck`, and `just lint` recipes request all extras, so they can change
the environment or require downloads. Select commands appropriate to the
available environment and report skipped coverage.

## Choose checks by the affected contract

| Change | Useful validation |
| --- | --- |
| Runtime arithmetic or units | `uv run pytest tests/runtime/test_core.py tests/runtime/test_refactor.py` |
| Registry or generator | `uv run scripts/generate.py`, then `uv run scripts/generate.py --check`; `uv run pytest tests/runtime/test_codegen*.py tests/runtime/test_generated_package.py` |
| Public signatures or inferred algebra | `uv run just typecheck` and `uv run just stubcheck`; generated API changes also need generator freshness and codegen tests |
| Constructors or storage dispatch | `uv run pytest tests/runtime/test_refactor.py tests/runtime/test_binary_failures.py` |
| JAX, Torch or import behavior | Relevant `test_autodiff.py` or `test_torch.py`, plus `test_optional_backends.py` and `test_refactor.py` |
| JSON/Pydantic/archive behavior | `uv run pytest tests/runtime/test_validation.py tests/runtime/test_binary_failures.py tests/runtime/test_refactor.py` |
| Documentation, examples, or site tooling | `uv run --all-extras just docs-check`; use `uv run --no-default-groups --group test pytest README.md docs -rs` for examples without the site builder; see the [documentation skill](../../quantype-docs/SKILL.md) for review gates |
| Cross-cutting package change | `uv run just check-generated`, `uv run just typecheck`, `uv run just stubcheck`, `uv run just test`, `uv run just lint`; `uv build` for packaging changes |

## Static conformance

`uv run just typecheck` runs `scripts/typecheck.py`, which takes each of ty,
Pyrefly, both mypy parsers (`mypy-standard`, `mypy-native`), and Pyright through
the project, the negative fixture, and a generated consumer. Name checkers to
run a subset: `uv run just typecheck ty pyrefly`. `uv run just stubcheck` runs
mypy stubtest with `tests/typing/stubtest_allowlist.txt`.
`uv run just typecheck-floors` runs `typecheck.py --contract` with each checker
at the lower bound of the `checkers` group: the positive typing tests replace
the project check, because older checkers report quantype's own source
differently without affecting users.

Positive contracts use `assert_type` in `tests/typing/positive/`. Each invalid
expression in `tests/typing/negative/invalid.py` ends with `# error`; the
negative runner requires every checker to report each marked line, not merely
exit unsuccessfully. `tests/typing/probes/extension_operators.py` is an
investigation fixture with a known operator-fallback limitation, outside the
passing contract.

The script gives each mypy parser its own cache and places parallel workers' IPC
files under `.mypy_cache`. mypy 2.4 uses the native parser whenever it runs
workers, so `mypy-standard` runs without them; calling mypy directly with
`--no-native-parser` and the configured `num_workers` checks nothing new.
`tests/typing/test_generated_consumer.py` checks consumers of an isolated
generated project; a missing checker fails it. The runtime suite doesn't collect
it, so run it through `just typecheck`.

## Wider checks

`uv run just lint` checks Just formatting, Ruff lint/format, TOML
formatting/validation, Markdown lint and wrapping (rumdl), hook configuration
and offline workflow lint. `uv run just lint --fix` rewraps Markdown.
`uv run just setup` also installs Git hooks; use it when hook installation is
requested, not merely to validate a change.

CI additionally tests core-only, JAX-only, Torch-only and minimum core
dependency environments. A successful all-extras run alone does not establish
optional dependency isolation or compatibility with minimum versions. Use the
relevant existing isolation tests and describe coverage limits instead of
claiming those environments were tested locally.

## Review added comments

Before committing, list the comment lines the branch adds with
`git diff origin/main -- '*.py' '*.pyi' | grep -E '^\+.*#'`. Keep each only if
it meets the comment rule in [AGENTS.md](../../../../AGENTS.md); no linter
checks this.
