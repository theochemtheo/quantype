setup:
    uv sync --all-extras
    uv run --all-extras prek install --prepare-hooks

lint fix="":
    uv run --all-extras just --fmt {{ if fix != "--fix" { "--check" } else { "" } }} .
    uv run --all-extras ruff check {{ fix }} .
    uv run --all-extras ruff format {{ if fix == "--fix" { "" } else { "--check" } }} .
    uv run --all-extras tombi {{ if fix == "--fix" { "fmt" } else { "check" } }} .
    uv run --all-extras rumdl {{ if fix == "--fix" { "fmt" } else { "check" } }} .
    uv run --all-extras prek validate-config prek.toml
    uv run --all-extras zizmor --offline .

format:
    uv run --all-extras just --fmt .
    uv run --all-extras ruff format .
    uv run --all-extras tombi fmt .
    uv run --all-extras rumdl fmt .

# Optionally name checkers: ty, pyrefly, mypy-standard, mypy-native, pyright
typecheck *checkers:
    uv run --all-extras scripts/typecheck.py {{ checkers }}

# The typing contract with each checker at its floor in the checkers group
typecheck-floors *checkers:
    uv run --all-extras --with "$(uv run --no-sync scripts/checker_floors.py)" scripts/typecheck.py --contract {{ checkers }}

# Runtime/stub agreement via stubtest; slower, so separate from typecheck
stubcheck:
    uv run --all-extras python -m mypy.stubtest quantype --allowlist tests/typing/stubtest_allowlist.txt

generate:
    uv run scripts/generate_codata.py
    uv run scripts/generate.py
    uv run scripts/generate_docs.py

check-generated:
    uv run scripts/generate_codata.py --check
    uv run scripts/generate.py --check
    uv run scripts/generate_docs.py --check

test:
    uv run --all-extras pytest tests/runtime README.md docs -n auto --dist=loadfile

coverage:
    uv sync --all-extras
    bash scripts/coverage.sh

docs-serve:
    uv run --locked --group docs zensical serve --open

docs-test:
    uv run --locked --no-default-groups --group test pytest README.md docs -rs

docs-build:
    uv run --locked --group docs zensical build --strict --clean

docs-check: docs-test
    uv run --locked scripts/generate_docs.py --check
    uv run --locked just docs-build
    uv run --locked --group docs python scripts/check_site.py

docs-preview: docs-build
    uv run --locked --group docs python scripts/docs.py
