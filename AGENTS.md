# Agent guide

quantype puts a physical quantity's kind and unit system in its static type.
Generated stubs carry the kind algebra to mypy, Pyright, Pyrefly, and ty, with
no plugin, and the runtime enforces the same rules.

## Where to read

Each kind of information has one home. Link to it rather than restating it.

| Question | Read |
| --- | --- |
| Why is it built this way? | [Decisions](docs/decisions/), the [design notes](docs/design/) they cite, and [design principles](docs/contributing/design-principles.md) |
| Where does a concern live, and what is generated? | [Architecture](docs/contributing/architecture.md) |
| How do I change an area safely? | The [repository skill](.agents/skills/quantype/SKILL.md), which routes to one skill per area |
| Which checks should I run? | [Checks](.agents/skills/quantype/references/checks.md); setup and commands are in [development](docs/contributing/development.md) |
| What do users see? | The [README](README.md) and the [guides](docs/index.md) |

## Rules

- Generated files come from the catalogue and the renderers. Change those, run
  `uv run just generate`, and commit the output; `uv run just check-generated`
  fails on drift.
- Runtime behavior and static types agree. A change to either needs a runtime
  test and a typing test
  ([ADR-002](docs/decisions/ADR-002-generated-stubs-for-four-checkers.md)).
- Comment only what the code can't say: a non-obvious reason, constraint, or
  workaround. Don't restate the code or the assertion beside it, record
  history or provenance ("public since 0.1.0", ticket ids), or add banner
  labels; rename or split the code instead. Suppressions such as
  `# noqa: S603` and the `# error` markers in negative typing tests are fine
  ([design principles](docs/contributing/design-principles.md)).
- Prose uses American spelling, except "catalogue", which follows the API
  ([ADR-012](docs/decisions/ADR-012-american-spelling-except-catalogue.md)).
- Pull request and issue bodies keep each paragraph and list item on one line.
  GitHub renders their line breaks as typed, so a body wrapped at 80 columns
  looks ragged on the site. Follow the
  [templates](.github/pull_request_template.md) even when passing `--body`.
- A change that contradicts an accepted decision starts as a proposal in
  `docs/proposals/`; see [decisions](docs/decisions/README.md).
- `notes/`, where present, is local design history that git ignores and can't
  restore. Leave it alone, and scope formatters and fixers to
  `src tests scripts`.
