# brenn-acoustics — agent instructions

This file is orientation: what the repository is, how it builds, and what is
unusual about working in it. It holds no rules, no status and no lists of what
the tree contains, and nothing a reader would learn from the tree or from a
failing check. A change that does not fit that description does not go here.

## What this is

brenn-acoustics holds brenn's acoustics algorithms for microphone arrays: the
pieces of echo cancellation, beamforming and direction of arrival. They are
free of I/O and of hardware dependencies: nothing here reads or writes a
file, a device or the network, binds to another language or parses a command
line, tests included; a binding or a harness lives in the repository that
needs it. Tuning for a CPU or accelerator architecture is allowed; firmware
for a particular board is not. Charter and status: `README.md`. Read it
first.

- **Stages.** Stages follow `brenn_stage`'s protocol and can run on a
  microcontroller: no allocation per block, held by a no-allocation test.
- **Clocks.** Built for several clocks across devices: a frame is addressed by
  stream, epoch and index, glue handles several clocks, and each interface
  documents its clock assumptions. Vocabulary and conventions: `brenn_stage`'s
  module documentation.

## Boundaries

brenn-voice, brenn-pod, brenn-lab and brenn-pod-experiments depend on this
repository; it depends on none of them.

## Build

Bazel is the build; `make` targets are shorthands for `bazel` commands (see
Commands).

## Commands

| Command | What it does |
|---|---|
| `make check` | The gate: scrub kit check, fragment lint, build, the unit tests, rustfmt, clippy (warnings are errors), the Cargo manifest check, buildifier, tree scan |
| `make build` | Build every target |
| `make test` | Every test, without the lint aspect (the inner loop) |
| `make fix` | rustfmt and buildifier the tree in place |
| `make repin` | Regenerate the two gate tools' crate locks |
| `make todo-gather` | Fold `todo.d/` fragments into `TODO.md` |
| `make changes ARGS=...` | Run allthechanges: `ARGS="query"`, `ARGS="todo query"`, `ARGS="gather --version X.Y.Z --dry-run"` |
| `make setup` | Lay the scrub kit and wire git at `.githooks` (once per clone; `make check` fails until it has run) |
| `make scrub-tree` | Whole-tree secret sweep |
| `make clean` | Drop Bazel's outputs for this workspace |

## Changelog

Every user-visible change adds a fragment `changelog.d/<slug>.<section>.md`
(`added`, `changed`, `deprecated`, `removed`, `fixed`, `security`). Never edit
`CHANGELOG.md`; fragments are gathered at release.

## TODO system

Deferred work is a fragment `todo.d/<slug>.md` plus a `TODO(slug)` comment
where the work goes; never edit `TODO.md` directly. Finishing it deletes both.
