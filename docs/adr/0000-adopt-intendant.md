# ADR-0000: Adopt intendant

- **Status**: accepted
- **Date**: 2026-12-24
- **Stacks**: * (cross-cutting)

## Context

This repository is an iso-upstream fork: the MLX port lives in files next to the upstream ones,
which stay unmodified apart from the few exceptions listed in `AGENTS.md`. Its conventions (CI, commit messages, secret scan, decision
records) were implicit, or written only in `AGENTS.md`, and nothing checked them.

[intendant](https://github.com/dgrauet/intendant) provides a handbook of rules and an auditor
that reports the gaps.

## Decision

- Adopt intendant. `.intendant.toml` at the root declares the stack, the enforcement mode and
  the exemptions.
- Stack: `auto`. Upstream packages the project with `setup.py`, and the `python` stack adds
  packaging rules that would require changing upstream files.
- Mode: `advisory`. Findings are reported and block nothing.
- An exemption is allowed only when it follows from the nature of the fork, and it carries its
  reason. Other gaps stay visible in the audit until they are fixed.
- Rules never justify a change to an upstream file, except entries appended to `.gitignore`. The pre-commit hooks that rewrite files are
  therefore limited to the files of the port, while gitleaks covers the whole repository.
- Later ADRs are numbered from 0001.

## Consequences

- `intendant audit .` reports the gaps against the baseline.
- `docs/adr/` is the only tracked directory under `docs/`, which the upstream `.gitignore`
  ignores. The port itself stays documented in `MLX.md`.
- A new port file whose path does not match the `files` pattern in `.pre-commit-config.yaml` is
  not covered by the whitespace hooks until the pattern is extended.

## Alternatives considered

- Keep the conventions implicit. Rejected: the gaps would go unnoticed.
- Run the whitespace hooks on every file. Rejected: they could rewrite upstream files.

## Exit and review

- If intendant is no longer maintained, remove `.intendant.toml` and keep the standards by hand.
- If a later baseline breaks too many rules, stay on `version = "1"` and plan the migration.
