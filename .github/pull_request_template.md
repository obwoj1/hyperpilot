## What this changes

<!-- One or two sentences. What is different after this merges? -->

## Why

<!-- The problem, not the solution. Link an issue or a line in docs/TEAM.md. -->

## How to check it

<!-- The exact commands a reviewer should run. Reviewers: actually run them. -->

```bash
pytest
```

## Checklist

- [ ] `pytest` passes locally
- [ ] `ruff check . && ruff format --check .` passes
- [ ] Tests added or updated for the behaviour I changed
- [ ] No secrets, datasets, or `artifacts/` files in the diff
- [ ] Reviewer requested from the owner of this area (see `docs/TEAM.md`)
