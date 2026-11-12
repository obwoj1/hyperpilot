# Contributing

## Branches

```
feature/<short-description>    new functionality
fix/<short-description>        bug fixes
docs/<short-description>       documentation only
exp/<short-description>        experiment runs and results
```

Branch from `main`, keep branches short-lived, and rebase rather than merge
`main` into your branch.

```bash
git checkout main
git pull origin main
git checkout -b feature/gemini-temperature-sweep
```

## Commits

Write what changed and why, in the imperative:

```
Add fold-std to the Gemini prompt history

TPE already accounts for variance implicitly. Giving the LLM the
fold-to-fold std lets it prefer stable configurations too.
```

Avoid `wip`, `fix`, `update`, and `asdf`. Commit often enough that a bad day can
be reverted in pieces.

## Before you open a PR

```bash
ruff check . && ruff format --check .
pytest
```

CI runs exactly this plus a smoke study, so a green local run means a green PR.

## Review

* One approval required, from someone other than the author. Once the team has
  divided up the areas in [`TEAM.md`](TEAM.md), that approval should come from
  whoever covers the area you touched.
* Review within one day — a blocked teammate is worse than an imperfect merge.
* Reviewers: run the branch. "LGTM" without running it is not a review.

## Adding things

**A new model family:** add its space to `SEARCH_SPACES` in `spaces.py`, a branch
in `build_estimator` in `models.py`, and nothing else — every strategy, the UI
and the CLI pick it up automatically. The parametrized tests will cover it.

**A new search strategy:** subclass `Advisor` in `search/`, implement `suggest()`
and optionally `observe()`, register it in `STRATEGIES`. The shared tests in
`tests/test_search.py` run against every registered strategy.

**A new store backend:** implement `ExperimentStore` in `store/`. Keep
`tests/test_store.py` passing against it.

## Never commit

Secrets (`.env`, service-account JSON, connection strings with passwords),
dataset dumps, `.joblib` artifacts, or anything in `artifacts/`. If a key is
ever committed, **rotate it** — rewriting history is not enough, it is already
in someone's clone.
