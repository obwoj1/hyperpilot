# HyperPilot — working notes for Claude

COSC 472 team project. Read this before changing anything.

## What this project is

An experiment, not a product. The claim under test:

> LLM-proposed hyperparameter configurations reach a given score in **fewer
> trials** than random search or Bayesian optimization alone.

Not "a better final score" — with enough budget everything converges. The metric
that matters is **trials to reach the baseline's best score**, reported by
`compare` as `to-baseline`.

## The one invariant

Four search strategies share **one** training loop, **one** search-space
definition, **one** objective and **one** data split. Swapping the advisor
changes *which* configurations get tried and nothing else about the measurement.
If you break that, the comparison stops meaning anything.

- one loop: `optimize.run_study()` — the only code that fits a model
- one space: `spaces.SEARCH_SPACES` — sampled by random, converted to Optuna
  distributions, and serialized into the Gemini prompt
- one objective: `models.cross_validate_params()`

## Layout

```
src/hyperpilot/
  config.py     env-driven settings, safe defaults
  data.py       dataset catalogue + three-way split
  spaces.py     search spaces, sampling, coercion
  models.py     pipelines, metrics, the CV objective
  optimize.py   the study loop
  registry.py   promotion gate + rollback
  cli.py        python -m hyperpilot.cli
  search/       random · optuna_tpe · claude · gemini · hybrid, + prompts.py
  store/        mongo.py and local.py behind base.py
app/            Streamlit UI, Home.py + pages/
tests/          88 tests, all offline
```

## Commands

```bash
pytest                                    # 88 tests, no credentials needed
ruff check . && ruff format --check .     # CI runs exactly this
streamlit run app/Home.py                 # the UI
python -m hyperpilot.cli run --help
python -m hyperpilot.cli compare --dataset adult --strategies random,optuna --trials 20
```

## Rules that are not obvious

- **Three splits, not two.** `train` tunes, `validation` drives the promotion
  gate, `test` is read once for reporting. Never let the gate touch `test` —
  that is what makes the published number honest.
- **Never credit the LLM for a random result.** If the Gemini call fails or no
  key is set, the trial is a random draw labelled `claude:fallback-random` and
  counted in `advisor_stats`. Keep that labelling intact.
- **Treat model output as hostile.** `spaces.coerce_params()` clips, casts and
  drops. Raw LLM output must never reach an estimator unvalidated.
- **Degrade, never crash.** No `MONGODB_URI` → local JSONL store. No
  `GEMINI_API_KEY` → random fallback. A failed trial is recorded and the loop
  continues. A search that dies on trial 14 of 20 has wasted the whole budget.
- **`preprocessor` output must stay dense.** `HistGradientBoostingClassifier`
  rejects sparse input; `OneHotEncoder` needs `sparse_output=False`. This bug
  shipped once already — see `tests/test_models.py` mixed-type tests.
- **Test against mixed numeric/categorical data.** The bundled breast-cancer
  dataset is all-numeric and hid the bug above. Use the `mixed_dataset` fixture.

## Extending

- **New model family:** add to `SEARCH_SPACES` and a branch in
  `build_estimator`. Everything else picks it up; parametrized tests cover it.
- **New strategy:** subclass `Advisor`, implement `suggest()`, register in
  `STRATEGIES`. Shared tests run against every registered strategy.
- **New store backend:** implement `ExperimentStore`; keep `test_store.py` green.

## Open questions the team has not settled

- Which dataset is the headline. Breast cancer is saturated (~0.99 AUC, gap
  between strategies measured at 0.0007 — noise). Adult is the current pick but
  tuning may not move it much either; a "tuning headroom" measurement across
  candidates was started and not finished.
- Whether to add a second model family so results are not boosting-specific.
- How many seeds is convincing. Three is the current plan.

## Don't

- Don't commit secrets, `artifacts/`, datasets or `.joblib` files.
- Don't quote the "40% faster / 60% more efficient" figures from the original
  concept doc. Nothing had been measured when they were written. Report what
  the comparison actually produces, including a negative result.
