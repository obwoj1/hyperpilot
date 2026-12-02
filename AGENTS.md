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
  distributions, and serialized into the LLM prompt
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
  registry_backends.py  where champions live: filesystem or MongoDB
  explain.py    Claude-backed explainer panel (Sonnet; never touches a trial)
  cli.py        python -m hyperpilot.cli
  search/       random · optuna_tpe · claude · gemini · hybrid, + prompts.py
  store/        mongo.py and local.py behind base.py
app/            Streamlit UI, Home.py + pages/
tests/          280 tests, all offline
```

## Commands

```bash
pytest                                    # 280 tests, no credentials needed
ruff check . && ruff format --check .     # CI runs exactly this
streamlit run app/main.py                 # the UI
python -m hyperpilot.cli run --help
python -m hyperpilot.cli compare --dataset adult --strategies random,optuna --trials 20
```

## Rules that are not obvious

- **Three splits, not two.** `train` tunes, `validation` drives the promotion
  gate, `test` is read once for reporting. Never let the gate touch `test` —
  that is what makes the published number honest.
- **The registry follows the store.** With a `MONGODB_URI` set, champions and
  fitted pipelines go to Mongo (GridFS for the artifacts, so a 700-tree forest
  still fits); without one, the filesystem. This is not a preference: the
  app's hosting wipes its disk on restart, so a filesystem registry there
  loses every shipped model. An explicit `Registry(root=...)` always means the
  filesystem, so tests and the CLI keep their isolation. Nothing migrates
  between backends, on purpose.
- **An uploaded table must be persisted before it is trained on.**
  `data.save_upload()` writes it to the store under an `upload-<slug>-<hash>`
  id, and `load_dataset()` resolves that id back to the *identical* split.
  Without this the promotion gate is a lie for uploads: a challenger submitted
  later could not be scored on the same held-out rows as the champion it
  claims to beat. Resolve uploads from the store the caller passed, never the
  ambient one — `run_study` and `Registry.submit` both thread it through.
- **Never credit the LLM for a random result.** If the LLM call fails or no key
  is set, the trial is a random draw labelled `<provider>:fallback-random` and
  counted in `advisor_stats`. Keep that labelling intact. A run whose
  `fallback_random` is above zero is not evidence about the LLM arm — it is a
  blend, and must be reported as one. This caught a quota outage that would
  otherwise have been published as a result.
- **Treat model output as hostile.** `spaces.coerce_params()` clips, casts and
  drops. Raw LLM output must never reach an estimator unvalidated.
- **Degrade, never crash.** No `MONGODB_URI` → local JSONL store. No
  `ANTHROPIC_API_KEY` / `GEMINI_API_KEY` → random fallback. A rate limit is
  retried with backoff (`call_with_backoff` in `search/base.py`) and counted in
  `api_retries` before it is allowed to become a fallback. A failed trial is
  recorded and the loop continues. A search that dies on trial 14 of 20 has
  wasted the whole budget.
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
- **New store backend:** implement `ExperimentStore`, including the three
  dataset methods (`save_dataset` / `get_dataset` / `list_datasets` / `delete_dataset`); keep
  `test_store.py` and `test_uploaded_datasets.py` green.

## Settled, and how

- **Headline dataset: `kc1`.** Chosen by measured tuning headroom, not by vibes.
  `scripts/dataset_headroom.py` screened 14 candidates (`assets/results/headroom.csv`,
  `headroom-large.csv`); kc1 and madelon tied highest at 0.0222, and Adult —
  the previous pick — came in at 0.0029, which is noise. **Headroom near zero
  means no search strategy can be shown to beat another there**, so screening
  first is not optional. `electricity` (0.0104) is the second dataset.
- **Three seeds (472, 1, 2).** Enough to expose the variance that matters: on
  kc1, Optuna had the better average cost but failed outright on one seed.
  A single-seed table would have hidden that.

## Open questions

- Whether the kc1 reliability effect survives on a non-boosting family.
  The catalogue now spans six (boosting, two tree ensembles, an MLP, an
  SVM, logistic regression), so this is a run to do, not a thing to build.

## Don't

- Don't commit secrets, `artifacts/`, datasets or `.joblib` files.
- Don't quote the "40% faster / 60% more efficient" figures from the original
  concept doc. Nothing had been measured when they were written. Report what
  the comparison actually produces, including a negative result.
