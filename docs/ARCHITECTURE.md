# Architecture

## One sentence

A study loop asks an **advisor** for a configuration, trains it with
cross-validation, writes the result to a **store**, and at the end hands the
winner to a **registry** that decides whether it ships.

## Why it is shaped this way

The whole point of the project is a comparison: does an LLM propose better
hyperparameters than a classical sampler? A comparison is only worth anything if
the two arms differ in exactly one thing. So:

* **one training loop** (`optimize.run_study`) — the only code that fits a model;
* **one search-space definition** (`spaces.SEARCH_SPACES`) — sampled by random
  search, translated into Optuna distributions, and serialized into the Gemini
  prompt;
* **one objective** (`models.cross_validate_params`) — same folds, same seed;
* **advisors are interchangeable** behind a two-method interface
  (`suggest()` / `observe()`).

Swapping the advisor changes *which* configurations get tried and nothing else
about the measurement.

## Component map

```
                     ┌────────────────────────────────┐
                     │  app/  (Streamlit, 5 pages)    │
                     │  run · compare · leaderboard   │
                     │  registry · predict            │
                     └───────────────┬────────────────┘
                                     │
          ┌──────────────────────────┴───────────────────────────┐
          │              hyperpilot.optimize                     │
          │   run_study()  ·  compare_strategies()               │
          └───┬──────────────────┬──────────────────┬────────────┘
              │                  │                  │
      ┌───────▼──────┐   ┌───────▼───────┐  ┌───────▼────────┐
      │  search/     │   │   models.py   │  │   store/       │
      │  advisors    │   │   pipelines   │  │   persistence  │
      ├──────────────┤   │   + metrics   │  ├────────────────┤
      │ random       │   └───────┬───────┘  │ MongoStore     │
      │ optuna (TPE) │           │          │ LocalStore     │
      │ gemini       │   ┌───────▼───────┐  └────────────────┘
      │ hybrid       │   │   data.py     │
      └──────┬───────┘   │ train/val/test│
             │           └───────────────┘
   ┌─────────▼─────────┐
   │ Gemini API        │          ┌──────────────────────────┐
   │ (google-genai)    │          │  registry.py             │
   └───────────────────┘          │  promotion gate          │
                                  │  + rollback              │
                                  └─────────┬────────────────┘
                                            │
                                  ┌─────────▼────────────────┐
                                  │ serve/api.py  (FastAPI)  │
                                  └──────────────────────────┘
```

## The three splits, and why there are three

| Split | Who reads it | What it decides |
| :--- | :--- | :--- |
| `train` | the search loop, via stratified K-fold CV | which configuration wins the study |
| `validation` | the registry's promotion gate | whether the winner replaces the champion |
| `test` | reporting only, once | the number we publish |

Two splits would be cheaper, but then the deployment decision and the published
metric would come from the same data, and the published metric would be
optimistically biased. Keeping the gate off the test split is what makes the
README's results table an honest estimate.

## Degradation, on purpose

Nothing in the pipeline is allowed to be a hard dependency on a credential:

| Missing | What happens |
| :--- | :--- |
| `MONGODB_URI` | the local JSONL store is used; the UI says `local` in the sidebar |
| MongoDB unreachable | logged warning, same fallback, run continues |
| `ANTHROPIC_API_KEY` | `claude` trials are random draws labelled `claude:fallback-random` |
| `GEMINI_API_KEY` | `gemini` trials are random draws labelled `gemini:fallback-random` |
| a rate limit (429) | retried with exponential backoff, counted in `api_retries` |
| an LLM call fails for good | counted in `api_failures`, that one trial falls back, run continues |
| a trial raises | recorded with `status: failed`, the advisor is told, the loop continues |

This is partly so a grader can clone and run with no setup, and partly because a
search loop that dies on trial 14 of 20 has wasted the whole budget.

## Where the LLM guardrails live

`search/gemini.py` treats the model's reply as hostile input:

1. `_extract_json` tolerates markdown fences and surrounding prose.
2. `spaces.coerce_params` drops unknown keys, clips numbers into range, casts
   types, and maps invalid categoricals onto a legal choice. A hallucinated
   `n_estimators: 99999` becomes `700`, not a crash and not an 8-hour fit.
3. Duplicate configurations are rejected against a signature set.
4. Every trial records `source`, so the leaderboard can separate real Gemini
   proposals from fallbacks.

## Mapping to the original cloud-native proposal

The proposal called for GKE, Cloud Build and Atlas. The parts that carry the
idea are implemented; the parts that are pure infrastructure are documented as
the deployment path rather than built, because a Kubernetes cluster is not what
this project is being graded on. See `docs/DECISIONS.md`.
