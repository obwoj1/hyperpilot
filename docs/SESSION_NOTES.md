# Where the project stands

Written at the end of the first working session, so the next one — local, with a
different Claude, or just you in a week — doesn't start from nothing.

## What exists

A working scaffold. Not a finished project, and several decisions are still open
(see below). 80 tests pass offline with no API key and no database.

| Piece | State |
| :--- | :--- |
| Four search strategies | Implemented and running: `random`, `optuna`, `gemini`, `hybrid` |
| Study loop | Works end to end, persists every trial |
| Promotion gate + rollback | Works, with a test proving a worse model cannot be promoted |
| Streamlit UI | Five pages, verified running |
| MongoDB backend | Written, **never run against a real Atlas cluster** |
| Gemini advisor | Written and unit-tested against a stubbed client, **never run against the real API** |
| CI | GitHub Actions config written, **never executed** — no repo existed yet |

The last three rows are the important caveat: they are implemented and tested in
isolation, but nothing has touched a live credential. Expect friction the first
time someone wires in a real key.

## Decisions already made (and why)

- **Scoped out GKE, Vertex AI, Cloud Build, React, Cloud IAM** from the original
  concept doc. The deliverable is a live demo plus a reproducible result, and a
  Kubernetes cluster produces neither. A Dockerfile keeps that path open.
  Full reasoning in `docs/DECISIONS.md`.
- **Streamlit over React** — deployable free, same language as the model code.
- **Dropped the "40% faster / 60% more efficient" claims.** Nothing had been
  measured when those were written. Report what the comparison produces.
- **Three-way data split** so the deployment gate never touches the test split.

## Open threads — pick these up first

### 1. The dataset question is unresolved, and it is the biggest risk

The whole project rests on tuning actually moving the score. Early evidence says
it might not move much anywhere:

| Dataset | Default | Best of N random | Headroom |
| :--- | ---: | ---: | ---: |
| breast cancer | — | — | strategies separated by 0.0007 (noise) |
| credit-g | 0.7536 | 0.7574 | **0.0038** |
| phoneme | 0.9229 | 0.9259 | **0.0029** |
| kc1 | 0.7885 | 0.7899 | **0.0014** |

Those were short runs (4 random trials each) — treat them as a smell, not a
verdict. Run the real thing:

```bash
python scripts/dataset_headroom.py --trials 20
```

That sweeps ten candidates and writes `assets/results/headroom.csv`. **Pick the
dataset with the largest headroom.** Adult is the current README default and has
not been measured this way yet; it may well be a poor choice.

If nothing clears roughly 0.01 of headroom, the project needs a rethink — most
likely a model family that is more sensitive to its hyperparameters (a neural
net, or SVM with an RBF kernel) rather than a different dataset.

### 2. Nothing has run against a live Gemini key

`search/gemini.py` is fully unit-tested against a stub. Unknown until someone
tries it for real: whether the model reliably returns parseable JSON, how often
it proposes duplicates, and what it costs. Check `advisor_stats` after the first
live run — `fallback_random` must be 0 or that arm is contaminated.

### 3. The experiment has not been run

Needs: live key, a chosen dataset, 3 seeds × 25 trials × 4 strategies, mean
reported. `scripts/run_experiments.sh` does this and refuses to start without a key.

### 4. Never deployed

No live URL, no `assets/demo.gif`. `docs/DEPLOYMENT.md` has the steps.

## A bug worth remembering

`HistGradientBoostingClassifier` — the default model family — crashed on every
dataset with a categorical column, because one-hot encoding returned a sparse
matrix. All 74 tests passed anyway: every one of them ran on breast cancer,
which is entirely numeric. Fixed, and `tests/test_models.py` now has mixed-type
coverage via the `mixed_dataset` fixture.

The lesson is in the test suite now, but it is worth saying plainly: green tests
meant nothing, because they all exercised the same narrow path.
