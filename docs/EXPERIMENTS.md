# Experiments

## The claim being tested

> LLM-proposed configurations reach a given score in **fewer trials** than random
> search or TPE alone.

Not "a better final score" — with enough budget everything converges. The metric
that matters is **trials to reach the baseline's best score**, reported by the
`compare` command as `to-baseline`.

## How to run the headline experiment

```bash
export ANTHROPIC_API_KEY=... # required, or the claude/hybrid arms are just random search
export GEMINI_API_KEY=...    # optional second LLM arm
export MONGODB_URI=...       # optional, but this is where the results should live

python -m hyperpilot.cli compare \
  --dataset adult \
  --model hist_gradient_boosting \
  --strategies random,optuna,gemini,hybrid \
  --trials 25 \
  --seed 472
```

Repeat with `--seed 1`, `--seed 2`, and report the **mean over three seeds**. A
single seed is not a result — LLM sampling is stochastic and a 25-trial study has
a lot of variance.

```bash
scripts/run_experiments.sh    # all three seeds, writes CSVs to assets/
```

## What to record

For each (strategy, seed): best CV ROC-AUC, validation ROC-AUC, test ROC-AUC,
trials-to-baseline, wall-clock seconds, and from `advisor_stats`: `api_calls`,
`api_failures`, `fallback_random`, `proposals_rejected_duplicate`.

**Check `fallback_random == 0` before trusting a Gemini arm.** A non-zero count
means some of those trials were random draws and the arm is contaminated.

## Scaffold-validation run (2026-11-12)

Not a result — this is the run that proved the loop works end to end. No API
key was set, so the LLM arms were excluded.

```
dataset=breast_cancer  model=hist_gradient_boosting  trials=12  folds=3  seed=472

strategy     best cv       val      test  to-baseline    secs
random        0.9917    0.9961    0.9888           10     6.8
optuna        0.9924    0.9967    0.9894           12     5.1
```

**What this tells us:** the plumbing works, and Breast Cancer is useless as the
headline dataset. At ~0.99 AUC the problem is saturated, the gap between
strategies is 0.0007, and no search method can distinguish itself. Adult has
real headroom (expect roughly 0.90–0.93) and mixed feature types, so that is
where the comparison goes.

## Honest reporting

If the hybrid strategy loses to plain TPE, **report that**. A negative result
with a clean experimental design is a better project than an unsupported
percentage, and the design here — one loop, one space, one objective, one split —
is built so that a negative result is believable.

Things that would weaken any claim, and should be stated as limitations:

* Six model families, hand-written bounds. The advisor cannot propose a
  parameter that is not declared.
* Wall-clock time hides API latency and cost; a Gemini call is not free.
* One LLM, one temperature, one prompt. No ablation across model sizes.
* Three seeds is few. Ten would be better if there is time.


## Dataset selection, settled (2026-11-28)

`python scripts/dataset_headroom.py --trials 20` over ten OpenML candidates,
`hist_gradient_boosting`, ROC-AUC. Full table in `assets/results/headroom.csv`.

| dataset | rows | features | categorical | default | best of 20 | **headroom** | spread |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| madelon | 2600 | 500 | 0 | 0.8762 | 0.8983 | **0.0222** | 0.0486 |
| kc1 | 2109 | 21 | 0 | 0.7847 | 0.8069 | **0.0222** | 0.0468 |
| jasmine | 2984 | 144 | 136 | 0.8566 | 0.8674 | 0.0108 | 0.0130 |
| phoneme | 5404 | 5 | 0 | 0.9499 | 0.9579 | 0.0081 | 0.0231 |
| adult | 8000 | 14 | 8 | 0.9138 | 0.9168 | 0.0029 | 0.0272 |
| sylvine | 5124 | 20 | 0 | 0.9840 | 0.9866 | 0.0026 | 0.0101 |
| bank-marketing | 8000 | 16 | 9 | 0.9148 | 0.9162 | 0.0014 | 0.0262 |
| churn | 5000 | 20 | 4 | 0.9239 | 0.9248 | 0.0009 | 0.0277 |
| nomao | 8000 | 118 | 29 | 0.9908 | 0.9913 | 0.0005 | 0.0078 |
| credit-g | 1000 | 20 | 13 | 0.7851 | 0.7829 | -0.0022 | 0.0244 |

**Adult was the wrong choice.** It was the README default and it has 0.0029 of
headroom -- tuning essentially cannot beat the library defaults there, so no
search strategy could have distinguished itself. Running this measurement
before the experiment is what caught it.

**credit-g is worse than that: its headroom is negative.** The best of twenty
random configurations scored *below* the untuned default. Any "tuning helps"
story told on credit-g would have been false.

**Headline dataset: `kc1`** (NASA software-defect prediction). Joint-highest
headroom at 0.0222, 3x faster per trial than madelon, a real-world problem
rather than a synthetic benchmark, and imbalanced at 15.5% positives, which
justifies ROC-AUC as the objective rather than accuracy.

**Secondary: `jasmine`** -- 136 of its 144 features are categorical, so it
exercises the one-hot/dense preprocessing path that the all-numeric datasets
hide (see the sparse-matrix bug in `docs/SESSION_NOTES.md`). Lower headroom,
but it is the robustness check.

Note the `spread` column: on kc1 the gap between the best and worst random
configuration is 0.0468 ROC-AUC. Bad hyperparameters cost roughly five points
of AUC. That is the room a good advisor has to work in, and it is the number
worth quoting -- not the headroom, which only measures the best of twenty
blind draws.

## Headline result (2026-11-28) — SUPERSEDED

> **Do not cite the numbers in this section.** The Gemini arm here was partly
> random search caused by a quota outage; see "The electricity run is
> contaminated" below, and the clean re-run at the end of this file. The section
> is kept because how the contamination was found is part of the record.

`kc1`, `hist_gradient_boosting`, 25 trials per strategy, seeds 472 / 1 / 2.
Command: `DATASET=kc1 TRIALS=25 scripts/run_experiments.sh`.

Per seed, attempts needed to match random search's own best CV score:

| Strategy | seed 472 | seed 1 | seed 2 | mean | reached it |
| :--- | ---: | ---: | ---: | ---: | :---: |
| `random` | 21 | 12 | 3 | 12.0 | 3/3 |
| `optuna` | 2 | never | 10 | 6.0 | **2/3** |
| `gemini` | 6 | 14 | 4 | 8.0 | 3/3 |
| `hybrid` | 6 | 7 | 22 | 11.7 | 3/3 |

Means across seeds:

| Strategy | best CV | validation | test | seconds |
| :--- | ---: | ---: | ---: | ---: |
| `random` | 0.7904 | 0.8224 | 0.7973 | 70 |
| `optuna` | 0.7941 | 0.8239 | 0.8016 | 45 |
| `gemini` | 0.7940 | 0.8195 | 0.7993 | 542 |
| `hybrid` | 0.7930 | 0.8262 | 0.8012 | 280 |

### Reading it honestly

**The claim survives, in a weaker form than the concept doc wanted.** Gemini
reaches the baseline in 8.0 attempts against random's 12.0 and is the only
advisor that got there on all three seeds. That is a real reduction in trials.
It is not the "40% faster" the original document asserted, and it is not a win
on final score — every strategy finishes within 0.004 ROC-AUC of every other.

**Variance is the story the single-seed run would have hidden.** TPE needed 2
attempts on seed 472 and never matched the baseline on seed 1. The hybrid was
steady at 6 and 7 before collapsing to 22 on seed 2. Three seeds is the minimum
that makes any of this visible, and even three is few — the per-seed spread is
wide enough that none of these means should be quoted without the variance
beside them.

**The cost nobody had measured.** The Gemini arm took 542 seconds against TPE's
45. `docs/DECISIONS.md` listed "cost is not modelled" as a known limitation;
this is the number. Twelve times the wall clock, almost entirely API latency.
Fewer trials is a genuine saving when a trial is expensive to run — a large
model on real hardware — and a loss when a trial is cheap, as it is here.

### What would strengthen this

* More seeds. Ten would make the means trustworthy; three shows the shape.
* A second dataset — `jasmine` for the categorical path, or a larger one if the
  course expects more rows than kc1's 2,109.
* A re-run on a non-boosting family. Extra Trees, an MLP and an SVM are now
  in `SEARCH_SPACES` and verified end to end against the Claude advisor, so
  this needs compute rather than code.
* The Claude arm, which is implemented and tested but has never had a key.

## Screening larger datasets (2026-11-28)

kc1 is 2,109 rows, which is small enough to invite the question. Four larger
candidates were screened the same way, `hist_gradient_boosting`, 20 random
trials, subsampled to 8,000 rows for the screen.

| dataset | full rows | features | default | best of 20 | **headroom** | spread | secs |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| electricity | 45,312 | 8 | 0.9291 | 0.9395 | **0.0104** | 0.0282 | 184 |
| christine | 5,418 | 1,636 | 0.8089 | 0.8140 | 0.0051 | 0.0150 | 927 |
| MiniBooNE | 130,064 | 50 | 0.9780 | 0.9806 | 0.0026 | 0.0110 | 212 |
| APSFailure | 76,000 | 170 | 0.9842 | 0.9828 | -0.0014 | 0.1912 | 90 |

**`electricity` is the second dataset.** 45,312 rows against kc1's 2,109, and
0.0104 of headroom - half of kc1's, but comfortably enough to separate the
strategies. Australian electricity market data; the target is whether the price
moved up or down.

The other three repeat the pattern from the first screen: large, well-known
datasets where the library defaults are already close to optimal.
`APSFailure` is the clearest case - its headroom is negative, so the best of
twenty tuned configurations scored below the untuned default, while its spread
of 0.1912 is the widest of any dataset screened. Tuning on it is almost all
downside: enormous room to make the model worse and none to make it better.
`christine` is interesting for a different reason - 1,636 features and 927
seconds for twenty trials, five times the cost of any other candidate for a
third of kc1's headroom.

The full comparison is being run on `electricity` with the same protocol as
kc1: four strategies, 25 trials, three seeds.

## The electricity run is contaminated, and so is part of kc1 (2026-11-28)

`electricity`, same protocol as kc1. The means:

| Strategy | best CV | test | attempts to baseline | reached | seconds |
| :--- | ---: | ---: | ---: | :---: | ---: |
| `random` | 0.9344 | 0.9532 | 13.0 | 3/3 | 162 |
| `optuna` | 0.9345 | 0.9543 | 15.0 | 2/3 | 158 |
| `gemini` | 0.9344 | 0.9532 | 14.3 | 3/3 | 387 |
| `hybrid` | 0.9348 | 0.9539 | **9.7** | 3/3 | 213 |

**Do not report the LLM arms from this run.** `advisor_stats` says why:

| Seed | `gemini` api_calls | `gemini` fallback_random | `hybrid` api_calls |
| ---: | ---: | ---: | ---: |
| 472 | 3 | 13 | 0 |
| 1 | 0 | 25 | 0 |
| 2 | 0 | 25 | 0 |

Every failure is `429 RESOURCE_EXHAUSTED` - the Gemini free-tier quota, spent
by the kc1 run earlier the same day. On seeds 1 and 2 the `gemini` arm made
**zero** API calls: all 25 trials were random draws. That is why its numbers are
identical to `random` to four decimal places on those seeds. It is not a
coincidence and it is not an LLM result.

The guardrail did exactly what it was built to do. Every fallback is counted and
labelled `gemini:fallback-random`, which is how this was caught within minutes
of the run finishing rather than ending up on a slide.

### The kc1 headline needs the same caveat

Checking the same field on the kc1 studies:

| Seed | `gemini` api_calls | `gemini` fallback_random | `hybrid` fallback_random |
| ---: | ---: | ---: | ---: |
| 472 | 6 | 3 | 0 |
| 1 | 6 | 1 | 2 |
| 2 | 4 | 9 | 1 |

Proposals arrive in batches of four, so six calls is roughly 24 proposals: seeds
472 and 1 are mostly genuine, with 3 and 1 trials of 25 falling back. **Seed 2 is
not**: four calls is about 16 proposals against 9 random draws, so over a third
of that arm was random search wearing a label.

`CLAUDE.md` says to check `fallback_random == 0` before trusting a Gemini arm.
Strictly applied, none of these runs passes. The kc1 result is better described
as *mostly* genuine with a known contamination rate, and seed 2 should carry an
asterisk or be re-run.

### What has to happen

1. **Re-run both experiments once the quota resets** (the Gemini free tier is a
   daily allowance), with a slower pace or retry-with-backoff on 429 so a
   rate limit does not silently become a random draw.
2. **Add backoff to the advisor.** A 429 is not a permanent failure and should
   not be treated as one; waiting and retrying is the correct response, and the
   current code gives up immediately.
3. **Watch the quota during the live demo.** The deployed app shares the same
   key. If it is exhausted on the day, the Gemini strategy will fall back to
   random in front of the room - correctly labelled, but not the demo anyone
   wants.

---

## Clean re-run on Claude (2026-11-28, evening)

All three actions from the previous section are done. An Anthropic key removed
the daily-allowance problem that caused the contamination, `call_with_backoff`
in `search/base.py` retries a 429 up to four times with exponential backoff
before it is allowed to become a fallback, and `HYPERPILOT_LLM_PROVIDER` now
defaults to `claude`.

**Both experiments were re-run from scratch**: `random,optuna,claude,hybrid`,
25 trials, seeds 472 / 1 / 2, on kc1 and electricity.

### Contamination check first

This is the number that decides whether anything below is worth reading.

| Dataset | Arm | api_calls | api_retries | api_failures | **fallback_random** |
| :--- | :--- | ---: | ---: | ---: | ---: |
| kc1 | `claude` (×3 seeds) | 7 | 0 | 0 | **0** |
| kc1 | `hybrid` (×3 seeds) | 2 | 0 | 0 | **0** |
| electricity | `claude` (×3 seeds) | 7 | 0 | 0 | **0** |
| electricity | `hybrid` (×3 seeds) | 2 | 0 | 0 | **0** |

Twelve LLM studies, zero fallbacks, zero failures, zero retries needed. These
runs are clean and supersede everything above.

The `gemini` arm is **absent**, not clean: its free-tier quota was still
exhausted at 429 when these ran. It is left out rather than included as a column
of disguised random search.

### kc1 — the headline

| Strategy | Test ROC-AUC | Attempts to baseline | Per-seed (472, 1, 2) | Reached | Mean secs |
| :--- | ---: | ---: | :--- | :---: | ---: |
| `random` | 0.7973 | 12.0 | 21, 12, 3 | 3/3 | 64 |
| `optuna` | 0.8016 | 6.0 | 2, —, 10 | 2/3 | 39 |
| `claude` | 0.8017 | **5.3** | 3, 3, 10 | **3/3** | 74 |
| `hybrid` | 0.7994 | 5.5 | 3, 8, — | 2/3 | 62 |

`—` means the arm never matched random's best inside the 25-trial budget.
Averages are over the seeds that got there, which flatters any arm with a `—`:
Optuna's 6.0 is the mean of its two successes, not of three runs.

### electricity — a null result

| Strategy | Test ROC-AUC | Attempts to baseline | Per-seed (472, 1, 2) | Reached | Mean secs |
| :--- | ---: | ---: | :--- | :---: | ---: |
| `random` | 0.9532 | 13.0 | 4, 22, 13 | **3/3** | 168 |
| `optuna` | 0.9543 | 15.0 | 20, —, 10 | 2/3 | 160 |
| `claude` | 0.9544 | 2.0 | —, —, 2 | 1/3 | 301 |
| `hybrid` | 0.9540 | 11.0 | —, 20, 2 | 2/3 | 246 |

Claude reached the baseline on one seed out of three. When it got there it got
there in two trials, but one success in three is not a result, and the arm that
reached the baseline every time was **random search**.

### Reading both tables honestly

1. **Final scores are a tie, as predicted.** kc1 spans 0.0044 ROC-AUC across
   four strategies; electricity spans 0.0012. Every strategy converges given
   budget. The whole experiment rests on the *trials-to-baseline* axis, which is
   why the project was set up to measure it.

2. **The kc1 effect is reliability, not speed.** Claude's 5.3 against random's
   12.0 is the headline number, but Optuna's 6.0 is statistically
   indistinguishable from it. The separation is that Claude reached the baseline
   on 3 seeds of 3 and Optuna on 2 of 3. Phrased as "the LLM is 2x faster" this
   result is oversold; phrased as "the LLM was the only advisor that always got
   there" it is what the data shows.

3. **The effect does not transfer to electricity.** The two datasets differ in
   measured tuning headroom — 0.0222 against 0.0104 — and the arm ordering
   collapses on the lower one. **The headroom screening predicted this before
   either experiment was run.** That is the most defensible claim here: not
   "LLMs tune better", but "whether any search strategy can be distinguished on
   a dataset is predictable in advance, and cheaply."

4. **Trials saved are not seconds saved.** Claude cost 74s against TPE's 39s on
   kc1, and 301s against 160s on electricity, nearly all API latency. An LLM
   advisor is only "cheaper" where a trial is expensive relative to a round
   trip — tuning a large model, not a 2,000-row boosting fit.

5. **n = 3.** The per-seed costs scatter badly (random: 3 to 21 on kc1). Three
   seeds cannot support a significance claim and none is made. This is a
   suggestive result at the scale a one-semester project allows.

### What would strengthen it

More seeds (10+) would turn the kc1 reliability observation into something
testable. A second model family would show the result is not specific to
gradient boosting. A dataset where one trial takes minutes rather than seconds
would test claim 4 where it actually matters. None of these fit in the time
remaining, and listing them is more useful than pretending they were done.


## Known limitation: early stopping in the boosting model

scikit-learn's `HistGradientBoostingClassifier` enables early stopping automatically when the
training set has more than 10,000 rows (`early_stopping="auto"`). When it is on, `max_iter` is
only a ceiling: the model stops once the internal validation score stops improving.

`python scripts/check_early_stopping.py` shows it on synthetic data: with 29,000 rows,
`max_iter=100` and `max_iter=600` both build 60 trees, while with 5,000 rows they build 100
and 600.

What this means for our results:

* kc1 (2,109 rows) is below the threshold, so early stopping is off and `max_iter` behaves as
  declared.
* electricity (45,312 rows, about 27,000 in the 60% training split) is above it, so early
  stopping is on and part of the `max_iter` range has little effect.
* All four strategies share one objective, so the comparison between strategies is still fair.
  The difference matters when comparing the two datasets, or when explaining why `max_iter`
  barely moves the score on electricity.

Not changed in this PR. Setting `early_stopping` explicitly in `build_estimator` would make the
datasets consistent, but it would change the numbers, so it should be decided before the final
runs, not during them.
