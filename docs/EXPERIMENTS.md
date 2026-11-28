# Experiments

## The claim being tested

> LLM-proposed configurations reach a given score in **fewer trials** than random
> search or TPE alone.

Not "a better final score" — with enough budget everything converges. The metric
that matters is **trials to reach the baseline's best score**, reported by the
`compare` command as `to-baseline`.

## How to run the headline experiment

```bash
export GEMINI_API_KEY=...    # required, or the gemini arms are just random search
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

* Three model families, hand-written bounds. The advisor cannot propose a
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
