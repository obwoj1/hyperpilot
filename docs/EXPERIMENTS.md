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
