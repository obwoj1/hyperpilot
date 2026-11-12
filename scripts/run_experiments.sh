#!/usr/bin/env bash
# Headline experiment: four strategies, three seeds, results written to assets/.
#
#   GEMINI_API_KEY=... scripts/run_experiments.sh
#
# Without a key the gemini and hybrid arms are random draws and the run is
# worthless as evidence, so we refuse to start.
set -euo pipefail

cd "$(dirname "$0")/.."

DATASET="${DATASET:-adult}"
MODEL="${MODEL:-hist_gradient_boosting}"
TRIALS="${TRIALS:-25}"
SEEDS="${SEEDS:-472 1 2}"
OUT="assets/results"

if [[ -z "${GEMINI_API_KEY:-}" ]]; then
  echo "error: GEMINI_API_KEY is not set." >&2
  echo "The gemini and hybrid arms would fall back to random search." >&2
  echo "Set it, or run the baselines only:" >&2
  echo "  python -m hyperpilot.cli compare --strategies random,optuna --dataset $DATASET" >&2
  exit 1
fi

mkdir -p "$OUT"
echo "dataset=$DATASET model=$MODEL trials=$TRIALS seeds=$SEEDS"

for seed in $SEEDS; do
  echo
  echo "=== seed $seed ==="
  python -m hyperpilot.cli compare \
    --dataset "$DATASET" \
    --model "$MODEL" \
    --strategies random,optuna,gemini,hybrid \
    --trials "$TRIALS" \
    --seed "$seed" | tee "$OUT/compare-$DATASET-$MODEL-seed$seed.txt"
done

echo
echo "Results written to $OUT/"
echo "Now: average across seeds and update the table in README.md and docs/EXPERIMENTS.md."
