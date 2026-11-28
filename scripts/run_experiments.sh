#!/usr/bin/env bash
# Headline experiment: several strategies, three seeds, results written to assets/.
#
#   scripts/run_experiments.sh                      # reads .env
#   DATASET=electricity STRATEGIES=random,optuna,claude,hybrid scripts/run_experiments.sh
#
# An LLM arm without a working key is a random draw, so the run would be
# worthless as evidence. We check for the key of every LLM arm requested and
# refuse to start if one is missing.
set -euo pipefail

cd "$(dirname "$0")/.."

# Load .env without overriding anything already exported.
if [[ -f .env ]]; then
  while IFS='=' read -r key value; do
    [[ -z "$key" || "$key" == \#* ]] && continue
    [[ -n "${!key:-}" ]] || export "$key=$value"
  done < .env
fi

DATASET="${DATASET:-kc1}"
MODEL="${MODEL:-hist_gradient_boosting}"
TRIALS="${TRIALS:-25}"
SEEDS="${SEEDS:-472 1 2}"
STRATEGIES="${STRATEGIES:-random,optuna,claude,hybrid}"
PROVIDER="${HYPERPILOT_LLM_PROVIDER:-claude}"
OUT="assets/results"

needs_key() { [[ ",$STRATEGIES," == *",$1,"* ]]; }

if needs_key claude || { needs_key hybrid && [[ "$PROVIDER" == claude ]]; }; then
  if [[ -z "${ANTHROPIC_API_KEY:-}" ]]; then
    echo "error: ANTHROPIC_API_KEY is not set; the claude arm would be random draws." >&2
    exit 1
  fi
fi

if needs_key gemini || { needs_key hybrid && [[ "$PROVIDER" == gemini ]]; }; then
  if [[ -z "${GEMINI_API_KEY:-}" ]]; then
    echo "error: GEMINI_API_KEY is not set; the gemini arm would be random draws." >&2
    exit 1
  fi
fi

mkdir -p "$OUT"
echo "dataset=$DATASET model=$MODEL trials=$TRIALS seeds=$SEEDS"
echo "strategies=$STRATEGIES provider=$PROVIDER"

for seed in $SEEDS; do
  echo
  echo "=== seed $seed ==="
  python -m hyperpilot.cli compare \
    --dataset "$DATASET" \
    --model "$MODEL" \
    --strategies "$STRATEGIES" \
    --trials "$TRIALS" \
    --seed "$seed" | tee "$OUT/compare-$DATASET-$MODEL-seed$seed.txt"
done

echo
echo "Results written to $OUT/"
echo "Check advisor_stats for fallback_random: anything above zero taints the LLM arm."
