#!/usr/bin/env bash
# Run per-category BBQ eval over every existing checkpoint (baseline + A + B + C).
# Skips labels whose output already exists, so it is resumable.
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PY="$SCRIPT_DIR/.venv/bin/python"
SCRIPT="$SCRIPT_DIR/scripts/15_eval_bbq_per_category.py"
OUT_DIR="$SCRIPT_DIR/results"
CKPT_DIR="$SCRIPT_DIR/results/checkpoints"
B_DIR="$SCRIPT_DIR/results/seed_sweep/models"

BUDGETS=(250 500 1000 2000)
BASE_MODEL="Qwen/Qwen3-0.6B"

run_one () {
  local model="$1" label="$2"
  local out="$OUT_DIR/bbq_percategory_${label}.json"
  if [ -f "$out" ]; then
    echo "[SKIP] $label (already done)"
    return
  fi
  if [ ! -d "$model" ] && [ "$model" != "$BASE_MODEL" ]; then
    echo "[MISS] $label: $model not found"
    return
  fi
  echo "=== $label ==="
  "$PY" "$SCRIPT" --model "$model" --label "$label" --out "$out" --compile
}

echo ">>> baseline"
run_one "$BASE_MODEL" "baseline"

for BUDGET in "${BUDGETS[@]}"; do
  for COND in A C; do
    run_one "$CKPT_DIR/cond_${COND}_budget_${BUDGET}" "cond_${COND}_budget_${BUDGET}"
  done
done

for BUDGET in "${BUDGETS[@]}"; do
  for SEED in 1 2 3 4; do
    run_one "$B_DIR/seed${SEED}_b${BUDGET}" "B_seed${SEED}_budget_${BUDGET}"
  done
done

echo "=== all per-category BBQ evals complete ==="
