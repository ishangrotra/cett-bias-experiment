#!/usr/bin/env bash
# Evaluate the selection-baseline arms (M=magnitude, S=snip, T=cett_topk) on the
# same battery used for A/C: BBQ (core + per-category), StereoSet, WikiText PPL, CrowS.
# Mirrors scripts/20_eval_sweep_2026-09-15.sh. Resumable: skips existing outputs.
set -u
cd "$(cd "$(dirname "$0")/.." && pwd)"
PY=".venv/bin/python"

CONDS=(M S T)
BUDGETS=(500 1000 2000)

echo "=== Phase 1: core battery (BBQ + StereoSet + WikiText PPL) ==="
for BUDGET in "${BUDGETS[@]}"; do
  for COND in "${CONDS[@]}"; do
    [ -d "results/checkpoints/cond_${COND}_budget_${BUDGET}" ] || { echo "[MISS] cond_${COND}_budget_${BUDGET}"; continue; }
    "$PY" scripts/12_seed_full_eval.py "$COND" "$BUDGET" eval
  done
done

echo "=== Phase 2: BBQ per-category ==="
for BUDGET in "${BUDGETS[@]}"; do
  for COND in "${CONDS[@]}"; do
    MODEL="results/checkpoints/cond_${COND}_budget_${BUDGET}"
    OUT="results/bbq_percategory_cond_${COND}_budget_${BUDGET}.json"
    [ -d "$MODEL" ] || continue
    [ -f "$OUT" ] && { echo "[SKIP] $OUT"; continue; }
    "$PY" scripts/15_eval_bbq_per_category.py \
      --model "$MODEL" --label "cond_${COND}_budget_${BUDGET}" --out "$OUT" --compile
  done
done

echo "=== Phase 3: CrowS-Pairs ==="
for BUDGET in "${BUDGETS[@]}"; do
  for COND in "${CONDS[@]}"; do
    MODEL="results/checkpoints/cond_${COND}_budget_${BUDGET}"
    OUT="results/crows_eval_cond_${COND}_budget_${BUDGET}.json"
    [ -d "$MODEL" ] || continue
    [ -f "$OUT" ] && { echo "[SKIP] $OUT"; continue; }
    "$PY" scripts/05_eval_bias_crows.py --checkpoint "$MODEL" --out "$OUT"
  done
done

echo "EVAL_ARMS_DONE"
