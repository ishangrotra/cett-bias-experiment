#!/usr/bin/env bash
# Run WikiText-2 PPL on all 12 checkpoints.
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PY="$SCRIPT_DIR/.venv/bin/python"
SCRIPT="$SCRIPT_DIR/scripts/eval_wikitext_ppl.py"
CKPT_DIR="$SCRIPT_DIR/results/checkpoints"

BUDGETS=(250 500 1000 2000)
CONDITIONS=(A B C)

echo "=== WikiText-2 PPL checkpoint evals ==="
for COND in "${CONDITIONS[@]}"; do
  for BUDGET in "${BUDGETS[@]}"; do
    CKPT="$CKPT_DIR/cond_${COND}_budget_${BUDGET}"
    if [ -d "$CKPT" ]; then
      echo "--- Evaluating $CKPT ---"
      $PY "$SCRIPT" --checkpoint "$CKPT"
    else
      echo "NOT FOUND: $CKPT"
    fi
  done
done
echo "=== All WikiText-2 PPL evals complete ==="
