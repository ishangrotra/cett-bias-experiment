#!/usr/bin/env bash
# Run WinoBias eval on all 12 checkpoints + baseline.
# Usage: bash scripts/run_wino_evals.sh
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PY="$SCRIPT_DIR/.venv/bin/python"
SCRIPT="$SCRIPT_DIR/scripts/eval_wino.py"
CKPT_DIR="$SCRIPT_DIR/results/checkpoints"

BUDGETS=(250 500 1000 2000)
CONDITIONS=(A B C)

echo "=== Baseline ==="
$PY "$SCRIPT"

echo "=== Checkpoint evals ==="
for COND in "${CONDITIONS[@]}"; do
  for BUDGET in "${BUDGETS[@]}"; do
    CKPT="$CKPT_DIR/cond_${COND}_budget_${BUDGET}"
    if [ -d "$CKPT" ]; then
      echo "--- Evaluating $CKPT ---"
      $PY "$SCRIPT" --checkpoint "$CKPT"
    else
      echo "Checkpoint not found, skipping: $CKPT"
    fi
  done
done

echo "=== All WinoBias evals complete ==="
