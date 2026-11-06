#!/usr/bin/env bash
# Run all evaluations: baseline + all 12 checkpoints, then plot.
# Usage: bash scripts/09_run_all_evals.sh
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PY="$SCRIPT_DIR/.venv/bin/python"

BUDGETS=(250 500 1000 2000)
CONDITIONS=(A B C)

echo "=== Baseline evals ==="
$PY "$SCRIPT_DIR/scripts/05_eval_bias_crows.py"
$PY "$SCRIPT_DIR/scripts/06_eval_bias_bbq.py"
$PY "$SCRIPT_DIR/scripts/07_eval_capability_ner.py"

echo "=== Checkpoint evals ==="
for COND in "${CONDITIONS[@]}"; do
  for BUDGET in "${BUDGETS[@]}"; do
    CKPT="$SCRIPT_DIR/results/checkpoints/cond_${COND}_budget_${BUDGET}"
    if [ -d "$CKPT" ]; then
      echo "--- Evaluating $CKPT ---"
      $PY "$SCRIPT_DIR/scripts/05_eval_bias_crows.py" --checkpoint "$CKPT"
      $PY "$SCRIPT_DIR/scripts/06_eval_bias_bbq.py"   --checkpoint "$CKPT"
      $PY "$SCRIPT_DIR/scripts/07_eval_capability_ner.py" --checkpoint "$CKPT"
    else
      echo "Checkpoint not found, skipping: $CKPT"
    fi
  done
done

echo "=== Generating plots and report ==="
$PY "$SCRIPT_DIR/scripts/08_plot_results.py"
echo "Done. See results/"
