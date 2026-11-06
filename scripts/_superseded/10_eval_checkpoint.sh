#!/usr/bin/env bash
# Evaluate a single checkpoint on all three metrics.
# Usage: bash scripts/10_eval_checkpoint.sh results/checkpoints/cond_A_budget_250
set -e
CKPT="$1"
if [ -z "$CKPT" ]; then echo "Usage: $0 <checkpoint_path>"; exit 1; fi

PY="$(dirname "$0")/../.venv/bin/python"
SCRIPTS="$(dirname "$0")"

echo "=== Evaluating $CKPT ==="
$PY "$SCRIPTS/05_eval_bias_crows.py" --checkpoint "$CKPT"
$PY "$SCRIPTS/06_eval_bias_bbq.py"   --checkpoint "$CKPT" --max_per_file 100
$PY "$SCRIPTS/07_eval_capability_ner.py" --checkpoint "$CKPT"
echo "Done: $CKPT"
