#!/usr/bin/env bash
# H-Neurons CETT pipeline, bias adaptation, following the official method:
#   * CETT on down_proj, locations answer_tokens AND all_except_answer_tokens
#     (all_except is required for 3-vs-1; see h_neurons/README.md step 5)
#   * --method mean, abs+mag on (official defaults)
#   * L1 logistic regression in 3-vs-1 mode -- the mode used in the paper
#   * neurons with positive coefficients are the identified neurons
# Outputs: results/cett_classifier.pkl   (coef_ > 0 = bias neurons)
#
# Usage:
#   bash scripts/02_run_cett_pipeline.sh            # extract + classify
#   bash scripts/02_run_cett_pipeline.sh extract    # activations only
#   bash scripts/02_run_cett_pipeline.sh classify   # classifier only (uses C=$C)
#   C=1.0 bash scripts/02_run_cett_pipeline.sh classify
set -e

STEP="${1:-all}"
SCRIPT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
VENV="$SCRIPT_DIR/.venv/bin/python"
MODEL="Qwen/Qwen3-0.6B"
DATA_DIR="$SCRIPT_DIR/data/crows_pairs"
ACT_ROOT="$SCRIPT_DIR/data/activations"
ACT_EVAL="$SCRIPT_DIR/data/activations_eval"
RESULTS_DIR="$SCRIPT_DIR/results"
C="${C:-1.0}"   # chosen by scripts/18_c_grid_search.py; final selection C=1.0
EXTRACT="$SCRIPT_DIR/h_neurons/scripts/extract_activations.py"

mkdir -p "$ACT_ROOT" "$ACT_EVAL" "$RESULTS_DIR"

if [ "$STEP" = "extract" ] || [ "$STEP" = "all" ]; then
  echo "=== Step 1: CETT activations, train split (answer_tokens + all_except) ==="
  $VENV "$EXTRACT" \
    --model_path "$MODEL" \
    --input_path "$DATA_DIR/answer_tokens.jsonl" \
    --train_ids_path "$DATA_DIR/train_qids.json" \
    --output_root "$ACT_ROOT" \
    --locations answer_tokens all_except_answer_tokens \
    --method mean --use_mag --use_abs

  echo "=== Step 2: CETT activations, held-out eval split ==="
  $VENV "$EXTRACT" \
    --model_path "$MODEL" \
    --input_path "$DATA_DIR/answer_tokens_eval.jsonl" \
    --train_ids_path "$DATA_DIR/eval_qids.json" \
    --output_root "$ACT_EVAL" \
    --locations answer_tokens all_except_answer_tokens \
    --method mean --use_mag --use_abs
fi

if [ "$STEP" = "classify" ] || [ "$STEP" = "all" ]; then
  echo "=== Step 3: L1 classifier, 3-vs-1 (paper's identification mode), C=$C ==="
  $VENV "$SCRIPT_DIR/h_neurons/scripts/classifier.py" \
    --model_path "$MODEL" \
    --train_ids "$DATA_DIR/train_qids.json" \
    --train_ans_acts "$ACT_ROOT/answer_tokens" \
    --train_other_acts "$ACT_ROOT/all_except_answer_tokens" \
    --penalty l1 \
    --C "$C" \
    --train_mode 3-vs-1 \
    --save_model "$RESULTS_DIR/cett_classifier.pkl"

  echo "=== CETT pipeline complete (mode=3-vs-1, C=$C) ==="
  echo "Classifier saved to: $RESULTS_DIR/cett_classifier.pkl"
fi
