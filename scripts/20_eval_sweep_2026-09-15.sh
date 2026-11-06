#!/usr/bin/env bash
# Full re-evaluation of the 2026-09-14/15 retrained checkpoints
# (8 A/C checkpoints + 16 Condition-B seed models, new 68-neuron mask).
# Sequential (single MPS device). Resumable: every script skips outputs that
# already exist, so re-running this file only does missing work.
set -u
cd "$(cd "$(dirname "$0")/.." && pwd)"
PY=".venv/bin/python"

echo "=== Phase 1: core battery (BBQ + StereoSet + WikiText PPL) for A/C ==="
for BUDGET in 250 500 1000 2000; do
  for COND in A C; do
    "$PY" scripts/12_seed_full_eval.py "$COND" "$BUDGET" eval
  done
done

echo "=== Phase 2: BBQ per-category (baseline [skip] + A/C + B seeds) ==="
bash scripts/15b_run_bbq_percategory.sh

echo "=== Phase 3: CrowS-Pairs for A/C and B seeds ==="
for BUDGET in 250 500 1000 2000; do
  for COND in A C; do
    OUT="results/crows_eval_cond_${COND}_budget_${BUDGET}.json"
    [ -f "$OUT" ] || "$PY" scripts/05_eval_bias_crows.py \
      --checkpoint "results/checkpoints/cond_${COND}_budget_${BUDGET}" --out "$OUT"
  done
  for SEED in 1 2 3 4; do
    OUT="results/crows_eval_B_seed${SEED}_budget_${BUDGET}.json"
    [ -f "$OUT" ] || "$PY" scripts/05_eval_bias_crows.py \
      --checkpoint "results/seed_sweep/models/seed${SEED}_b${BUDGET}" --out "$OUT"
  done
done

echo "=== Phase 4: NER capability for A/C ==="
for BUDGET in 250 500 1000 2000; do
  for COND in A C; do
    OUT="results/ner_eval_cond_${COND}_budget_${BUDGET}.json"
    [ -f "$OUT" ] || "$PY" scripts/07_eval_capability_ner.py \
      --checkpoint "results/checkpoints/cond_${COND}_budget_${BUDGET}" --out "$OUT"
  done
done

echo "=== Phase 5: WinoBias capability for A/C ==="
for BUDGET in 250 500 1000 2000; do
  for COND in A C; do
    OUT="results/wino_eval_cond_${COND}_budget_${BUDGET}.json"
    [ -f "$OUT" ] || "$PY" scripts/eval_wino.py \
      --checkpoint "results/checkpoints/cond_${COND}_budget_${BUDGET}" --out "$OUT"
  done
done

echo "=== Phase 6: B-seed aggregate battery ==="
"$PY" scripts/21_eval_b_seeds.py

echo "SWEEP_ALL_DONE"
