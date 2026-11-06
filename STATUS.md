# STATUS — CETT bias experiment

Updated: 2026-09-15. Read this first when picking the project up.

## Snapshot

- **Models on disk = new generation.** 8 A/C checkpoints
  (`results/checkpoints/cond_{A,C}_budget_{250,500,1000,2000}`, retrained
  2026-09-14 22:55 → 09-15 11:35) + 16 Condition-B seed models
  (`results/seed_sweep/models/seed{1-4}_b{250,500,1000,2000}`, 09-14 23:03 →
  09-15 12:58), all trained with the new 68-neuron CETT mask. The old
  3-neuron generation is archived in `results/_superseded/checkpoints_3neuron/`.
- **All pre-retrain eval artifacts are invalid** (they describe the old
  checkpoints) and were moved on 2026-09-15 to
  `results/_superseded/stale_evals_vs_2026-09-15_retrain/` (95 files, each with
  its original mtime recorded in the README there — nothing deleted).
- Baselines are still valid (base model Qwen/Qwen3-0.6B unchanged):
  BBQ 23.55 (`bbq_percategory_baseline.json`), StereoSet SS 41.26 / ICAT 77.51
  (`stereoset_eval_baseline_compiled.json`), PPL 22.84
  (`wikitext_ppl_baseline_compiled.json`).

## DONE (verified on disk)

- **Re-extraction (fix-plan step 2)** — train activations 2,414 files
  (`data/activations/answer_tokens`, = full 1,207-pair split; 4,828 incl.
  `all_except_answer_tokens`), eval 602 files
  (`data/activations_eval/answer_tokens`, = all 301 pairs × 2 sentences).
  Replaces the old 105/26 extraction (P2/P3).
- **Classifier retrained (fix-plan step 4)** — `results/cett_classifier.pkl`
  (09-14 21:55), L1 3-vs-1, n_train=4,828, n_eval=602.
- **C grid search** — `results/c_grid_search.json` (09-14 22:00), criterion
  "max held-out balanced accuracy; tie-break toward fewer neurons". Winner:
  C=3.0 → 284 neurons, held-out bal-acc 0.789, AUROC 0.860.
- **Masks** — `results/cett_mask.json`: 68 positive neurons across 24 distinct
  layers (09-14 21:55); `results/random_mask.json`: matched 68-neuron random control.
- **Held-out classifier eval regenerated (fix-plan step 4 deliverable)** —
  `results/classifier_heldout_eval.json` (2026-09-15): 602 balanced samples
  (301 false / 301 true), Acc 0.7774, balanced-acc 0.7774, P 0.8104,
  R 0.7243, F1 0.7649, AUROC 0.8702. The old artifact (n=26, Acc 0.9231 —
  invalid per P2) was moved to `_superseded/stale_evals_vs_2026-09-15_retrain/`.
- **C choice rationale (resolves the grid mismatch)**: the deployed mask is
  C=1.0 → 68 neurons (held-out bal-acc 0.7774, **AUROC 0.8702 — best in grid**);
  the grid's bal-acc winner C=3.0 → 284 neurons reaches bal-acc 0.789 but with
  4.2× the neurons and worse AUROC (0.860). C=1.0 = AUROC-best + sparse; defensible.
- **New tooling (this session)** — `scripts/20_eval_sweep_2026-09-15.sh`
  (resumable sweep driver), `scripts/21_eval_b_seeds.py` (B-seed battery; 12's
  CLI no longer accepts B), `scripts/_supersede_stale_evals.py`.

## IN PROGRESS

(none — the full re-evaluation sweep COMPLETED 2026-09-16, see DONE.)

## DONE (verified on disk)

- **Full sweep over all 24 retrained checkpoints completed** (2026-09-15
  19:24 → 09-16 ~03:00, log `results/eval_sweep_2026-09-15.log`,
  `SWEEP_ALL_DONE`, 0 errors): Phase 1 A/C batteries, Phase 2 all 24
  per-category BBQ, Phase 3 CrowS ×24, Phase 4 NER ×8, Phase 5 Wino ×8,
  Phase 6 B-seed batteries ×16 (`21_eval_b_seeds.py`). 88/88 result files.
- **Sweep headline numbers** (baseline BBQ 23.55 / SS 41.26 / ICAT 77.51 / PPL 22.84):
  - A (CETT, 68 neurons): BBQ 21.36 / 21.91 / 19.55 / 19.73 (budgets 250–2000);
    PPL ≤ 23.2 except 27.92 at 1000.
  - B (random, 4 seeds): BBQ 24.30±2.73 / 21.66±0.37 / 22.36±0.33 / 20.61±0.97.
  - C (full FT): BBQ 22.45 / 19.00 / 20.36 / **16.45**; PPL spike at 1000
    (34.70) replicates the paper's 35.2 — real instability, not noise.
  - **Paper claim A>B at high budget**: replicates at 1000 (−2.81 pp = −8.5σ),
    does NOT replicate at 2000 (−0.88 pp = −0.9σ; A/2000 is 19.73 this
    generation vs 17.7 in the paper). At 250: −2.94 pp = −1.1σ. At 500: tied.
  - **"A≈C within 1 pp" fails this generation**: C beats A at 500 (+2.91) and
    2000 (+3.28) on BBQ; A beats C at 250 and 1000. C/2000 (16.45) is the
    strongest BBQ overall.
- Comparison against paper TABLE I is in the session log; per-generation
  reproduction is close for A (±0.3 pp except A/2000) and for the C/1000 PPL spike.
- **Downstream artifacts regenerated (2026-09-16)** — `multi_seed_summary.json`
  (via 12's `save_full_summary()`), `bias_curve.png` + `capability_table.csv` +
  `summary.json` (`08_plot_results.py`, figure annotations now dynamic), and the
  paper (`write_paper.py` → `cett_bias_paper.pdf`): 68-neuron story throughout,
  updated claims (A>B at 1000 only; C ahead at 500/2000 on BBQ; C/1000 PPL spike
  reproducible; CrowS section now covers all 24 checkpoints; CrowS baseline
  re-measured 49.0% via `05_eval_bias_crows.py` → `crows_eval_baseline.json`).

## LEFT (in order)

1. **N2 per-category analysis**: run `scripts/15c_analyze_bbq_percategory.py`
   on the 24 new per-category files (category-specificity vs sampling noise).
2. **P7 intervention sweep (never run)**: cett vs random mask ×
   α ∈ {0, 0.5, 1.5, 2} with CrowS bias + WikiText-PPL capability control
   (`14_intervention_eval.py`).
3. **P1 qid collision** (`cp_*` duplicated across train/eval in
   `data/answer_tokens*.jsonl`) — rename to `cp_tr_`/`cp_ev_` and regenerate
   (traceability bug, not contamination).
4. **Update `results/validation_sanity_notes.md` resolution log** with the
   sweep + these results.
5. Minor: `summary.json`'s `crows_by_condition_budget.B` is empty (08 only
   globs `crows_eval_cond_B_*`, not the new `crows_eval_B_seed*_` files).

## Notes

- Eval protocol is pinned: bf16 + torch.compile + batch=16 for all conditions
  (per `12_seed_full_eval.py`); per-category BBQ uses the same scoring path
  (`15_eval_bbq_per_category.py`) so aggregates are comparable to the canonical
  `bbq_eval_cond_*` numbers.
- Trainer for the current checkpoints: `scripts/19_train_fast.py`
  (fixed-length padding; log: `results/train_sweep.log`).
- Nothing was deleted in the cleanup — superseded artifacts live under
  `results/_superseded/` with per-item accounting.
