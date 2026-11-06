# Stale eval artifacts (superseded 2026-09-15)

All checkpoints were retrained on 2026-09-14/15 with the new-generation
CETT mask (68 neurons from the 4,828-sample extraction, see
results/cett_mask.json and results/c_grid_search.json). Every eval file
below was produced from the OLD checkpoints (mtimes 2026-06-27..2026-09-11),
so its numbers do not describe the models on disk. Each file was moved
(not deleted) with its original mtime:


Baselines were kept: the base model (Qwen/Qwen3-0.6B) is unchanged.
Regenerate all cond_* / seed evals via scripts/20_eval_sweep_2026-09-15.sh.
