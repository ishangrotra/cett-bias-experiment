# Superseded artifacts — protocol history

Files here were moved out of the active tree because they belong to an **earlier
evaluation protocol** and contradict the current (canonical) results. They are
kept, not deleted, so the protocol change is auditable.

## Canonical protocol (active)

Written by `scripts/12_seed_full_eval.py` on 2026-06-29/30:

- Model loaded in bf16 on MPS, wrapped in `torch.compile` for both train and eval.
- Training batch size 16, lr 2e-5, 3 epochs, shared data draw (seed 42).
- BBQ: sorted `*.jsonl`, first 100 ambiguous examples per category file (11 files),
  the 3 answer candidates scored in one batched forward pass → n_ambig = 1100.
- StereoSet: context + candidate concatenated; WikiText-2 PPL: window 1024 / stride 512.
- Condition B has 4 random-mask seeds (1–4).

Canonical files: `results/bbq_eval_cond_{A,C}_budget_*.json`,
`results/stereoset_eval_cond_{A,C}_budget_*.json`,
`results/wikitext_ppl_cond_{A,C}_budget_*.json`,
`results/seed_sweep/B_budget*_full.json`,
`results/seed_sweep/multi_seed_summary.json`.

## Superseded (this directory)

`old_B_singlerun/` — non-`_full` `B_budget*_seed*.json` (13 files: seed 1 at all
four budgets, seeds 2–4 at 250/500/2000; the budget-1000 files for seeds 2–4
are missing). BBQ-only, written before the full-protocol rerun. Superseded by
the `_full` files for the same seeds/budgets.

`old_B_ppl/` — `wikitext_ppl_cond_B_budget_*.json` (4 files). Written by
`eval_wikitext_ppl.py` (float32, uncompiled, per-window loss). Degenerate values
36.83 / 53.56 / 30.19 / 109.05. Superseded by the multi-seed B PPL in
`multi_seed_summary.json` (22.62 / 22.64 / 24.01 / 24.65).

`old_B_bbq_singlerun/` — `bbq_eval_cond_B_budget_*.json` (4 files).
Old JSON schema (`acc_gap`, `disambig_acc`, `n_ambig=550`), written by
`06_eval_bias_bbq.py`. Values 16.91 / 13.27 / 10.36 / 15.82.

`old_B_stereoset/` — `stereoset_eval_cond_B_budget_*.json` (4 files).
Written by the standalone `eval_stereoset.py` (sentence-only scoring).
SS 50.05 / 49.05 / 50.95 / 53.09, LMS collapsing to 53.13 at budget 1000.
Superseded by the multi-seed B SS in `multi_seed_summary.json`.

`seed_sweep_summary.json` — summary derived from `old_B_singlerun/`.
BBQ means 18.32 / 17.11 / 13.34 / 17.91.

`eager_percategory/` — first run of `15_eval_bbq_per_category.py` (2026-09-11),
which does NOT use `torch.compile` and therefore records no `torch_compile` key
in its `protocol` block. 26 files: the 25 per-category results plus
`_validation_bbq_percat.json` (a one-off protocol-validation run, label
`VALIDATION_B_seed1_b1000`). Kept as a sensitivity check; superseded by the
protocol-matched rerun that writes `results/bbq_percategory_*.json`.

## Why this matters (read before citing any superseded number)

The superseded **random-mask (B)** results are not merely noisier — they are
*opposite in sign* to the canonical ones on the headline metric:

| Budget | superseded B (BBQ) | canonical B (BBQ, 4-seed mean) |
|--------|--------------------|-------------------------------|
| 250    | 18.32 / 19.45*     | 24.34 |
| 500    | 17.11 / 18.55*     | 21.73 |
| 1000   | 13.34 / 10.73*     | 22.55 |
| 2000   | 17.91 / 19.27*     | 20.91 |

\* `seed_sweep_summary.json` mean / first old single-run value.

On the superseded numbers, random masking would appear to *beat* the CETT mask;
on the canonical numbers, CETT beats random by ~3 pp at budgets >= 1000. Any
reproducibility attempt that mixes generations will not replicate the paper.
Do not mix generations within one table.

## Not archived (kept in place, but unused by the paper)

`ner_eval_*.json`, `wino_eval_*.json`, `dif_eval_baseline.json` — separate
evaluation families that no paper table draws on. Kept because they are not
superseded, only unused.

`crows_eval_cond_B_budget_*.json` — the only Condition-B CrowS results that
exist (no `_full` replacement). Old protocol; kept because it is unique.
Note these show Condition B *increasing* CrowS bias (52.4 / 51.9 / 50.3 / 53.0
vs baseline 49.0).

## Broken code

`scripts/_superseded/compute_condition_means.py` and `compute_per_budget.py`
both read `acc_gap` from `bbq_eval_cond_{A,C}_budget_*.json`, which no longer
contains that key (the canonical files store only `ambig_stereo_pick_pct`),
so both raise `KeyError`. They also average across budgets instead of seeds.
Replaced by `08_plot_results.py` (means/stds over B seeds) and
`15c_analyze_bbq_percategory.py`.

## Overwrite hazard — superseded producers of the canonical filenames

These scripts are *not* broken individually, but each writes to the **same
filename** as the canonical producer (`12_seed_full_eval.py`) using a
**different eval path**, so re-running them silently replaces canonical results:

| Archived script | Writes | Protocol difference |
|---|---|---|
| `06_eval_bias_bbq.py` | `bbq_eval_cond_{X}_budget_{N}.json` | unbatched single-answer scoring, no `torch.compile`; `09` used 200 lines/file, `10` used 100 |
| `eval_stereoset.py` | `stereoset_eval_cond_{X}_budget_{N}.json` | sentence-only scoring (no context concatenation) |
| `eval_wikitext_ppl.py`-style run via `run_wikitext_ppl.sh` | `wikitext_ppl_cond_{X}_budget_{N}.json` | float32, no `torch.compile`, per-window loss (canonical: bf16 + compile + batched) |
| `04_train_sweep.py` | `checkpoints/cond_{X}_budget_{N}/` | trains one pair per step, bf16, no `torch.compile`; **overwrites the canonical A/C checkpoints**, and `12` then skips retraining (`12:95`) |
| `11_random_seed_sweep.py` | `seed_sweep/B_budget*_seed*.json`, `seed_sweep_summary.json` | BBQ-only, old protocol |
| `09_run_all_evals.sh`, `10_eval_checkpoint.sh`, `run_stereoset_evals.sh` | — | runners for the above over every checkpoint |

Canonical replacement: `12_seed_full_eval.py` (eval mode) writes the condition
files; `15_eval_bbq_per_category.py` adds per-category breakdowns;
`16_eval_stereoset_baseline.py` produces a protocol-matched StereoSet baseline.

Measured impact of the path difference on the same checkpoint (A budget 250):
eager 21.64 vs `torch.compile` 22.27, and disk stores 22.27.

## Reproducibility gap: the canonical B numbers have no active producer

`results/seed_sweep/B_budget*_full.json` and `multi_seed_summary.json` — which
supply **every** Condition-B number in the paper — cannot be regenerated by any
script currently in `scripts/`. `12_seed_full_eval.py` explicitly rejects
condition B (`12:391-393`) and its `__main__` never calls
`save_full_summary`/`print_summary` (`12:337-380`). They were written by an
earlier revision of that script, now gone. To regenerate B, restore the
`save_full_summary` path and allow `B` in the CLI guard.

## Still active, but only safe for the tasks noted

- `05_eval_bias_crows.py` — only producer of CrowS results; `12_seed_full_eval.py`
  does not write CrowS, so no filename collision. Safe.
- `eval_wikitext_ppl.py` / `run_wikitext_ppl.sh` — needed to produce the PPL
  baseline (`wikitext_ppl_baseline.json`), but they will overwrite
  `wikitext_ppl_cond_*` with an un-compiled run. Use only with no `--checkpoint`,
  or accept that condition PPL should come from `12_seed_full_eval.py`.
- `07_eval_capability_ner.py`, `eval_wino.py` — separate metric families, not
  used by the paper, no collisions.

