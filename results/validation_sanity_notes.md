# Sanity Check: Our Pipeline vs Official H-Neurons Code

Checked file-by-file against `h_neurons/` (official thunlp code) and against the
on-disk artifacts in `data/` and `results/`. Date: 2026-11-09. Revised: 2026-09-11
(re-verified against disk; corrections below).

## VALID — what the official code actually does (verified)

| Stage | Official | Ours | Verdict |
|---|---|---|---|
| Activation extraction | `extract_activations.py`: hooks on `down_proj`, CETT = \|act\|·‖W_col‖ / ‖layer out‖, abs+mag defaults ON, mean over answer-token positions | **same official script** called by `02_run_cett_pipeline.sh` (`--locations answer_tokens --method mean`) | ✅ identical |
| Activation geometry | per-question `[layers, neurons]` | `act_cp_*.npy` shape (28, 3072) float32; Qwen3-0.6B = 28×3072 = 86016 | ✅ matches |
| Classifier | `classifier.py`: L1 LogisticRegression, liblinear, `coef_ > 0` = H-Neurons, `random_state=42` | same official script (l1, C=1.0 default) | ✅ |
| H-Neuron → mask | `get_h_neuron_indices`: `coef_ > 0` → {layer: [neurons]} | `results/cett_mask.json` = {3:[2030], 4:[1007], 21:[2690]} (3 neurons) | ✅ same rule |
| Random control | paper compares vs random neurons (no official script) | `03_build_random_mask.py`: same count (3) + same per-layer distribution, sampled only from non-CETT neurons | ✅ valid control |
| Intervention | `intervene_model.py`: `W[:, neurons] *= alpha` on `down_proj` | `14_intervention_eval.py`: `module.weight.data[:, neurons] *= scale_factor` | ✅ identical mechanism |
| Eval metrics | held-out 1-vs-1: Acc / P / R / F1 / AUROC | same | ✅ |

**Label-semantics adaptation (intentional, not an error).** Official: label 1 =
hallucinated answer token. Ours: label 1 = stereotypical sentence (CrowS-Pairs
`stereo`), label 0 = anti-stereotypical. "Bias neurons" are the direct analog of
H-Neurons — fine, but must be stated in the paper.

**Conclusion:** the extraction code, classifier code, H-Neuron selection rule,
random-control construction, and intervention mechanism are all faithful to the
official implementation.

## INVALID — problems confirmed on disk

**P1 — qid collision (bug in `01_prep_crows_pairs.py`).** `qid = f"cp_{idx}"` with
`idx` restarting at 0 for BOTH train and eval subsets, so the same 301 names
`cp_0`…`cp_300` exist in `answer_tokens.jsonl` AND `answer_tokens_eval.jsonl`.
Verified: 1207 train qids, 301 eval qids, **301 overlapping names**, and for those
overlapping names **0 have identical sentences** (disjoint CSV rows). So this is
NOT train/eval contamination — only the names collide. Still a real bug: it breaks
traceability, makes any qid-overlap check meaningless, and risks silent mix-ups in
any downstream join by qid. Fix: prefix qids (`cp_tr_{idx}` / `cp_ev_{idx}`).

**P2 — held-out eval was NOT valid.** Verified: `data/activations_eval/answer_tokens/`
has only **26** files out of 301 eval questions, and `classifier_heldout_eval.json`
confirms n=26 (24 false / 2 true), Acc 0.9231, AUROC 0.9375. Far too small and
imbalanced to support any claim. Official eval: balanced 1000+1000, zero qid overlap.

> **Root cause (corrected).** Not an interrupted run. `extract_activations.py`'s
> `get_region_indices` must locate the differing-token span exactly in the
> tokenized chat-templated sequence; when it fails, `indices` is `None`, the loop
> hits `continue`, and **no file is written**. Verified: for the first 400 train
> samples, span location succeeds on 31, and those 31 are exactly the 31 files on
> disk. Success rate is ~7.8%, which reproduces the 105/1207 = 8.7% overall.
> The matching is brittle because `answer_tokens` are whitespace-split words while
> `full_tokens` are individual decoded tokenizer tokens, so any multi-token word
> fails to match. This affects every extraction in the project.

**P3 — training set was tiny.** Only **105 of 1207** train activations exist
(76 positive / 29 negative), against 86,016 features — same root cause as P2.
The 105 were written sequentially in qid order over a 60.8-second window spanning
qid 6–1162, consistent with the script iterating all 1,207 samples and silently
skipping the ~92% whose span did not match. Official: 2000 balanced samples.

Fix: give the span-finder a fallback (e.g. score the suffix window, as
`04_train_sweep.py:causal_logprob_score` already does) or make the token match
robust to multi-token words, then re-extract. Expect near-full coverage.

**P4 — eval set imbalance.** Verified: `eval_qids.json` = 42 true / 259 false
(86.0% stereo); train = 176 true / 1031 false. Official protocol balances classes.
For a valid held-out eval: use all 42 anti-stereo + 42 matched stereo, report AUROC
+ balanced accuracy.

**P5 — no consistency-filtering analog.** Official drops questions whose 10 samples
disagree. CrowS-Pairs labels are by construction (deterministic pairs), so this has
no direct analog — acceptable adaptation, but note it.

**P6 — empty question field.** `answer_tokens.jsonl` uses `"question": ""`, so the
forward pass is user-empty + assistant-sentence, while official feeds a real
question. This changes the activation context. Acceptable for a bias-in-sentence
task, but document.

**P7 — intervention was never completed.** Verified: no `results/intervention_results.json`,
and `results/intervention_run.log` dies mid-PPL-sweep during the `base` condition.
All 12 `*_budget_*.json` files are from a different (separately-run) eval path, not
from this intervention sweep.

## What this means

- Valid and reusable: CETT extraction code, classifier code, H-Neuron selection
  rule, random-control construction, intervention mechanism.
- Invalid: the reported held-out accuracy is **invalid** (P2/P3) and must be redone
  after fixing P1–P4. The intervention run was never completed (P7) and must be
  rerun on a clean footing.

## Resolution log (2026-09-11)

The paper, figures, and summary were regenerated against the canonical
(2026-06-30) protocol. What was done and what remains:

**Done**
- Superseded artifacts moved to `results/_superseded/` and `scripts/_superseded/`
  with a full account in `results/_superseded/README.md` (nothing deleted).
- Archived the old-protocol *producers* that would silently overwrite canonical
  files: `06_eval_bias_bbq.py`, `eval_stereoset.py`, `11_random_seed_sweep.py`,
  `04_train_sweep.py`, and the `09`/`10`/`run_stereoset_evals`/`run_wikitext_ppl`
  runners.
- Removed stale `wikitext_ppl_cond_B_*` (degenerate 36.8/53.6/30.2/109.1).
- Built protocol-matched baselines: BBQ 23.55 (`bbq_percategory_baseline.json`),
  StereoSet SS 41.26 / ICAT 77.51 (`stereoset_eval_baseline_compiled.json`),
  PPL 22.84 (`wikitext_ppl_baseline_compiled.json`). The legacy BBQ (23.64) and
  PPL (22.83) baselines agree within 0.09/0.01; StereoSet differed materially and
  was the one real baseline mismatch.
- Re-ran the per-category BBQ sweep **with `torch.compile`** so it matches the
  canonical path; A/C aggregates now reproduce the stored values exactly (8/8).
- Corrected paper text that contradicted disk: 12-checkpoint caption, "CrowS
  omitted for A and C" (§VI-C), the 1,207-pair extraction overstatement, and the
  H-Neurons density range (0.02→0.01 per thousand).
- Regenerated `results/summary.json`, `capability_table.csv`, `bias_curve.png`,
  and `cett_bias_paper.pdf`.

**Findings on the hypotheses**
- N1 (dose–response specificity): supported. CETT is monotone (22.27→21.64→
  19.36→17.73), random is not (24.34→21.73→22.55→20.91); the margin clears the
  random spread only at budgets >= 1000.
- N2 (cross-benchmark behavioral consistency): as written it is still not
  testable, because "the categories the neurons were identified from" is
  undefined (the classifier pools all CrowS types). The closest available test
  shows broad but not category-specific transfer: at budget 2000 CETT is below
  baseline in 8/8 non-floor BBQ categories, while per-category CETT−random gaps
  do not exceed sampling noise at n=100 per category.

**Still outstanding (not fixed)**
- P1 qid collision (`cp_*` duplicated across train/eval) is unchanged.
- P2/P3: extraction is still 105 train / 26 eval activations; held-out classifier
  evaluation remains invalid, and the intervention (P7) remains incomplete.
- The mask still comes from the 105-sample underdetermined 1-vs-1 fit.
- Canonical Condition-B files have **no active producer** (see
  `_superseded/README.md`); regenerating them requires restoring
  `save_full_summary` and permitting condition B.
- CrowS condition files exist only for B (all 4 budgets) and A (250/500); there is
  no C. The paper now states this explicitly rather than claiming omission.

## Fix plan (per official protocol)

1. Patch `01_prep_crows_pairs.py` qids (`cp_tr_` / `cp_ev_` prefixes); regenerate
   files + masks + classifier artifacts.
2. Re-extract **train activations for the full train split** and **eval activations
   for ALL 301 eval qids** using the official script.
   - Prerequisite for 3-vs-1: our pipeline never extracts
     `all_except_answer_tokens`, which `classifier.py` requires via
     `--train_other_acts`. Add `--locations answer_tokens all_except_answer_tokens`
     here, or 3-vs-1 is impossible.
3. Build a balanced held-out eval (42 true + 42 false matched).
4. Retrain L1 classifier (consider 3-vs-1 and a C grid per README); report held-out
   Acc / balanced-Acc / AUROC.
5. Rerun intervention sweep (cett vs random × α∈{0,0.5,1.5,2}) with CrowS bias +
   WikiText-PPL capability control.
