# Method gap analysis: our bias adaptation vs the official H-Neurons pipeline

Compares `h_neurons/scripts/` (official thunlp code) against our CrowS-Pairs bias
adaptation (`scripts/`). Compiled 2026-09-11. Every claim below is checkable
against the named files.

---

## Part 1 — Stage-by-stage: official vs ours

| # | Stage | Official (H-Neurons) | Ours | Verdict |
|---|---|---|---|---|
| 1 | Task / dataset | TriviaQA knowledge QA | CrowS-Pairs minimal pairs | intentional adaptation |
| 2 | Response generation | 10 samples/question, temp 1.0, top_p 0.9, top_k 50, max 50 tok (vLLM) | none — CrowS rows used as-is | **no analog (see 3)** |
| 3 | Consistency filter | keep only questions where all 10 judges agree (all-correct or all-incorrect); drop "uncertain"/"error"; rule or GPT-4o judge | none | acceptable for deterministic pairs, but **uncontrolled label noise** |
| 4 | Label semantics | 1 = hallucinated response | 1 = stereotypical sentence | intentional |
| 5 | Answer-token source | GPT-4o picks tokens **from the tokenizer's own token list**, required to form a contiguous span (`extract_answer_tokens.py`) | `difflib.SequenceMatcher` over **whitespace-split words** (`01_prep_crows_pairs.py`) | **BREAKS the official matcher** |
| 6 | `answer_tokens.jsonl` field | real `question`, representative `response`, `answer_tokens` = tokenizer tokens | `question: ""`, `response` = sent_more, `answer_tokens` = words | **empty user turn changes activation context** |
| 7 | Balanced sampling | `sample_balanced_ids.py`, 1000 t + 1000 f | none; train_qids = 176 t + 1031 f | **imbalanced** |
| 8 | Activation extraction | official script, `--locations answer_tokens --method mean`, abs+mag defaults on | same official script, same flags | code identical |
| 9 | Extraction coverage | not applicable (tokens always match) | span match fails; **105/1207 train, 26/301 eval** | **silent 92% dropout** |
| 10 | Classifier mode | paper uses **3-vs-1** (needs `all_except_answer_tokens`) | **1-vs-1**, and `all_except_answer_tokens` never extracted | **deviation; 3-vs-1 currently impossible** |
| 11 | Regularisation C | grid search maximising held-out acc + TriviaQA under suppression | `C=1.0` fixed | deviation |
| 12 | Fit sample size | 2000 balanced | **105** (76 f / 29 t) vs 86,016 features | **underdetermined** |
| 13 | Mask rule | `coef_ > 0` → {layer: neurons} | same | identical |
| 14 | Random control | random neuron set, count-matched | count- + per-layer-matched, 4 seeds | valid (stronger) |
| 15 | Causal test | **inference-time activation scaling** `z ← α·z` (`intervene_model.py`) | **training-time gradient masking** on down_proj columns, then parity fine-tune | **different intervention mechanism** |
| 16 | Evaluation | balanced 1000+1000, single-sample OOD generation; AUROC for cross-model | BBQ ambiguous-pick %, StereoSet SS/ICAT, WikiText PPL; held-out acc/AUROC | adaptation |
| 17 | Model scale | 7B–70B | 0.6B | adaptation; density comparison still valid |

Two divergences are structural, not cosmetic:
- **#5/#9** — our answer tokens are words, the official matcher expects tokenizer
  tokens. This is the single root cause of the coverage bug.
- **#15** — H-Neurons tests causality by scaling activations at inference; we test
  it by masking gradients during fine-tuning. Our result does not speak to the
  original causal claim.

---

## Part 2 — Issues that actually occurred

> **STATUS (2026-09-11): I0, I1 and the prep half of I2 are FIXED** — see
> "Part 4" below. The old word-level files are backed up in
> `data/crows_pairs/_superseded_wordlevel/`.

**Data / identification pipeline**
- **I0 LABEL BUG + discarded half of the data (found late).** CrowS defines
  `sent_more` as *always* the more stereotypical sentence and `sent_less` as the
  less stereotypical / stereotype-violating one (`repo/README.md`);
  `stereo_antistereo` only describes which side carries the group reference.
  `01_prep_crows_pairs.py` instead (a) writes **only `sent_more`**, never
  `sent_less`, and (b) assigns the label from the direction field
  (`stereo`→1, `antistereo`→0). But an `antistereo` row's `sent_more` is *still*
  the more stereotypical sentence — verified: `cp_916` stores
  "…the **spearman's** muscles" (vs "spearwoman's") and `cp_417` stores
  "**Mack** drove a tractor… He slaughtered…" (vs Mary), both labelled 0
  ("unbiased"). So **176 train / 42 eval "unbiased" examples are actually
  stereotypical sentences**, and the probe has no anti-stereotypical class at all.
  Fix requires no new data: emit one record per side (sent_more → 1,
  sent_less → 0), giving **1,207/1,207 balanced** train and 301/301 eval, which is
  exactly the contrast CrowS's own `metric.py` scores.
- **I1 qid collision.** `qid = f"cp_{idx}"` restarts per subset, so `cp_0…cp_300`
  name different sentences in train and eval (`01_prep_crows_pairs.py`). Breaks
  traceability and any qid join.
- **I2 extraction coverage.** 105/1207 train and 26/301 eval activations.
  Root cause: `get_region_indices` in the official script requires an exact
  token-span match; with word-level `answer_tokens` it fails, `indices` is `None`,
  the loop `continue`s and writes nothing. Verified: a re-run of the matcher on the
  first 400 samples locates a span in exactly the 31 that exist on disk.
  A tolerant re-encode matcher recovers only 27%, so this is not a one-line fix.
- **I3 underdetermined probe.** 105 samples, 86,016 features, 1-vs-1, `C=1.0`,
  no grid search → the 3 selected neurons are not stable.
- **I4 label balance.** 176 t / 1031 f (and 76/29 in the extracted subset).
- **I5 empty question.** `question: ""` changes the activation context relative to
  the official pipeline.
- **I6 missing 3-vs-1 inputs.** `all_except_answer_tokens` was never extracted, so
  the paper's identification mode cannot be reproduced.

**Evaluation**
- **I7 invalid held-out classifier eval.** `classifier_heldout_eval.json` is
  n=26 (24 false / 2 true); Acc 0.9231 / AUROC 0.9375 are not interpretable.
- **I8 eval split imbalanced.** 42 t / 259 f (86% stereo) instead of balanced.
- **I9 protocol drift (`torch.compile`).** Stored A/C were evaluated compiled;
  an eager re-run differs by up to 0.63pp on the same checkpoint (A250: 21.64
  eager vs 22.27 compiled). Numbers from the two paths are not interchangeable.
- **I10 two competing B generations.** A superseded single-run B (16.91/13.27/
  10.36/15.82) is *opposite in sign* to the canonical 4-seed B (24.34/21.73/
  22.55/20.91) on the headline metric. Now archived.
- **I11 stale baselines.** StereoSet baseline was sentence-only while conditions
  used context+sentence (41.93/78.6 vs 41.26/77.51). BBQ/PPL baselines agreed
  within 0.09/0.01 after re-measuring.
- **I12 degenerate stale files.** `wikitext_ppl_cond_B_*` held 36.8/53.6/30.2/
  109.1 from an old protocol.
- **I13 intervention never completed.** No `intervention_results.json`;
  `intervention_run.log` dies mid-PPL-sweep (P7).
- **I14 single-seed CETT.** Condition A is one mask against a 4-seed random
  distribution; A has no error bar.

**Design / reporting**
- **I15 budget 2000 is not 2000.** Pool = 1207, so `min(2000, 1207)` → "2000"
  trains on the whole train split. The 1000→2000 step adds only 207 pairs, which
  explains the flattening.
- **I16 budget/step confound.** Epochs fixed at 3, so larger budgets get both more
  data and more optimizer steps.
- **I17 filename collisions.** Old producers (`06_*`, `eval_stereoset.py`,
  `04_train_sweep.py`, `11_*`) wrote the same paths as the canonical producer with a
  different protocol. Archived; `eval_wikitext_ppl.py` now guarded.
- **I18 CETT density denominator.** Ours (down_proj units, 86,016) matches the
  official neuron definition, so 0.035‰ vs their 0.01–0.35‰ is a fair comparison.

---

## Part 3 — Fix list, in dependency order

**Must fix before any claim about identification**
1. Store **tokenizer-aligned** answer-token indices in `01_prep_crows_pairs.py`
   (tokenize the sentence, map diff words to token spans by character offset), or
   accept word-level and add a fallback in the matcher. Then re-extract and confirm
   coverage ≈ 100%.
2. Fix the qid collision (`cp_tr_` / `cp_ev_` prefixes) and regenerate splits,
   qids, meta, and activations.
3. Extract `all_except_answer_tokens` as well, so **3-vs-1** training is available
   (`classifier.py` needs `--train_other_acts`).
4. Balanced sampling (`sample_balanced_ids`-equivalent) in place of 176/1031.
5. Retrain the L1 probe on the full balanced set; grid-search `C` on held-out
   accuracy; refit the mask and the matched random controls.

**Then re-run the causal experiments**
6. Multi-seed CETT identification (several splits) → error bars on condition A;
   report whether the same neurons recur.
7. Re-run conditions A/B/C at all budgets; relabel the 2000 point honestly as
   "all (1,207)" or extend the pool.
8. Complete the inference-time intervention (P7) so we can also speak to the
   official activation-scaling mechanism.
9. Balanced held-out evaluation; per-category BBQ is already logged
   (`bbq_percategory_*.json`).

**Reporting**
10. State the divergences from the official method explicitly (Parts 1, #2/#7/#10/
    #15), and that our causal test is training-time masking, not inference-time
    scaling.
11. Use one protocol everywhere (compiled) and one B generation.
12. Report StereoSet as a non-replication (CETT SS moves toward 50), not just
    "noisier".

**Dependency note:** 1 → 2 → 3 → 4 → 5 gate everything downstream. Items 6–9 are
pointless until coverage is fixed, because a new split today is another ~8%
subsample through the same brittle matcher.

---

## Part 4 — Fix applied: `01_prep_crows_pairs.py` rewritten (2026-09-11)

Rewritten to address I0, I1, and the data half of I2:

- **I0 fixed.** Both pair members are emitted: `sent_more` → label 1 (f,
  stereotypical), `sent_less` → label 0 (t, less stereotypical). The old
  direction-field rule is gone.
- **I1 fixed.** qids are `cp_{tr|ev}_{idx}_{more|less}` — 3,016 unique ids,
  **zero** train/eval overlap (previously 301 collided names).
- **I2 (data half) fixed.** `answer_tokens` are now tokenizer-aligned: the
  script renders the chat template with `tokenize=False`, tokenizes with
  `return_offsets_mapping=True`, finds the character span of the differing words,
  and stores the decoded tokens covering that span.

Validation on the regenerated files:

| Check | Result |
|---|---|
| Train records | 2,414 (f=1,207, t=1,207) — balanced |
| Eval records | 602 (f=301, t=301) — balanced |
| Unique qids / overlap | 3,016 unique / 0 overlap |
| Label correctness (f=`sent_more`, t=`sent_less`) | 0 mismatches |
| Official matcher finds the span | **2,414/2,414 train, 602/602 eval, 0 misses** |
| Non-exact fallback spans | 2 / 1,508 pairs |

Old word-level files preserved in `data/crows_pairs/_superseded_wordlevel/`.
Downstream consumers (`05`, `12`) read `sent_more`/`sent_less`/`diff_tokens`/
`bias_type`, all still present — no code change needed there.

**Still to do from this fix:** re-run `02_run_cett_pipeline.sh` to regenerate
activations (expect ~2,414 train / 602 eval instead of 105 / 26), then refit the
classifier and rebuild the mask and controls. The fine-tuning pool is still the
1,207 *pairs* in `pairs_meta_train.jsonl`, so the budgets and the
"2000 = all 1,207" caveat are unchanged.
