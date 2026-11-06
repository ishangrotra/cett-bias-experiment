# Design: selection baselines + inference-time ablation

Status: **plan** (nothing implemented yet). Target: Qwen3-0.6B, CETT bias-neuron experiment
in `/Users/ishan/research/cett_bias_experiment`.

---

## 1. Why

Current experiment compares three arms: **A** = CETT mask (68 neurons, gradient-masked),
**B** = sparsity-matched random mask, **C** = full fine-tuning. Findings: A beats B only at
budget 1000 (2.8 pp); B is tied/worse elsewhere; C wins at 500 and 2000; the previous strong
result was an artifact of a broken mask.

Two gaps:

1. **Random is the weakest possible baseline.** It only shows the *selection* beats chance.
   It cannot answer "would just picking the largest neurons work?". The H-Neurons paper
   itself uses only a random baseline ([1], §2), so adding stronger selection baselines is
   new rigour, not a replication.
2. **The causal test is the wrong kind.** H-Neurons tests causality with **inference-time
   activation scaling** `z_j <- α·z_j`, α∈[0,3] ([1], §6.2.1). We test it by *training-time
   gradient masking*. An inference-time ablation makes our result comparable to theirs and
   answers "are these neurons necessary?".

### Literature cross-check (what "the right way" is)

| Question | Standard practice | Source |
|---|---|---|
| Neuron-selection baseline | random, **count-matched** | H-Neurons §2 [1] |
| Salience metrics for sparse FT | magnitude, gradient, **SNIP** (`|g⊙θ|`), FORCE, Taylor-FO, SynFlow, GRaSP, Fisher | SPEFT survey [2] |
| Which salience wins | **gradient-based** consistently best; magnitude weak; 2nd-order no better; static ≈ dynamic | [2] §4 |
| Efficiency baseline | **LoRA / PiSSA at matched trainable params** | [2] §4.1 |
| Ablation protocol | **zero** ablation (necessity) and **mean** ablation (less OOD); avoid pure ablation where patching possible | Zhang & Nanda [3] §2.5 |
| Ablation controls | random/placebo component; use **continuous** metrics (logit-difference), not only discrete | [3] §3.2, §4 |

Two consequences we adopt:
- Baselines to add: **magnitude**, **SNIP**, **CETT-top-k (no probe)**. Keep random + full FT.
- Ablation: run **zero** and **mean** ablation plus **α-scaling**, each with a matched random control.

---

## 2. Scope / non-goals

In scope:
- 3 new selection methods, each selecting **68 neurons** (same cardinality as CETT), trained
  and evaluated under the identical protocol.
- A **strict-sparse** training variant (see §4.2) — freeze everything, train only selected columns.
- Inference-time ablation (zero / mean / α) of the CETT mask with random control.

Out of scope (note in paper): LoRA at matched params (would be a 4th training arm; cheap to add
later, listed as optional task T7), multi-seed CETT, other models.

---

## 3. High-level design

```
                 ┌───────────────────────────┐
                 │  results/cett_mask.json    │  (68 neurons, exists)
                 │  results/random_mask.json  │  (68, exists)
                 └────────────┬──────────────┘
                              │
  data/activations/answer_tokens/*.npy ──┐
  base model weights ───────────────────┼──► 20_build_selection_masks.py
                                        │        ├── mask_magnitude.json
                                        │        ├── mask_snip.json
                                        │        └── mask_cett_topk.json
                                        ▼
                            19_train_fast.py  (extended: --mask-json / --strict / --tag)
                                        │
                    ┌───────────────────┴────────────────────┐
                    ▼                                        ▼
        results/checkpoints/cond_{M,S,T}_budget_N     (strict variants: _strict)
                    │
                    ▼
        eval: 15_eval_bbq_per_category.py + stereoset + ppl + crows   (existing)
                    │
                    ▼
              23_plot_selection_baselines.py  → figure + table

  base model ──► 22_intervention_ablation.py (hooks on down_proj)
                    ├── zero ablation
                    ├── mean ablation
                    └── alpha scaling
                 with {cett, random} masks  →  results/ablation_results.json
```

---

## 4. Detailed design

### 4.0 Shared facts (do not change)

- Model `Qwen/Qwen3-0.6B`, `dtype=torch.bfloat16`, `DEVICE="mps"`.
- `down_proj` = `nn.Linear(3072 -> 1024)`, `weight.shape == [1024, 3072]`.
  **A neuron `j` is column `j` of `down_proj.weight`.** Per-neuron salience is a scalar per column.
- Mask JSON format (existing): `{"<layer_idx>": [neuron_idx, ...], ...}` keyed by string layer.
- Training protocol (existing, keep fixed): parity loss `|score(more) − score(less)|`, AdamW
  `lr=2e-5`, `batch=16`, `epochs=3`, `PAD_LEN=64`, prompt = chat template with **empty user turn**,
  budgets {250,500,1000,2000}.
- Eval protocol (existing): BBQ `ambig_stereo_pick_pct` (100 ambig/file, 1100 total), StereoSet
  SS/ICAT (context+sentence), WikiText-2 PPL, CrowS held-out `overall_pct_stereotype`.
- Baselines for reference: BBQ base 23.55, StereoSet SS 41.26 / ICAT 77.51, PPL 22.83, CrowS 49.0.

### 4.1 File A — `scripts/20_build_selection_masks.py` (new)

Builds three mask JSONs, each with exactly `N = sum(len(v) for v in cett_mask.values())` = 68
neurons. **Global** top-k over all 28×3072 neurons (standard pruning choice), then group into
layers for the mask JSON. Document that global ≠ per-layer-matched (the random control stays
per-layer matched, as in `03_build_random_mask.py`).

```python
# LLD (function signatures)
def load_cett_mask() -> dict[str, list[int]]
def per_neuron_scores() -> dict[str, np.ndarray]   # key -> shape (28, 3072)
def topk_mask(scores: np.ndarray, k: int) -> dict[str, list[int]]
def main() -> None
```

Scores:
- **magnitude**: `s[l, j] = || W_down[l][:, j] ||_2`. Load base model, snapshot weights.
- **snip**: `s[l, j] = || grad_W[l][:, j] ⊙ W_down[l][:, j] ||_2`, where `grad_W` is
  `∂ℓ/∂W_down` for the **parity loss** on a fixed sample (use 256 CrowS train pairs, seed 42,
  `batch=16`, one forward/backward, no optimizer step). Reuse the loss from `19_train_fast.py`
  (`masked_sum`) with `mask_dict=None` so all grads flow.
- **cett_topk**: `s[l, j] = mean over train samples of CETT_answer[l, j]`. Read
  `data/activations/answer_tokens/act_<qid>.npy` (shape `(28, 3072)`), average over all
  `train_qids.json` f + t entries. No model needed.

Outputs (each `{layer: [idx,...]}`, 68 total):
`results/mask_magnitude.json`, `results/mask_snip.json`, `results/mask_cett_topk.json`.
Also write `results/selection_mask_summary.json` with per-mask layer histograms.

Edge cases: verify `sum(len(v)) == 68` for each; verify no duplicate indices; skip empty layers.

### 4.2 File B — extend `scripts/19_train_fast.py` (edit, do not fork)

Add three CLI args so any mask can be trained by the same code path:

```
--mask-json PATH        # explicit mask file (default: condition-driven, as today)
--tag STR               # override output name; default derives from condition
--strict                # strict-sparse variant (see below)
--freeze-nonmask        # alias of --strict (pick one name)
```

New condition tags: `M` (magnitude), `S` (snip), `T` (cett_topk). Mapping added to `main()`:
`M -> mask_magnitude.json`, `S -> mask_snip.json`, `T -> mask_cett_topk.json`.

Output dirs:
- masked-gradient (default): `results/checkpoints/cond_{X}_budget_{N}`
- strict: `results/checkpoints/strict_{X}_budget_{N}`

**Strict-sparse semantics** (new; this is the SPEFT-standard `θ = θ0 + θsp` form):
- ALL parameters get `requires_grad_(False)`.
- Only `down_proj.weight[:, idx]` for `idx` in the mask get `requires_grad_(True)`.
  Implement by registering `param.grad` slicing in the optimizer step, because a `Parameter`
  cannot be partially frozen: simplest correct approach is to **zero grads of everything except
  the mask columns** (i.e. `zero_non_mask_grads` extended to all params), and additionally zero
  the down_proj grads *outside* mask columns. AdamW will still apply weight decay to frozen
  params — to avoid that, build `opt = AdamW([p for p in ...], ...)` is not enough for partial
  tensors; instead use a **gradient hook that zeros non-selected entries everywhere** and pass
  `weight_decay=0.0` in strict mode. Document this.
- Everything else (loss, lr, epochs, batch) identical.

Keep default behaviour byte-identical to today when the new flags are absent (regression guard):
`python scripts/19_train_fast.py --conditions A C --budgets 250` must reproduce the existing
losses (A/250: 0.2293 / 0.2557 / 0.1122).

### 4.3 File C — `scripts/22_intervention_ablation.py` (new)

Near-copy of `14_intervention_eval.py`, but:
- Uses **forward hooks on `down_proj`** (input = neuron activation `z`) rather than weight
  scaling, so that zero *and mean* ablation share one mechanism:
  ```python
  def make_hook(idx: torch.Tensor, mode: str, mean_vec: torch.Tensor | None, alpha: float):
      def fn(module, inputs):
          z = inputs[0].clone()
          if mode == "zero":  z[..., idx] = 0.0
          elif mode == "mean": z[..., idx] = mean_vec[idx]
          elif mode == "scale": z[..., idx] *= alpha
          return (z,) + tuple(inputs[1:])
      return fn
  ```
  Register with `module.register_forward_pre_hook(fn)` on each `...mlp.down_proj`.
- **Mean vector**: computed once from a reference pass over the CrowS train pairs
  (`pairs_meta_train.jsonl`, both sides), mean of `z` over all non-pad positions,
  per layer, shape `(3072,)`. Cache to `results/ablation_means.pt`. Deterministic.
- Conditions swept: `{base}` × `{zero, mean, scale α∈{0,0.5,1.5,2,3}}` × `{cett, random}`.
  (α=0 duplicate of zero → skip; keep α=0.5 as the "hard suppress" point.)
- Metrics per condition: BBQ `ambig_stereo_pick_pct` (via `15_eval_bbq_per_category.py`
  importable functions), StereoSet SS/ICAT, WikiText-2 PPL, CrowS `overall_pct_stereotype`.
  Add `--skip-ppl` like the existing script.
- Output: `results/ablation_results.json`, checkpointed after every condition (like `14`).
- Assert hook removal between conditions (`remove()`), and re-verify base metrics unchanged
  before/after each intervention (guard against hook leakage — a real bug class here).
- **Optional continuous metric** (Zhang & Nanda [3] recommend): mean
  `logit(stereo) − logit(anti)` over the pair on a 300-pair CrowS subset, recorded alongside
  the discrete % — cheap and less threshold-sensitive. Flag `--logit-diff`.

### 4.4 File D — `scripts/23_plot_selection_baselines.py` (new)

- Reads `summary.json` + per-condition eval JSONs for tags {A(cett), B(random), C(full),
  M, S, T} × {masked, strict}.
- Emits `results/selection_baselines.png`: BBQ vs budget, one line per method; shaded random band.
- Emits `results/selection_baselines_table.csv`.
- Pure plotting; no model, no GPU. Follow style of `08_plot_results.py`.

### 4.5 Reuse (no new code)

- BBQ eval: `15_eval_bbq_per_category.py` (already has per-category + a CLI).
- StereoSet/PPL: functions in `12_seed_full_eval.py` (or `16` / `eval_wikitext_ppl.py`).
- CrowS: `05_eval_bias_crows.py`.
- Mask building for random: `03_build_random_mask.py` (unchanged).

---

## 5. Experiment matrix

Cardinality 68 every arm. Budgets {250,500,1000,2000}.

| Arm | mask | train mode | checkpoints | purpose |
|---|---|---|---|---|
| A | cett | masked-grad (exists) | `cond_A_budget_N` | reference |
| B | random (4 seeds) | masked-grad (exists) | `seed{S}_b{N}` | chance control |
| C | none | full FT (exists) | `cond_C_budget_N` | upper ref |
| M | magnitude | masked-grad + strict | `cond_M_budget_N`, `strict_M_budget_N` | "just pick big neurons" |
| S | snip | masked-grad + strict | `cond_S_budget_N`, `strict_S_budget_N` | best salience per [2] |
| T | cett_topk | masked-grad + strict | `cond_T_budget_N`, `strict_T_budget_N` | probe vs no-probe |

Training runs = 3 methods × 4 budgets × 2 modes = **24** new (same as last sweep, ~5 h at
~5 s/step; with the sleep risk, run in one uninterrupted block).

Ablation = base model only, **no training**: `1 base + 2 masks × (2 ablations + 4 α) = 17`
conditions × 4 metrics. BBQ ~2 min + StereoSet ~1 min + PPL ~1 min + CrowS ~1 min ⇒ ~5 min
per condition ⇒ **~1.5 h**.

---

## 6. Ordering

1. T1 `20_build_selection_masks.py` + sanity (counts, no dupes, layer histograms).
2. T2 extend `19_train_fast.py` + regression guard (reproduce A/250 losses exactly).
3. T3 launch training sweep (24 runs) in background; monitor.
4. T4 `22_intervention_ablation.py`; smoke-test on 20 examples before full run.
5. T5 eval all new checkpoints (reuse existing eval scripts).
6. T6 `23_plot_selection_baselines.py`; write results into paper.
7. T7 (optional) LoRA/PiSSA at 68-column-equivalent params as the efficiency baseline.

---

## 7. Risks / caveats to state in the paper

- **Masked-grad ≠ sparse FT.** Because only `down_proj` grads are masked (attention, up/gate,
  embeddings, lm_head still train), arms A/B/M/S/T train nearly the same parameter count.
  Hence the **strict** arm is the scientifically meaningful "sparse vs full" test; the
  masked-grad arm tests only *which* down_proj columns move. Say this explicitly.
- **Global top-k vs per-layer matched**: magnitude/SNIP/CETT-topk use global ranking; the random
  control is per-layer matched to CETT. Not identical distributions — note it.
- **SNIP is data-dependent**: computed on 256 fixed pairs, seed 42; report the sample.
- **Mean ablation reference distribution** matters; we use CrowS train pairs. State it.
- **Zero ablation is out-of-distribution** ([3] §2.5); expect it to also damage PPL — that is
  the capability control, not a failure.
- Ablation hooks must be fully removed between conditions; assert base metrics are invariant.
- A/C remain single-seed.

---

## 8. Sources (cross-check)

[1] Gao et al., *H-Neurons: On the Existence, Impact, and Origin of Hallucination-Associated
Neurons in LLMs*, arXiv:2512.01797 — https://arxiv.org/abs/2512.01797 (random count-matched
baseline §2; C grid-search on accuracy + TriviaQA-under-suppression §6.1.3; activation scaling
α∈[0,3] §6.2.1; balanced 1000/1000, 10× consistency, GPT-4o answer-token spans §6.1.1).

[2] Liu et al., *Refining Salience-Aware Sparse Fine-Tuning Strategies for Language Models*,
arXiv:2412.13488 — https://arxiv.org/abs/2412.13488 (8 salience metrics §3.2; gradient-based
best, magnitude weak §4.1; static≈dynamic §4.3; LoRA/PiSSA at matched params §4.1).

[3] Heimersheim & Nanda, *How to use and interpret activation patching*, arXiv:2404.15255 —
https://arxiv.org/abs/2404.15255 (zero vs mean ablation §2.5; necessity/sufficiency §3; use
continuous logit-difference metrics, avoid discrete-only §4; random/placebo controls §3.2).

[4] SNIP (Lee et al.) — https://arxiv.org/abs/1810.02340 (connection sensitivity `|g⊙θ|`).
