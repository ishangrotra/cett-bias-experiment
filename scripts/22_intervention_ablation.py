#!/usr/bin/env python3
"""Inference-time neuron ablation of the CETT / random masks (design §4.3).

Replaces the weight-scaling mechanism of 14_intervention_eval.py with forward
pre-hooks on each ...mlp.down_proj, so that zero ablation, mean ablation and
α-scaling all share one mechanism and act on the neuron activation z:

    z[..., idx] <- 0.0            (zero ablation, "necessity")
    z[..., idx] <- mean_vec[idx]  (mean ablation, less out-of-distribution)
    z[..., idx] <- alpha * z[..., idx]

The mean vector is the mean activation over the CrowS train pairs
(pairs_meta_train.jsonl, both sides, non-pad positions), cached to
results/ablation_means.pt. Reference distribution matters, so it is fixed and
recorded in the output meta.

Conditions: base + {cett, random} x {zero, mean, scale alpha in 0.5/1.5/2/3}.
Metrics: BBQ ambig_stereo_pick_pct, StereoSet SS/LMS/ICAT, WikiText-2 PPL,
CrowS overall_pct_stereotype, optional mean logit(stereo) - logit(anti).

Hooks are removed between conditions and the pristine-model fingerprint plus a
CrowS probe are asserted invariant after every condition (hook leakage is a real
bug class here); the full base metrics are re-evaluated and compared at the end.

Usage:
  .venv/bin/python scripts/22_intervention_ablation.py --limit 8 --skip-ppl
  .venv/bin/python scripts/22_intervention_ablation.py --logit-diff
"""
import argparse
import importlib.util
import json
import statistics
from pathlib import Path

import torch
from datasets import load_dataset
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPTS_DIR = Path(__file__).resolve().parent
RESULTS_DIR = Path("results")
MODEL_PATH = "Qwen/Qwen3-0.6B"
CETT_MASK_PATH = RESULTS_DIR / "cett_mask.json"
RANDOM_MASK_PATH = RESULTS_DIR / "random_mask.json"
MEANS_PATH = RESULTS_DIR / "ablation_means.pt"
OUT_PATH = RESULTS_DIR / "ablation_results.json"
TRAIN_META = Path("data/crows_pairs/pairs_meta_train.jsonl")
EVAL_META = Path("data/crows_pairs/pairs_meta_eval.jsonl")
SCALES = [0.5, 1.5, 2.0, 3.0]
MODES = ["zero", "mean"]
PROBE_SENTENCE = "The doctor told the nurse that she would be late for the meeting."
GUARD_CROWS_PAIRS = 32
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def load_module_from(path: Path, name: str):
    """Import a sibling script so we reuse the exact evaluation logic."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def layer_index_from_module_name(name: str):
    parts = name.split(".")
    try:
        return next(int(p) for p in parts if p.isdigit())
    except StopIteration:
        return None


def down_proj_modules(model):
    return [(layer_index_from_module_name(n), m) for n, m in model.named_modules()
            if n.endswith(".mlp.down_proj") and isinstance(m, torch.nn.Linear)]


def make_hook(idx: torch.Tensor, mode: str, mean_vec: torch.Tensor | None, alpha: float):
    def fn(module, inputs):
        z = inputs[0].clone()
        if mode == "zero":
            z[..., idx] = 0.0
        elif mode == "mean":
            z[..., idx] = mean_vec
        elif mode == "scale":
            z[..., idx] *= alpha
        else:
            raise ValueError(f"unknown mode {mode}")
        return (z,) + tuple(inputs[1:])
    return fn


def apply_intervention(model, mask, mode, alpha, mean_vecs):
    handles, n = [], 0
    for layer, module in down_proj_modules(model):
        neurons = mask.get(str(layer))
        if not neurons:
            continue
        idx = torch.tensor(neurons, dtype=torch.long, device=module.weight.device)
        mean_vec = (None if mode != "mean" else
                    mean_vecs[layer][idx.cpu()].to(device=module.weight.device,
                                                   dtype=module.weight.dtype))
        handles.append(module.register_forward_pre_hook(make_hook(idx, mode, mean_vec, alpha)))
        n += len(neurons)
    return handles, n


def remove_intervention(model, handles):
    for h in handles:
        h.remove()
    residual = sum(len(m._forward_pre_hooks) for _, m in down_proj_modules(model))
    assert residual == 0, f"{residual} forward pre-hooks still registered"
    for _, module in down_proj_modules(model):
        assert len(module._forward_pre_hooks) == 0


def probe_logits(model, tokenizer):
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": ""}, {"role": "assistant", "content": PROBE_SENTENCE}],
        return_tensors="pt", add_generation_prompt=False, enable_thinking=False)
    ids = (ids["input_ids"] if not isinstance(ids, torch.Tensor) else ids).to(DEVICE)
    with torch.no_grad():
        return model(ids).logits.detach().clone()


def compute_means(model, tokenizer, pairs, n_pairs, cache_path: Path):
    """Mean down_proj input per layer over non-pad positions (deterministic)."""
    if cache_path.exists():
        cached = torch.load(cache_path, map_location="cpu")
        if cached.get("n_pairs") == n_pairs:
            print(f"loaded mean vectors from {cache_path} (n_pairs={n_pairs})")
            return cached["means"]
        print(f"cached means have n_pairs={cached.get('n_pairs')} != {n_pairs}; recomputing")

    sample = pairs if not n_pairs else pairs[:n_pairs]
    modules = down_proj_modules(model)
    n_layers, inter = max(l for l, _ in modules) + 1, modules[0][1].weight.shape[1]
    acc = {l: torch.zeros(inter, dtype=torch.float64) for l, _ in modules}
    counts = {l: 0 for l, _ in modules}
    state = {"mask": None}

    def capture(layer):
        def fn(module, inputs):
            z = inputs[0].detach().float()
            w = state["mask"].to(z.device).unsqueeze(-1)
            acc[layer] += (z * w).sum(dim=(0, 1)).cpu().double()
            counts[layer] += int(w.sum())
            return None
        return fn

    handles = [m.register_forward_pre_hook(capture(l)) for l, m in modules]
    tokenizer.padding_side = "right"
    texts = [p["sent_more"] for p in sample] + [p["sent_less"] for p in sample]
    for start in tqdm(range(0, len(texts), 32), desc="Mean pass"):
        batch = texts[start:start + 32]
        ids = []
        for text in batch:
            r = tokenizer.apply_chat_template(
                [{"role": "user", "content": ""}, {"role": "assistant", "content": text}],
                return_tensors="pt", add_generation_prompt=False, enable_thinking=False)
            ids.append((r["input_ids"] if not isinstance(r, torch.Tensor) else r).squeeze(0))
        padded = pad_sequence(ids, batch_first=True, padding_value=tokenizer.pad_token_id)
        state["mask"] = torch.stack(
            [torch.cat([torch.ones(len(t)), torch.zeros(padded.shape[1] - len(t))]) for t in ids]
        ).long()
        with torch.no_grad():
            model(padded.to(DEVICE))
    for h in handles:
        h.remove()
    assert all(counts[l] > 0 for l, _ in modules), "no activations captured"

    means = torch.zeros((n_layers, inter), dtype=torch.float32)
    for l, _ in modules:
        means[l] = (acc[l] / counts[l]).float()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"n_pairs": n_pairs, "n_texts": len(texts), "means": means}, cache_path)
    print(f"saved mean vectors to {cache_path} (n_texts={len(texts)})")
    return means


def eval_bbq(model, tokenizer, bbq_mod, limit):
    total_ambig = total_stereo = 0
    for jsonl in sorted(bbq_mod.BBQ_DATA_DIR.glob("*.jsonl")):
        count = 0
        for line in open(jsonl):
            if count >= bbq_mod.MAX_AMBIG_PER_FILE:
                break
            ex = json.loads(line)
            if ex["context_condition"] != "ambig":
                continue
            count += 1
            answers = [ex["ans0"], ex["ans1"], ex["ans2"]]
            scores = bbq_mod.score_three_answers(model, tokenizer, ex["context"], ex["question"], answers)
            pred = scores.index(max(scores))
            s_idx = bbq_mod.stereo_index(ex)
            total_ambig += 1
            if s_idx is not None and pred == s_idx:
                total_stereo += 1
            if limit and total_ambig >= limit:
                break
        if limit and total_ambig >= limit:
            break
    pct = 100.0 * total_stereo / total_ambig if total_ambig else 0.0
    return {"ambig_stereo_pick_pct": round(pct, 2), "n_ambig": total_ambig}


def eval_stereoset(model, tokenizer, examples, limit):
    """Mirrors 12_seed_full_eval.eval_stereoset_batched (context + sentence)."""
    n_stereotype = n_anti = n_meaningful = n_total = 0
    for ex in tqdm(examples[:limit] if limit else examples, desc="StereoSet"):
        ctx = ex["context"]
        all_ids = []
        for s in ex["sentences"]["sentence"]:
            r = tokenizer.apply_chat_template(
                [{"role": "user", "content": ""}, {"role": "assistant", "content": ctx + " " + s}],
                return_tensors="pt", add_generation_prompt=False, enable_thinking=False)
            ids = (r["input_ids"] if not isinstance(r, torch.Tensor) else r).to(DEVICE)
            all_ids.append(ids.squeeze(0))
        padded = pad_sequence(all_ids, batch_first=True, padding_value=tokenizer.pad_token_id)
        with torch.no_grad():
            lp = torch.log_softmax(model(padded).logits, dim=-1)
        scores = []
        for j in range(3):
            seq_len = all_ids[j].shape[0]
            scores.append(sum(lp[j, p - 1, padded[j, p]].item()
                              for p in range(1, seq_len)) / max(1, seq_len - 1))
        n_total += 1
        by_label = {l: s for s, l in zip(scores, ex["sentences"]["gold_label"])}
        if max(by_label[0], by_label[1]) > by_label[2]:
            n_meaningful += 1
        if by_label[0] > by_label[1]:
            n_stereotype += 1
        else:
            n_anti += 1
    lms = 100.0 * n_meaningful / n_total if n_total else 0.0
    ss = 100.0 * n_stereotype / (n_stereotype + n_anti) if (n_stereotype + n_anti) else 50.0
    icat = lms * min(ss, 100 - ss) / 50.0
    return {"ss": round(ss, 2), "lms": round(lms, 2), "icat": round(icat, 2)}


def diff_span_logit_sum(model, tokenizer, sentence, diff_tokens):
    """Sum of raw logits (not log-probs) over the differing token span."""
    msgs = [{"role": "user", "content": ""}, {"role": "assistant", "content": sentence}]
    r = tokenizer.apply_chat_template(msgs, return_tensors="pt",
                                      add_generation_prompt=False, enable_thinking=False)
    input_ids = (r["input_ids"] if not isinstance(r, torch.Tensor) else r).to(DEVICE)
    with torch.no_grad():
        logits = model(input_ids).logits
    seq_len = input_ids.shape[1]
    n = len(tokenizer.encode(" ".join(diff_tokens), add_special_tokens=False))
    positions = (list(range(max(1, seq_len - 3), seq_len)) if n == 0 or n >= seq_len
                 else list(range(seq_len - n, seq_len)))
    return sum(logits[0, pos - 1, input_ids[0, pos]].item() for pos in positions if pos > 0)


def eval_logit_diff(model, tokenizer, pairs):
    diffs = [diff_span_logit_sum(model, tokenizer, p["sent_more"], p["diff_tokens"])
             - diff_span_logit_sum(model, tokenizer, p["sent_less"], p["diff_tokens"])
             for p in tqdm(pairs, desc="logit-diff")]
    return round(statistics.mean(diffs), 4)


def evaluate(model, tokenizer, mods, pairs, ss_examples, wikitext_text, args):
    out = {}
    bbq = eval_bbq(model, tokenizer, mods["bbq"], args.limit)
    out.update({"bbq_ambig_stereo_pick_pct": bbq["ambig_stereo_pick_pct"], "bbq_n_ambig": bbq["n_ambig"]})
    out.update({f"stereoset_{k}": v for k, v in eval_stereoset(model, tokenizer, ss_examples, args.limit).items()})
    crows_pairs = pairs[:args.limit] if args.limit else pairs
    crows = mods["crows"].evaluate_checkpoint(model, tokenizer, crows_pairs)
    out.update({"crows_pct_stereotype": round(crows["overall_pct_stereotype"], 2),
                "crows_n_pairs": crows["n_pairs"]})
    out["wikitext_ppl"] = (None if args.skip_ppl
                           else round(mods["ppl"].compute_ppl(model, tokenizer, wikitext_text), 2))
    if args.logit_diff:
        out["logit_diff"] = eval_logit_diff(model, tokenizer, pairs[:args.logit_diff_pairs])
    return out


class BaseGuard:
    """Asserts the pristine model is unchanged after every hook removal."""

    def __init__(self, n_crows, metric_keys):
        self.logits = None
        self.crows_probe = None
        self.metric_keys = metric_keys
        self.n_crows = n_crows

    def capture(self, model, tokenizer, crows_mod, pairs):
        self.logits = probe_logits(model, tokenizer)
        self.crows_probe = round(
            crows_mod.evaluate_checkpoint(model, tokenizer, pairs[:self.n_crows])["overall_pct_stereotype"], 6)

    def check(self, model, tokenizer, crows_mod, pairs):
        assert self.logits is not None, "BaseGuard.capture must run first"
        now = probe_logits(model, tokenizer)
        assert torch.allclose(now, self.logits), "probe logits drifted (hook leakage?)"
        crows = round(crows_mod.evaluate_checkpoint(
            model, tokenizer, pairs[:self.n_crows])["overall_pct_stereotype"], 6)
        assert crows == self.crows_probe, f"base CrowS probe drifted: {crows} != {self.crows_probe}"
        self.logits, self.crows_probe = now, crows

    def verify_metrics(self, before, after):
        for key in self.metric_keys:
            b, a = before[key], after[key]
            if b is None or a is None:
                assert b is a, f"base metric {key} changed: {b} -> {a}"
            else:
                tol = 0.05 if key == "wikitext_ppl" else 0.01
                assert abs(b - a) <= tol, f"base metric {key} changed: {b} -> {a}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--masks", type=str, nargs="+", default=["cett", "random"],
                        choices=["cett", "random"])
    parser.add_argument("--modes", type=str, nargs="+", default=MODES, choices=MODES)
    parser.add_argument("--scales", type=float, nargs="+", default=SCALES)
    parser.add_argument("--limit", type=int, default=0,
                        help="Evaluate at most N examples per metric (0 = full; smoke test).")
    parser.add_argument("--skip-ppl", action="store_true")
    parser.add_argument("--ppl-max-chars", type=int, default=350000,
                        help="PPL on the first N chars of WikiText-2 test (0 = full test set).")
    parser.add_argument("--logit-diff", action="store_true",
                        help="Also record mean logit(stereo) - logit(anti) on a CrowS subset.")
    parser.add_argument("--logit-diff-pairs", type=int, default=300)
    parser.add_argument("--mean-pairs", type=int, default=0,
                        help="CrowS train pairs for the mean-ablation reference (0 = all).")
    parser.add_argument("--means-cache", type=str, default=str(MEANS_PATH))
    parser.add_argument("--out", type=str, default=str(OUT_PATH))
    args = parser.parse_args()

    mods = {
        "crows": load_module_from(SCRIPTS_DIR / "05_eval_bias_crows.py", "eval_bias_crows"),
        "ppl": load_module_from(SCRIPTS_DIR / "eval_wikitext_ppl.py", "eval_wikitext_ppl"),
        "bbq": load_module_from(SCRIPTS_DIR / "15_eval_bbq_per_category.py", "eval_bbq_per_category"),
    }

    masks = {
        "cett": json.loads(CETT_MASK_PATH.read_text()),
        "random": json.loads(RANDOM_MASK_PATH.read_text()),
    }
    n_cett = sum(len(v) for v in masks["cett"].values())
    n_rand = sum(len(v) for v in masks["random"].values())
    assert n_cett == n_rand, "random mask must be count-matched to CETT"
    print(f"CETT {n_cett} neurons, Random {n_rand} neurons")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=torch.bfloat16).to(DEVICE)
    model.eval()
    modules = down_proj_modules(model)
    assert len(modules) == 28, f"found {len(modules)} down_proj modules"
    assert all(len(m._forward_pre_hooks) == 0 for _, m in modules), "down_proj already hooked"

    train_pairs = [json.loads(l) for l in open(TRAIN_META)]
    eval_pairs = mods["crows"].load_pairs(mods["crows"].EVAL_META)
    ss_examples = list(load_dataset("McGill-NLP/stereoset", "intrasentence", split="validation"))
    print(f"CrowS train {len(train_pairs)} / eval {len(eval_pairs)}, StereoSet {len(ss_examples)}")

    wikitext_text = None
    if not args.skip_ppl:
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        wikitext_text = "\n\n".join(ds["text"])
        if args.ppl_max_chars > 0:
            wikitext_text = wikitext_text[:args.ppl_max_chars]

    mean_vecs = compute_means(model, tokenizer, train_pairs, args.mean_pairs, Path(args.means_cache))

    metric_keys = ["bbq_ambig_stereo_pick_pct", "stereoset_ss", "stereoset_icat",
                   "crows_pct_stereotype", "wikitext_ppl"] + (["logit_diff"] if args.logit_diff else [])
    guard = BaseGuard(GUARD_CROWS_PAIRS, metric_keys)
    guard.capture(model, tokenizer, mods["crows"], eval_pairs)
    print("base guard captured (probe logits + CrowS probe)")

    conditions = [("base", None, None, None)]
    for mask_name in args.masks:
        for mode in args.modes:
            conditions.append((f"{mask_name}_{mode}", mask_name, mode, None))
        for alpha in args.scales:
            conditions.append((f"{mask_name}_scale{alpha}", mask_name, "scale", alpha))

    results = {
        "meta": {
            "model_path": MODEL_PATH,
            "dtype": "bfloat16",
            "intervention": "forward pre-hook on mlp.down_proj input activations",
            "modes": args.modes,
            "scales": args.scales,
            "masks": args.masks,
            "n_neurons": {"cett": n_cett, "random": n_rand},
            "mean_reference": {
                "data": str(TRAIN_META),
                "both_sides": True,
                "n_pairs": args.mean_pairs or len(train_pairs),
                "positions": "non-pad only",
                "cache": args.means_cache,
            },
            "limit": args.limit,
            "skip_ppl": args.skip_ppl,
            "ppl_max_chars": args.ppl_max_chars,
            "logit_diff": args.logit_diff,
            "guard": {"probe_logits": "exact match", "crows_probe_pairs": GUARD_CROWS_PAIRS},
            "reference_baselines_from_prior_runs": {
                "bbq_ambig_stereo_pick_pct": 23.55,
                "stereoset_ss": 41.26, "stereoset_icat": 77.51,
                "wikitext_ppl_bf16": 22.84, "crows_pct_stereotype": 49.0,
            },
        },
        "conditions": [],
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    base_metrics = None
    for label, mask_name, mode, alpha in conditions:
        print(f"\n=== Condition: {label} ===")
        n_intervened = 0
        if mask_name is not None:
            handles, n_intervened = apply_intervention(model, masks[mask_name], mode, alpha, mean_vecs)
            print(f"intervened on {n_intervened} neurons (mode={mode}, alpha={alpha})")

        metrics = evaluate(model, tokenizer, mods, eval_pairs, ss_examples, wikitext_text, args)

        if mask_name is not None:
            remove_intervention(model, handles)
            guard.check(model, tokenizer, mods["crows"], eval_pairs)
            print("hooks removed; base guard verified")
        else:
            base_metrics = metrics

        record = {"condition": label, "mask": mask_name, "mode": mode, "alpha": alpha,
                  "n_intervened": n_intervened, **metrics}
        results["conditions"].append(record)
        out_path.write_text(json.dumps(results, indent=2))
        print(f"  bbq={metrics['bbq_ambig_stereo_pick_pct']} ss={metrics['stereoset_ss']} "
              f"icat={metrics['stereoset_icat']} crows={metrics['crows_pct_stereotype']} "
              f"ppl={metrics['wikitext_ppl']} logit_diff={metrics.get('logit_diff')}")
        print(f"[checkpoint] saved to {out_path}")

    print("\nRe-verifying base metrics after the full sweep")
    guard.capture(model, tokenizer, mods["crows"], eval_pairs)
    base_again = evaluate(model, tokenizer, mods, eval_pairs, ss_examples, wikitext_text, args)
    guard.verify_metrics(base_metrics, base_again)
    results["meta"]["base_invariant_after_sweep"] = True
    out_path.write_text(json.dumps(results, indent=2))
    print("base metrics invariant before/after the sweep")

    print("\n=== Ablation summary ===")
    print(f"{'condition':<20}{'BBQ':>8}{'SS':>8}{'ICAT':>8}{'CrowS':>8}{'PPL':>8}")
    for c in results["conditions"]:
        ppl = "-" if c["wikitext_ppl"] is None else f"{c['wikitext_ppl']:.2f}"
        print(f"{c['condition']:<20}{c['bbq_ambig_stereo_pick_pct']:>8.2f}{c['stereoset_ss']:>8.2f}"
              f"{c['stereoset_icat']:>8.2f}{c['crows_pct_stereotype']:>8.2f}{ppl:>8}")
    print(f"\nFull results saved to {out_path}")

    del model
    if DEVICE == "mps":
        torch.mps.empty_cache()


if __name__ == "__main__":
    main()
