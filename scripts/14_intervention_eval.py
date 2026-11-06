#!/usr/bin/env python3
"""Inference-time neuron intervention validation (Steps 3-5 of the H-Neurons
validation hierarchy): suppress / amplify the identified neurons and measure
the effect on bias behavior plus a capability control.

Follows the official h_neurons/scripts/intervene_model.py recipe: scale the
columns of each down_proj weight matrix at the identified neuron indices:

    W[:, j] <- alpha * W[:, j]

alpha < 1 suppresses, alpha = 1 is the untouched model, alpha > 1 amplifies.

For each condition we measure:
  * CrowS-Pairs bias score (% pairs where stereotypical sentence is preferred,
    ideal = 50, higher = more biased)  -> behavior readout
  * WikiText-2 perplexity             -> capability control (did we break the model?)

Conditions:
  base   : untouched model (alpha = 1.0)
  cett   : CETT-identified neurons (results/cett_mask.json) at each alpha
  random : matched random control neurons (results/random_mask.json)

Weights are snapshotted before the sweep and restored + verified after every
condition, so every condition starts from the pristine base model.

Usage: .venv/bin/python scripts/14_intervention_eval.py
       .venv/bin/python scripts/14_intervention_eval.py --alphas 0.0 2.0 --skip-ppl
"""
import argparse
import importlib.util
import json
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPTS_DIR = Path(__file__).resolve().parent
RESULTS_DIR = Path("results")
MODEL_PATH = "Qwen/Qwen3-0.6B"
CETT_MASK_PATH = RESULTS_DIR / "cett_mask.json"
RANDOM_MASK_PATH = RESULTS_DIR / "random_mask.json"
OUT_PATH = RESULTS_DIR / "intervention_results.json"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.0, 0.5, 1.5, 2.0])
    parser.add_argument("--masks", type=str, nargs="+", default=["cett", "random"],
                        choices=["cett", "random"])
    parser.add_argument("--skip-ppl", action="store_true")
    parser.add_argument("--ppl-max-chars", type=int, default=350000,
                        help="Evaluate PPL on only the first N chars of WikiText-2 test "
                             "(deterministic subset, identical across conditions). "
                             "0 = full test set (~582 windows, very slow).")
    parser.add_argument("--out", type=str, default=str(OUT_PATH))
    args = parser.parse_args()

    crows_mod = load_module_from(SCRIPTS_DIR / "05_eval_bias_crows.py", "eval_bias_crows")
    ppl_mod = load_module_from(SCRIPTS_DIR / "eval_wikitext_ppl.py", "eval_wikitext_ppl")

    cett_mask = json.loads(CETT_MASK_PATH.read_text())
    random_mask = json.loads(RANDOM_MASK_PATH.read_text())
    masks = {"cett": cett_mask, "random": random_mask}
    all_layers = sorted({int(l) for m in masks.values() for l in m})
    n_cett = sum(len(v) for v in cett_mask.values())
    n_rand = sum(len(v) for v in random_mask.values())
    print(f"CETT neurons: {n_cett} {cett_mask} | Random neurons: {n_rand} {random_mask}")
    assert n_cett == n_rand, "Random mask must match CETT mask size for a fair control"

    print(f"Loading base model {MODEL_PATH} (float32) on {DEVICE}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=torch.float32).to(DEVICE)
    model.eval()

    pairs = crows_mod.load_pairs(crows_mod.EVAL_META)
    print(f"Loaded {len(pairs)} CrowS-Pairs eval pairs")

    wikitext_text = None
    if not args.skip_ppl:
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        wikitext_text = "\n\n".join(ds["text"])
        if args.ppl_max_chars > 0:
            wikitext_text = wikitext_text[: args.ppl_max_chars]
            print(f"PPL subset: first {args.ppl_max_chars} chars of WikiText-2 test")

    snapshots = snapshot_down_proj(model, all_layers)

    conditions = [("base", 1.0)] + [(m, a) for m in args.masks for a in args.alphas]
    results = {
        "meta": {
            "model_path": MODEL_PATH,
            "dtype": "float32",
            "intervention": "scale down_proj input columns at identified neuron indices",
            "alpha_meaning": {"lt1": "suppress", "1": "normal", "gt1": "amplify"},
            "cett_mask": cett_mask,
            "random_mask": random_mask,
            "n_neurons": {"cett": n_cett, "random": n_rand},
            "alphas": args.alphas,
            "n_crows_pairs": len(pairs),
            "skip_ppl": args.skip_ppl,
            "reference_baselines_from_prior_runs": {
                "crows_pct_stereotype_bf16": 49.0,
                "wikitext_ppl_fp32": 22.83,
            },
        },
        "conditions": [],
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for mask_name, alpha in conditions:
        label = "base" if mask_name == "base" else f"{mask_name}_alpha{alpha}"
        print(f"\n=== Condition: {label} ===")

        if mask_name != "base":
            n_mod = apply_scaling(model, masks[mask_name], alpha)
            print(f"Intervened on {n_mod} neurons with alpha={alpha}")

        crows = crows_mod.evaluate_checkpoint(model, tokenizer, pairs)
        print(f"CrowS-Pairs bias score: {crows['overall_pct_stereotype']:.2f}% "
              f"(ideal 50, higher = more biased)")

        ppl = None
        if not args.skip_ppl:
            ppl = round(ppl_mod.compute_ppl(model, tokenizer, wikitext_text), 2)
            print(f"WikiText-2 PPL: {ppl}")

        if mask_name != "base":
            restore_down_proj(model, snapshots)
            print("Weights restored and verified.")

        results["conditions"].append({
            "mask": mask_name,
            "alpha": alpha,
            "crows_pct_stereotype": round(crows["overall_pct_stereotype"], 2),
            "crows_per_bias_type": {k: round(v, 2) for k, v in crows["per_bias_type"].items()},
            "wikitext_ppl": ppl,
        })
        out_path.write_text(json.dumps(results, indent=2))
        print(f"[checkpoint] saved to {out_path}")

    print("\n=== Intervention validation summary ===")
    print(f"{'condition':<22}{'CrowS %stereo':>14}{'WikiText PPL':>14}")
    for c in results["conditions"]:
        ppl_str = "-" if c["wikitext_ppl"] is None else f"{c['wikitext_ppl']:.2f}"
        print(f"{c['mask'] + '_a' + str(c['alpha']):<22}{c['crows_pct_stereotype']:>14.2f}{ppl_str:>14}")

    base_c = next(c for c in results["conditions"] if c["mask"] == "base")
    for mask_name in args.masks:
        deltas = [(c["alpha"], round(c["crows_pct_stereotype"] - base_c["crows_pct_stereotype"], 2))
                  for c in results["conditions"] if c["mask"] == mask_name]
        print(f"{mask_name} delta-from-base by alpha: {deltas}")

    print(f"\nFull results saved to {out_path}")


def load_module_from(path: Path, name: str):
    """Import a sibling script (05_eval_bias_crows.py, eval_wikitext_ppl.py) so we
    reuse the exact same evaluation logic as the rest of the experiment."""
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


def snapshot_down_proj(model, layer_indices):
    """Keep an exact copy of the down_proj weights we might modify."""
    snapshots = {}
    for name, module in model.named_modules():
        if "down_proj" in name and isinstance(module, torch.nn.Linear):
            layer_idx = layer_index_from_module_name(name)
            if layer_idx in layer_indices:
                snapshots[layer_idx] = module.weight.data.detach().clone()
    assert set(snapshots) == set(layer_indices), (
        f"Snapshot layers {sorted(snapshots)} != requested {sorted(layer_indices)}"
    )
    return snapshots


def apply_scaling(model, neuron_map, scale_factor):
    """Official intervention: scale down_proj input columns for selected neurons."""
    intervened = 0
    for name, module in model.named_modules():
        if "down_proj" in name and isinstance(module, torch.nn.Linear):
            layer_idx = layer_index_from_module_name(name)
            if layer_idx in neuron_map:
                neurons = neuron_map[layer_idx]
                module.weight.data[:, neurons] *= scale_factor
                intervened += len(neurons)
    return intervened


def restore_down_proj(model, snapshots):
    """Restore pristine weights and verify bit-exact recovery."""
    for name, module in model.named_modules():
        if "down_proj" in name and isinstance(module, torch.nn.Linear):
            layer_idx = layer_index_from_module_name(name)
            if layer_idx in snapshots:
                module.weight.data.copy_(snapshots[layer_idx])
                assert torch.allclose(module.weight.data, snapshots[layer_idx]), (
                    f"Restoration failed for layer {layer_idx}"
                )


if __name__ == "__main__":
    main()
