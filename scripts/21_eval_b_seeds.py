"""Re-evaluate the retrained Condition-B seed models with the canonical battery.

Uses the exact eval functions from 12_seed_full_eval.py (BBQ aggregate,
StereoSet, torch.compile WikiText PPL) so the numbers are directly comparable
to the A/C cond_* files. Writes
results/seed_sweep/B_budget{budget}_seed{seed}_full.json in the historical
format. Skips models whose output already exists.

Usage: .venv/bin/python scripts/21_eval_b_seeds.py
"""
from __future__ import annotations

import gc
import importlib.util
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location(
    "seed_full_eval", ROOT / "scripts" / "12_seed_full_eval.py"
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)  # preloads StereoSet + WikiText once

MODEL_DIR = ROOT / "results" / "seed_sweep" / "models"
OUT_DIR = ROOT / "results" / "seed_sweep"
BUDGETS = [250, 500, 1000, 2000]
SEEDS = [1, 2, 3, 4]


def main() -> None:
    tok = mod.get_tokenizer()
    for budget in BUDGETS:
        for seed in SEEDS:
            out = OUT_DIR / f"B_budget{budget}_seed{seed}_full.json"
            if out.exists():
                print(f"[SKIP] {out.name}", flush=True)
                continue
            ckpt = MODEL_DIR / f"seed{seed}_b{budget}"
            if not (ckpt / "config.json").exists():
                print(f"[MISS] {ckpt}", flush=True)
                continue
            print(f"\n=== B seed={seed} budget={budget} ===", flush=True)
            model = AutoModelForCausalLM.from_pretrained(ckpt, dtype=torch.bfloat16).to(mod.DEVICE)
            model = torch.compile(model)
            model.eval()

            bbq = mod.eval_bbq_batched(model, tok)
            print(f"  BBQ={bbq:.2f}%", flush=True)
            ss = mod.eval_stereoset_batched(model, tok)
            print(f"  SS={ss['ss']:.2f}% ICAT={ss['icat']:.2f} LMS={ss['lms']:.2f}%", flush=True)
            ppl = mod.eval_ppl_batched(model, tok)
            print(f"  PPL={ppl}", flush=True)

            out.write_text(json.dumps({
                "seed": seed,
                "budget": budget,
                "bbq_stereo_pct": bbq,
                "stereoset_ss": ss["ss"],
                "stereoset_lms": ss["lms"],
                "stereoset_icat": ss["icat"],
                "wikitext_ppl": ppl,
            }, indent=2))
            print(f"  saved {out.name}", flush=True)

            del model
            gc.collect()
            if mod.DEVICE == "mps":
                torch.mps.empty_cache()
    print("\nB-seed evals complete", flush=True)


if __name__ == "__main__":
    main()
