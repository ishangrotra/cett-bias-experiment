#!/usr/bin/env python3
"""Perplexity on WikiText-2 test set with sliding-window evaluation.

Usage:
    .venv/bin/python scripts/eval_wikitext_ppl.py
    .venv/bin/python scripts/eval_wikitext_ppl.py --checkpoint results/checkpoints/cond_A_budget_1000
"""
import argparse
import json
import math
from pathlib import Path

import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

RESULTS_DIR = Path("results")
WINDOW = 1024       # context window size
STRIDE = 512        # sliding window stride
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def compute_ppl(model, tokenizer, text: str) -> float:
    """Sliding-window PPL using flat token IDs."""
    lines = text.split("\n")
    all_ids = []
    for line in lines:
        if not line.strip():
            continue
        ids = tokenizer.encode(line, add_special_tokens=False)
        all_ids.extend(ids)

    seq_len = len(all_ids)
    print(f"  Total tokens: {seq_len}")
    device = next(model.parameters()).device

    n_windows = (seq_len - WINDOW) // STRIDE + 1
    nlls = []
    pbar = tqdm(total=n_windows, desc="PPL windows", unit="win")
    for start in range(0, seq_len, STRIDE):
        if start + WINDOW > seq_len:
            break
        end = start + WINDOW
        chunk = torch.tensor([all_ids[start:end]], dtype=torch.long, device=device)
        target = chunk.clone()

        with torch.no_grad():
            out = model(chunk, labels=target)
        nlls.append(out.loss.item())
        pbar.update(1)

    pbar.close()
    avg_nll = sum(nlls) / len(nlls)
    return math.exp(avg_nll)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to checkpoint dir. Omit for baseline.")
    parser.add_argument("--force", action="store_true",
                        help="Allow overwriting a canonical condition PPL file "
                             "(different protocol; for debugging only).")
    args = parser.parse_args()

    if args.checkpoint:
        ckpt_path = Path(args.checkpoint)
        print(f"Loading checkpoint from {ckpt_path}")
        label = ckpt_path.name
    else:
        print("Loading baseline model (Qwen/Qwen3-0.6B)")
        label = "baseline"

    out_path = RESULTS_DIR / f"wikitext_ppl_{label}.json"
    # This script runs float32 with no torch.compile and a per-window loss, which
    # is a different protocol from the canonical condition PPL produced by
    # 12_seed_full_eval.py (bf16 + torch.compile + batched windows). Writing to
    # the same filename would silently replace a canonical A/C result.
    if (label.startswith("cond_") or label.startswith("B_")) and not args.force:
        raise SystemExit(
            f"Refusing to overwrite canonical result {out_path} with a "
            f"different-protocol PPL. Use 12_seed_full_eval.py <cond> <budget> eval "
            f"for condition PPL, or pass --force to override.")

    if args.checkpoint:
        model = AutoModelForCausalLM.from_pretrained(ckpt_path, torch_dtype=torch.float32).to(DEVICE)
    else:
        model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", torch_dtype=torch.float32).to(DEVICE)

    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model.eval()
    print(f"Device: {DEVICE}")

    print("Loading WikiText-2 test split...")
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(ds["text"])
    print(f"  Raw text length: {len(text)} chars")

    print("Computing sliding-window perplexity...")
    print(f"  window={WINDOW}, stride={STRIDE}")
    ppl = compute_ppl(model, tokenizer, text)

    print(f"\nWikiText-2 PPL: {ppl:.2f}")

    result = {
        "ppl": round(ppl, 2),
        "window": WINDOW,
        "stride": STRIDE,
        "checkpoint": label,
    }

    out_path = RESULTS_DIR / f"wikitext_ppl_{label}.json"
    # This script runs float32 with no torch.compile and a per-window loss, which
    # is a different protocol from the canonical condition PPL produced by
    # 12_seed_full_eval.py (bf16 + torch.compile + batched windows). Writing to
    # the same filename would silently replace a canonical A/C result.
    if (label.startswith("cond_") or label.startswith("B_")) and not args.force:
        raise SystemExit(
            f"Refusing to overwrite canonical result {out_path} with a "
            f"different-protocol PPL. Use 12_seed_full_eval.py <cond> <budget> eval "
            f"for condition PPL, or pass --force to override.")
    out_path.write_text(json.dumps(result, indent=2))
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
