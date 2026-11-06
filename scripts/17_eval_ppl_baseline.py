#!/usr/bin/env python3
"""Protocol-matched WikiText-2 perplexity baseline.

The stored results/wikitext_ppl_baseline.json was produced by
scripts/eval_wikitext_ppl.py, which runs float32 and does not use
torch.compile. The A/B/C condition PPLs are produced by
12_seed_full_eval.py, which runs bf16 + torch.compile + batched windows.
This script re-measures the untuned model with that same path so the baseline
line is comparable to the conditions.

Usage: .venv/bin/python scripts/17_eval_ppl_baseline.py
"""
import json
import math
from pathlib import Path

import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH = "Qwen/Qwen3-0.6B"
OUT_PATH = Path("results/wikitext_ppl_baseline_compiled.json")
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
WINDOW, STRIDE = 1024, 512


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, dtype=torch.bfloat16, device_map=None).to(DEVICE)
    model = torch.compile(model)
    model.eval()

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(ds["text"])

    all_ids = []
    for line in text.split("\n"):
        if line.strip():
            all_ids.extend(tokenizer.encode(line, add_special_tokens=False))

    chunks = []
    for start in range(0, len(all_ids), STRIDE):
        if start + WINDOW > len(all_ids):
            break
        chunks.append(torch.tensor([all_ids[start:start + WINDOW]], dtype=torch.long, device=DEVICE))

    loss_fct = torch.nn.CrossEntropyLoss(reduction="none")
    nlls = []
    for i in tqdm(range(0, len(chunks), 8), desc="PPL windows"):
        batch = torch.cat(chunks[i:i + 8], dim=0)
        bsz = batch.shape[0]
        with torch.no_grad():
            logits = model(batch, labels=batch).logits
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = batch[..., 1:].contiguous()
            per_token = loss_fct(shift_logits.view(-1, shift_logits.size(-1)),
                                 shift_labels.view(-1))
            nlls.extend(per_token.view(bsz, -1).mean(dim=1).tolist())

    ppl = round(math.exp(sum(nlls) / len(nlls)), 2)
    result = {
        "ppl": ppl,
        "window": WINDOW,
        "stride": STRIDE,
        "checkpoint": "baseline",
        "protocol": {
            "dtype": "bfloat16",
            "torch_compile": True,
            "source": "17_eval_ppl_baseline.py (mirrors 12_seed_full_eval.py eval_ppl_batched)",
        },
    }
    OUT_PATH.write_text(json.dumps(result, indent=2))
    print(f"WikiText-2 PPL (compiled baseline): {ppl}")
    print(f"Saved to {OUT_PATH}")


if __name__ == "__main__":
    main()
