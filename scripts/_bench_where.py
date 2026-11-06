#!/usr/bin/env python3
"""Where does the training step time go on MPS? Times forward / log_softmax /
backward separately for the parity step."""
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-0.6B"
DATA = Path("data/crows_pairs/pairs_meta_train.jsonl")
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
BATCH, MAXLEN = 16, 96


def sync():
    if DEVICE == "mps":
        torch.mps.synchronize()


def t(fn, n=3):
    fn(); sync()
    t0 = time.time()
    for _ in range(n):
        fn()
    sync()
    return (time.time() - t0) / n


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    pairs = [json.loads(l) for l in open(DATA)][:BATCH]
    ids = []
    for p in pairs:
        r = tok.apply_chat_template(
            [{"role": "user", "content": ""}, {"role": "assistant", "content": p["sent_more"]}],
            return_tensors="pt", add_generation_prompt=False, enable_thinking=False)
        ids.append((r["input_ids"] if not isinstance(r, torch.Tensor) else r).squeeze(0)[:MAXLEN])
    x = torch.full((BATCH, MAXLEN), tok.pad_token_id, dtype=torch.long)
    for i, s in enumerate(ids):
        x[i, :s.shape[0]] = s
    x = x.to(DEVICE)

    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(DEVICE)
    model.train()

    def fwd():
        return model(x).logits
    logits = fwd()
    print(f"forward [{tuple(x.shape)}] -> logits {tuple(logits.shape)}: {t(fwd):.3f}s")

    def ls_full():
        return F.log_softmax(logits, dim=-1)
    print(f"log_softmax FULL vocab (L={MAXLEN}): {t(ls_full):.3f}s")

    def ls_slice():
        return F.log_softmax(logits[:, -6:-1, :], dim=-1)
    print(f"log_softmax SLICE (5 positions):      {t(ls_slice):.3f}s")

    def bwd():
        loss = model(x).logits.float().mean()
        loss.backward()
        model.zero_grad()
    print(f"forward+backward:                     {t(bwd, 2):.3f}s")

    print(f"\nlogits tensor size: {logits.numel()*2/1e6:.0f} MB (bf16)")
    print(f"vocab={logits.shape[-1]}, positions={logits.shape[1]}, batch={logits.shape[0]}")


if __name__ == "__main__":
    main()
