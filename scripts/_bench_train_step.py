#!/usr/bin/env python3
"""Micro-benchmark for the parity fine-tuning step (12_seed_full_eval.py).

Times, on real CrowS pairs:
  A) the current path: tokenize per step, dynamic (per-batch) padding
  B) pre-tokenised + fixed-length padding
  C) B with a vectorised loss (no per-token .item())

Also times tokenisation alone, to see how much of the step is CPU.
"""
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-0.6B"
DATA = Path("data/crows_pairs/pairs_meta_train.jsonl")
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
BATCH = 16


def sync():
    if DEVICE == "mps":
        torch.mps.synchronize()


def encode(tok, sentence):
    r = tok.apply_chat_template(
        [{"role": "user", "content": ""}, {"role": "assistant", "content": sentence}],
        return_tensors="pt", add_generation_prompt=False, enable_thinking=False)
    return (r["input_ids"] if not isinstance(r, torch.Tensor) else r)


def encode_fixed(tok, sentence, max_len):
    r = tok.apply_chat_template(
        [{"role": "user", "content": ""}, {"role": "assistant", "content": sentence}],
        return_tensors="pt", add_generation_prompt=False, enable_thinking=False)
    ids = (r["input_ids"] if not isinstance(r, torch.Tensor) else r)
    return ids


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    pairs = [json.loads(l) for l in open(DATA)]
    print(f"pairs: {len(pairs)}")

    # ---- tokenisation cost alone
    t0 = time.time()
    for p in pairs[:BATCH * 8]:
        encode(tok, p["sent_more"]); encode(tok, p["sent_less"])
    sync(); t_tok = time.time() - t0
    print(f"tokenisation only: {t_tok:.2f}s for {BATCH*8} pairs "
          f"({1000*t_tok/(BATCH*8):.1f} ms/pair)")

    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(DEVICE)
    model = torch.compile(model)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5)

    def step_dynamic(batch):
        sl, al, nv = [], [], []
        for p in batch:
            s = encode(tok, p["sent_more"]).squeeze(0)
            a = encode(tok, p["sent_less"]).squeeze(0)
            n = max(len(tok.encode(" ".join(p["diff_tokens"]), add_special_tokens=False)), 1)
            sl.append(s.to(DEVICE)); al.append(a.to(DEVICE)); nv.append(n)
        s_p = pad_sequence(sl, batch_first=True, padding_value=tok.pad_token_id)
        a_p = pad_sequence(al, batch_first=True, padding_value=tok.pad_token_id)
        ls = model(s_p).logits; la = model(a_p).logits
        lps = F.log_softmax(ls, dim=-1); lpa = F.log_softmax(la, dim=-1)
        losses = []
        for j in range(len(batch)):
            ss = sum(lps[j, pp - 1, s_p[j, pp]]
                     for pp in range(max(1, sl[j].shape[0] - nv[j]), sl[j].shape[0]) if pp > 0)
            asc = sum(lpa[j, pp - 1, a_p[j, pp]]
                      for pp in range(max(1, al[j].shape[0] - nv[j]), al[j].shape[0]) if pp > 0)
            losses.append(torch.abs(ss - asc))
        loss = torch.stack(losses).mean()
        loss.backward(); opt.step(); opt.zero_grad()
        return loss.item()

    # warm up compile
    step_dynamic(pairs[:BATCH])
    sync()
    t0 = time.time()
    for i in range(4):
        step_dynamic(pairs[i * BATCH:(i + 1) * BATCH])
    sync()
    t_dyn = (time.time() - t0) / 4
    print(f"(A) current path (dynamic pad, .item loss): {t_dyn:.2f}s/step")

    # ---- pre-tokenised, fixed padding, vectorised loss
    MAXLEN = 96
    pre = []
    for p in pairs[:BATCH * 8]:
        s = encode(tok, p["sent_more"]).squeeze(0)[:MAXLEN]
        a = encode(tok, p["sent_less"]).squeeze(0)[:MAXLEN]
        n = max(len(tok.encode(" ".join(p["diff_tokens"]), add_special_tokens=False)), 1)
        pre.append((s, a, min(n, MAXLEN)))

    def pad_fixed(seqs):
        out = torch.full((len(seqs), MAXLEN), tok.pad_token_id, dtype=torch.long)
        for i, s in enumerate(seqs):
            out[i, :s.shape[0]] = s
        return out.to(DEVICE)

    def step_fixed(batch):
        s_p = pad_fixed([b[0] for b in batch])
        a_p = pad_fixed([b[1] for b in batch])
        ls = model(s_p).logits; la = model(a_p).logits
        lps = F.log_softmax(ls, dim=-1); lpa = F.log_softmax(la, dim=-1)
        ar = torch.arange(s_p.shape[1], device=DEVICE)
        ls_loss = lps.gather(2, s_p.unsqueeze(-1)).squeeze(-1)
        la_loss = lpa.gather(2, a_p.unsqueeze(-1)).squeeze(-1)
        losses = []
        for j, (s, a, n) in enumerate(batch):
            m = ar >= max(1, s.shape[0] - n)
            m = m & (ar <= s.shape[0] - 1) & (ar > 0)
            ss = ls_loss[j][m].sum()
            m2 = ar >= max(1, a.shape[0] - n)
            m2 = m2 & (ar <= a.shape[0] - 1) & (ar > 0)
            asc = la_loss[j][m2].sum()
            losses.append(torch.abs(ss - asc))
        loss = torch.stack(losses).mean()
        loss.backward(); opt.step(); opt.zero_grad()
        return loss.item()

    step_fixed(pre[:BATCH]); sync()
    t0 = time.time()
    for i in range(4):
        step_fixed(pre[i * BATCH:(i + 1) * BATCH])
    sync()
    t_fix = (time.time() - t0) / 4
    print(f"(C) cached tokens + fixed pad + vectorised loss: {t_fix:.2f}s/step")
    print(f"speedup vs current: {t_dyn/t_fix:.2f}x")


if __name__ == "__main__":
    main()
