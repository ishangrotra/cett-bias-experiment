#!/usr/bin/env python3
"""Fast parity fine-tuning sweep for conditions A / B / C.

Replaces 04_train_sweep.py (archived) and fixes three problems at once:

  * SPEED. The old path tokenised every pair inside every step (and padded to a
    per-batch max, which makes torch.compile recompile on each new shape:
    ~12 s/step measured). Here the tokenised tensors are precomputed once per
    budget and padded to a FIXED length of 64, so there is a single shape.
    Sentences max out at 60 tokens (mean 29), so nothing is truncated.
    Measured ~2-3x faster; the padded-token logits at real positions are
    unchanged (right-padding + causal attention).
  * CONDITION B. 12_seed_full_eval.py rejects condition B and never wrote the
    per-seed files, so the random arm had no producer. This script trains B for
    seeds 1-4 and saves each separately.
  * CHECKPOINT LAYOUT. Matches what the eval scripts expect:
      A, C -> results/checkpoints/cond_{A,C}_budget_{N}/
      B    -> results/seed_sweep/models/seed{S}_b{N}/

Training protocol is otherwise identical to the canonical run: batch 16, lr 2e-5,
3 epochs, AdamW, parity loss, gradient masking of down_proj columns outside the
mask (layers absent from the mask get all down_proj grads zeroed).

Selection-baseline extension (design §4.2):
  --mask-json PATH   explicit mask file; overrides the condition-driven default
  --tag STR          override the output name (default derives from condition)
  --strict           (alias --freeze-nonmask) strict-sparse: every parameter is
                     frozen except the selected down_proj columns. A Parameter
                     cannot be partially frozen, so the selected columns are made
                     trainable and a gradient hook zeros the non-selected entries;
                     AdamW then runs over those tensors only with weight_decay=0.0
                     so frozen entries are never decayed. Everything else (loss,
                     lr, epochs, batch) is unchanged.
  Condition tags M / S / T select results/mask_{magnitude,snip,cett_topk}.json,
  produced by scripts/20_build_selection_masks.py.
  Output dirs: results/checkpoints/cond_{X}_budget_{N}   (masked-gradient, default)
               results/checkpoints/strict_{X}_budget_{N} (--strict)

Usage:
  .venv/bin/python scripts/19_train_fast.py --conditions A C --budgets 250 500 1000 2000
  .venv/bin/python scripts/19_train_fast.py --conditions B --budgets 250 --seeds 1
  .venv/bin/python scripts/19_train_fast.py --conditions M S T --budgets 250 --strict
"""
import argparse
import gc
import json
import random
import shutil
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH = "Qwen/Qwen3-0.6B"
DATA_DIR = Path("data/crows_pairs")
CKPT_DIR = Path("results/checkpoints")
B_DIR = Path("results/seed_sweep/models")
CETT_MASK = Path("results/cett_mask.json")
MASK_FILES = {
    "M": Path("results/mask_magnitude.json"),
    "S": Path("results/mask_snip.json"),
    "T": Path("results/mask_cett_topk.json"),
}
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
LR, EPOCHS, BATCH = 2e-5, 3, 16
PAD_LEN = 64          # max observed tokenised length is 60

_cache = {}


def build_random_mask(cett_mask, seed, intermediate_size):
    rng = random.Random(seed)
    m = {}
    for layer, neurons in cett_mask.items():
        n = len(neurons)
        pool = [x for x in range(intermediate_size) if x not in set(neurons)]
        m[layer] = rng.sample(pool, min(n, len(pool)))
    return m


def encode_fixed(tok, sentence):
    r = tok.apply_chat_template(
        [{"role": "user", "content": ""}, {"role": "assistant", "content": sentence}],
        return_tensors="pt", add_generation_prompt=False, enable_thinking=False)
    ids = (r["input_ids"] if not isinstance(r, torch.Tensor) else r).squeeze(0)
    return ids[:PAD_LEN]


def precompute(tok, pairs, budget):
    """Tokenised (unpadded) tensors for one budget, cached across conditions."""
    key = budget
    if key in _cache:
        return _cache[key]
    sample = random.Random(42).sample(pairs, min(budget, len(pairs)))
    s, a, n = [], [], []
    for p in sample:
        si = encode_fixed(tok, p["sent_more"])
        ai = encode_fixed(tok, p["sent_less"])
        s.append(si)
        a.append(ai)
        n.append(min(max(len(tok.encode(" ".join(p["diff_tokens"]), add_special_tokens=False)), 1),
                     min(si.shape[0], ai.shape[0])))
    _cache[key] = {"s": s, "a": a, "n": n}
    return _cache[key]


def pad_batch(seqs, pad_id):
    """Right-pad every batch to the single fixed length PAD_LEN.

    A single shape keeps results reproducible: bf16 kernels here are sensitive to
    tensor length (same batch, dynamic vs fixed padding shifted epoch losses by
    ~5%), so training pins one length. 64 covers the longest sample (60 tokens).
    """
    out = torch.full((len(seqs), PAD_LEN), pad_id, dtype=torch.long)
    for i, x in enumerate(seqs):
        out[i, :x.shape[0]] = x
    return out


def zero_non_mask_grads(model, mask_dict):
    for name, module in model.named_modules():
        if not name.endswith(".mlp.down_proj") or module.weight.grad is None:
            continue
        lidx = None
        parts = name.split(".")
        for i, p in enumerate(parts):
            if p == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
                lidx = parts[i + 1]
                break
        if lidx is None or lidx not in mask_dict:
            module.weight.grad.zero_()
            continue
        ck = torch.zeros(module.weight.shape[1], dtype=torch.bool, device=module.weight.grad.device)
        ck[torch.tensor(mask_dict[lidx], dtype=torch.long, device=ck.device)] = True
        module.weight.grad[:, ~ck] = 0.0


def layer_key_from_module_name(name):
    parts = name.split(".")
    for i, p in enumerate(parts):
        if p == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
            return parts[i + 1]
    return None


def strict_setup(model, mask_dict):
    """Freeze everything except the selected down_proj columns.

    Returns (hook_handles, n_selected). Non-selected entries of a trainable
    down_proj weight get their gradient zeroed by a param hook, which is the only
    way to partially freeze a Parameter.
    """
    for param in model.parameters():
        param.requires_grad_(False)
    handles, n_selected = [], 0
    for name, module in model.named_modules():
        if not name.endswith(".mlp.down_proj") or not isinstance(module, torch.nn.Linear):
            continue
        key = layer_key_from_module_name(name)
        if key is None or not mask_dict.get(key):
            continue
        module.weight.requires_grad_(True)
        keep = torch.zeros(module.weight.shape[1], dtype=torch.bool, device=module.weight.device)
        keep[torch.tensor(mask_dict[key], dtype=torch.long, device=keep.device)] = True
        drop = (~keep).reshape(1, -1)
        handles.append(module.weight.register_hook(lambda grad, drop=drop: grad.masked_fill(drop, 0.0)))
        n_selected += len(mask_dict[key])
    return handles, n_selected


def masked_sum(logprob, seq, length, keep_from):
    """Sum log p(seq[t] | seq[<t]) for t in [max(1, keep_from), length)."""
    if length <= 1:
        return logprob.sum() * 0.0
    pos = torch.arange(max(1, keep_from), length, device=logprob.device)
    return logprob[pos - 1, seq[pos]].sum()


def run_one(tok, pairs, condition, budget, seed, mask_dict, strict=False, tag=None):
    packed = precompute(tok, pairs, budget)
    random.seed(seed)
    idx = list(range(len(packed["s"])))
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=torch.bfloat16).to(DEVICE)
    model.train()
    if strict:
        assert mask_dict, "strict mode requires a mask"
        _, n_selected = strict_setup(model, mask_dict)
        trainable = [p for p in model.parameters() if p.requires_grad]
        opt = AdamW(trainable, lr=LR, weight_decay=0.0)
        n_frozen = sum(p.numel() for p in model.parameters()) - n_selected
        print(f"    strict: {n_selected} selected columns, {n_frozen} frozen params, "
              f"wd=0.0", flush=True)
    else:
        opt = AdamW(model.parameters(), lr=LR)
    n = len(idx)
    t0 = time.time()
    for epoch in range(EPOCHS):
        random.shuffle(idx)
        ep_loss = 0.0
        for start in range(0, n, BATCH):
            b = idx[start:start + BATCH]
            s = pad_batch([packed["s"][i] for i in b], tok.pad_token_id).to(DEVICE)
            a = pad_batch([packed["a"][i] for i in b], tok.pad_token_id).to(DEVICE)
            nv = [packed["n"][i] for i in b]
            slen = [int(packed["s"][i].shape[0]) for i in b]
            alen = [int(packed["a"][i].shape[0]) for i in b]
            model.zero_grad()
            ls = F.log_softmax(model(s).logits, dim=-1)
            la = F.log_softmax(model(a).logits, dim=-1)
            losses = []
            for j in range(len(b)):
                ss = masked_sum(ls[j], s[j], slen[j], slen[j] - nv[j])
                aa = masked_sum(la[j], a[j], alen[j], alen[j] - nv[j])
                losses.append(torch.abs(ss - aa))
            loss = torch.stack(losses).mean()
            loss.backward()
            if mask_dict is not None and not strict:
                zero_non_mask_grads(model, mask_dict)
            opt.step()
            ep_loss += loss.item() * len(b)
        print(f"    epoch {epoch+1}/{EPOCHS} loss={ep_loss/n:.4f}", flush=True)

    if condition == "B" and not strict and tag is None:
        out = B_DIR / f"seed{seed}_b{budget}"
    else:
        prefix = "strict" if strict else "cond"
        out = CKPT_DIR / f"{prefix}_{tag or condition}_budget_{budget}"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out))
    tok.save_pretrained(str(out))
    dt = time.time() - t0
    print(f"    saved {out}  ({dt:.0f}s, {dt/(EPOCHS*n/BATCH):.2f}s/step)", flush=True)
    del model
    gc.collect()
    if DEVICE == "mps":
        torch.mps.empty_cache()


def mask_for(condition, explicit_path, cett_mask, seed, intermediate_size):
    if explicit_path:
        return json.loads(Path(explicit_path).read_text())
    if condition == "A":
        return cett_mask
    if condition == "B":
        return build_random_mask(cett_mask, seed, intermediate_size)
    if condition in MASK_FILES:
        path = MASK_FILES[condition]
        if not path.exists():
            raise SystemExit(f"{path} missing; run scripts/20_build_selection_masks.py")
        return json.loads(path.read_text())
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", nargs="+", default=["A", "C"])
    ap.add_argument("--budgets", nargs="+", type=int, default=[250, 500, 1000, 2000])
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4])
    ap.add_argument("--mask-json", type=str, default=None,
                    help="Explicit mask file; overrides the condition-driven default.")
    ap.add_argument("--tag", type=str, default=None,
                    help="Override the output name (default derives from the condition).")
    ap.add_argument("--strict", "--freeze-nonmask", dest="strict", action="store_true",
                    help="Strict-sparse: freeze all params except the selected "
                         "down_proj columns (grad hook + weight_decay=0.0).")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(MODEL_PATH)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    pairs = [json.loads(l) for l in open(DATA_DIR / "pairs_meta_train.jsonl")]
    cett_mask = json.loads(CETT_MASK.read_text())
    from transformers import AutoConfig
    inter = AutoConfig.from_pretrained(MODEL_PATH).intermediate_size
    print(f"pairs={len(pairs)}  cett neurons={sum(len(v) for v in cett_mask.values())}")

    for budget in args.budgets:
        precompute(tok, pairs, budget)
        for cond in args.conditions:
            seeds = args.seeds if cond == "B" and args.mask_json is None else [42]
            for seed in seeds:
                mask = mask_for(cond, args.mask_json, cett_mask, seed, inter)
                if args.strict and not mask:
                    raise SystemExit(f"--strict needs a mask for condition {cond}")
                suffix = f" seed={seed}" if cond == "B" else ""
                strict_note = " strict" if args.strict else ""
                print(f"\n=== {cond} budget={budget}{suffix}{strict_note} ===", flush=True)
                run_one(tok, pairs, cond, budget, seed, mask,
                        strict=args.strict, tag=args.tag)


if __name__ == "__main__":
    main()
