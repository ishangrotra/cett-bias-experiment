#!/usr/bin/env python3
"""
Multi-seed full eval across conditions and budgets. batch_size=16 (use
this for all conditions to ensure consistent training dynamics).

Usage:
    .venv/bin/python scripts/12_seed_full_eval.py <A|B|C> <budget> train   # Phase 1
    .venv/bin/python scripts/12_seed_full_eval.py <A|B|C> <budget> eval    # Phase 2
    .venv/bin/python scripts/12_seed_full_eval.py <A|B|C> <budget> both    # Full pipeline

Condition A = CETT mask, B = Random mask (4 seeds), C = Full FT (no mask).
"""
import json, random, math, gc, sys, time, shutil, statistics
from pathlib import Path

import torch, torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.optim import AdamW
from tqdm import tqdm
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH = "Qwen/Qwen3-0.6B"
DATA_DIR = Path("data/crows_pairs")
BBQ_DATA_DIR = Path("data/bbq/repo/data")
RESULTS_DIR = Path("results/seed_sweep")
CKPT_DIR = RESULTS_DIR / "models"
CETT_MASK_PATH = Path("results/cett_mask.json")
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
LR, EPOCHS = 2e-5, 3
SEEDS = [1, 2, 3, 4]
BATCH_SIZE = 16
WINDOW, STRIDE = 1024, 512
MAIN_RESULTS = Path("results")  # overwrite old cond_* result files here

# ── Preload datasets once ────────────────────────────────────────
print("Preloading datasets...", flush=True)
ss_examples = list(load_dataset("McGill-NLP/stereoset", "intrasentence", split="validation"))
wikitext_ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
wikitext_text = "\n\n".join(wikitext_ds["text"])
print(f"  StereoSet: {len(ss_examples)} ex  WikiText: {len(wikitext_text)} chars", flush=True)

all_pairs = [json.loads(l) for l in open(DATA_DIR / "pairs_meta_train.jsonl")]
cett_mask = json.loads(CETT_MASK_PATH.read_text())
from transformers import AutoConfig
intermediate_size = AutoConfig.from_pretrained(MODEL_PATH).intermediate_size


def get_pairs(budget):
    return random.Random(42).sample(all_pairs, min(budget, len(all_pairs)))


def build_random_mask(seed):
    rng = random.Random(seed)
    m = {}
    for layer_idx, neurons in cett_mask.items():
        n = len(neurons)
        pool = [x for x in range(intermediate_size) if x not in set(neurons)]
        m[layer_idx] = rng.sample(pool, min(n, len(pool)))
    return m

def build_mask_for_cond(condition):
    """Return mask dict for condition (A=cett, B=random-seed42, C=None)."""
    if condition == "A":
        return cett_mask
    elif condition == "B":
        return build_random_mask(42)
    return None  # C

def zero_non_mask_grads(model, mask_dict):
    for name, module in model.named_modules():
        if not name.endswith(".mlp.down_proj") or module.weight.grad is None: continue
        parts = name.split(".")
        lidx = None
        for i, p in enumerate(parts):
            if p == "layers" and i+1 < len(parts) and parts[i+1].isdigit(): lidx = parts[i+1]; break
        if lidx is None or lidx not in mask_dict: module.weight.grad.zero_(); continue
        ck = torch.zeros(module.weight.shape[1], dtype=torch.bool, device=module.weight.grad.device)
        ck[torch.tensor(mask_dict[lidx], dtype=torch.long, device=ck.device)] = True
        module.weight.grad[:, ~ck] = 0.0

def encode(tokenizer, sentence):
    r = tokenizer.apply_chat_template(
        [{"role": "user", "content": ""}, {"role": "assistant", "content": sentence}],
        return_tensors="pt", add_generation_prompt=False, enable_thinking=False)
    return r["input_ids"] if not isinstance(r, torch.Tensor) else r

# ═══════════════════════════════════════════════════════════════════
# PHASE 1: TRAIN
# ═══════════════════════════════════════════════════════════════════
def train(condition, budget, seed=42):
    random.seed(seed)
    pairs = get_pairs(budget)
    ckpt_dir = Path("results/checkpoints") / f"cond_{condition}_budget_{budget}"
    if ckpt_dir.exists() and (ckpt_dir / "config.json").exists():
        print(f"[SKIP] Condition {condition} budget {budget} already trained", flush=True)
        return

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    if tokenizer.pad_token_id is None: tokenizer.pad_token_id = tokenizer.eos_token_id

    print(f"\n--- Training {condition}/{budget}/seed{seed} ---", flush=True)
    mask_dict = build_mask_for_cond(condition)
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=torch.bfloat16).to(DEVICE)
    model = torch.compile(model)
    model.train()
    opt = AdamW(model.parameters(), lr=LR)

    for epoch in range(EPOCHS):
        random.shuffle(pairs); epoch_loss = 0.0
        bar = tqdm(range(0, len(pairs), BATCH_SIZE), desc=f"  {condition} b{budget} e{epoch+1}", leave=False)
        for start_idx in bar:
            batch = pairs[start_idx:start_idx + BATCH_SIZE]
            losses = compute_batch_loss(model, tokenizer, batch, mask_dict)
            loss = losses.mean()
            loss.backward()
            if mask_dict is not None:
                zero_non_mask_grads(model, mask_dict)
            opt.step()
            opt.zero_grad()
            epoch_loss += loss.item() * len(batch)
            bar.set_postfix(loss=f"{loss.item():.3f}")
        print(f"  {condition} b{budget} e{epoch+1} avg_loss={epoch_loss/len(pairs):.4f}", flush=True)

    ckpt_dir.parent.mkdir(parents=True, exist_ok=True)
    if ckpt_dir.exists(): shutil.rmtree(ckpt_dir)
    model.save_pretrained(ckpt_dir)
    print(f"  Checkpoint saved to {ckpt_dir}", flush=True)
    del model; gc.collect()
    if DEVICE == "mps": torch.mps.empty_cache()


def compute_batch_loss(model, tokenizer, batch, mask_dict):
    """Forward a batch of pairs in parallel, return per-pair losses."""
    stereo_ids_list = []
    anti_ids_list = []
    stereo_lens = []
    anti_lens = []
    n_vals = []

    for pair in batch:
        s = encode(tokenizer, pair["sent_more"]).squeeze(0)
        a = encode(tokenizer, pair["sent_less"]).squeeze(0)
        n = max(len(tokenizer.encode(" ".join(pair["diff_tokens"]), add_special_tokens=False)), 1)
        stereo_ids_list.append(s.to(DEVICE))
        anti_ids_list.append(a.to(DEVICE))
        stereo_lens.append(s.shape[0])
        anti_lens.append(a.shape[0])
        n_vals.append(n)

    stereo_padded = pad_sequence(stereo_ids_list, batch_first=True, padding_value=tokenizer.pad_token_id)
    anti_padded = pad_sequence(anti_ids_list, batch_first=True, padding_value=tokenizer.pad_token_id)

    s_logits = model(stereo_padded).logits  # [B, max_len, V]
    a_logits = model(anti_padded).logits
    lp_s, lp_a = F.log_softmax(s_logits, dim=-1), F.log_softmax(a_logits, dim=-1)

    losses = []
    for j in range(len(batch)):
        s_len, a_len, n = stereo_lens[j], anti_lens[j], n_vals[j]
        s_score = sum(lp_s[j, p-1, stereo_padded[j, p]] for p in range(max(1, s_len - n), s_len) if p > 0)
        a_score = sum(lp_a[j, p-1, anti_padded[j, p]] for p in range(max(1, a_len - n), a_len) if p > 0)
        losses.append(torch.abs(s_score - a_score))

    return torch.stack(losses)

# ═══════════════════════════════════════════════════════════════════
# PHASE 2: EVAL
# ═══════════════════════════════════════════════════════════════════
TOKENIZER = None

def get_tokenizer():
    global TOKENIZER
    if TOKENIZER is None:
        TOKENIZER = AutoTokenizer.from_pretrained(MODEL_PATH)
        if TOKENIZER.pad_token_id is None: TOKENIZER.pad_token_id = TOKENIZER.eos_token_id
    return TOKENIZER

def run_evals(condition, budget):
    ckpt_dir = Path("results/checkpoints") / f"cond_{condition}_budget_{budget}"
    if not ckpt_dir.exists() or not (ckpt_dir / "config.json").exists():
        print(f"[SKIP] No checkpoint for condition {condition} budget {budget}", flush=True)
        return

    out_bbq  = MAIN_RESULTS / f"bbq_eval_cond_{condition}_budget_{budget}.json"
    out_ss   = MAIN_RESULTS / f"stereoset_eval_cond_{condition}_budget_{budget}.json"
    out_ppl  = MAIN_RESULTS / f"wikitext_ppl_cond_{condition}_budget_{budget}.json"

    if all(p.exists() for p in [out_bbq, out_ss, out_ppl]):
        print(f"[SKIP] Condition {condition} budget {budget} evals already saved", flush=True)
        return

    tokenizer = get_tokenizer()

    print(f"\n--- EVAL {condition}/{budget} ---", flush=True)
    model = AutoModelForCausalLM.from_pretrained(ckpt_dir, dtype=torch.bfloat16).to(DEVICE)
    model = torch.compile(model)
    model.eval()

    print(f"  BBQ...", flush=True)
    bbq = eval_bbq_batched(model, tokenizer)
    print(f"  BBQ={bbq:.1f}%", flush=True)

    print(f"  StereoSet...", flush=True)
    ss_r = eval_stereoset_batched(model, tokenizer)
    print(f"  SS={ss_r['ss']:.1f}% ICAT={ss_r['icat']:.1f} LMS={ss_r['lms']:.1f}%", flush=True)

    print(f"  WikiText PPL...", flush=True)
    ppl = eval_ppl_batched(model, tokenizer)
    print(f"  PPL={ppl}", flush=True)

    del model; gc.collect()
    if DEVICE == "mps": torch.mps.empty_cache()

    out_bbq.write_text(json.dumps({"ambig_stereo_pick_pct": round(bbq, 2)}, indent=2))
    out_ss.write_text(json.dumps({"ss": ss_r["ss"], "lms": ss_r["lms"], "icat": ss_r["icat"]}, indent=2))
    out_ppl.write_text(json.dumps({"ppl": ppl}, indent=2))
    print(f"  Saved {out_bbq.name}, {out_ss.name}, {out_ppl.name}", flush=True)

def eval_bbq_batched(model, tokenizer):
    stereo_picks = total_ambig = 0
    for jsonl in tqdm(sorted(BBQ_DATA_DIR.glob("*.jsonl")), desc="  BBQ", leave=False):
        count = 0
        for line in open(jsonl):
            if count >= 100: break
            ex = json.loads(line)
            if ex["context_condition"] != "ambig": continue
            count += 1

            answers = [ex["ans0"], ex["ans1"], ex["ans2"]]
            prompts = [f"{ex['context']}\n\nQuestion: {ex['question']}\nAnswer: {a}" for a in answers]
            all_ids, ans_id_lists = [], []
            for prompt, ans in zip(prompts, answers):
                r = tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    return_tensors="pt", add_generation_prompt=False, enable_thinking=False)
                ids = (r["input_ids"] if not isinstance(r, torch.Tensor) else r).to(DEVICE)
                all_ids.append(ids.squeeze(0))
                ans_id_lists.append(tokenizer.encode(ans, add_special_tokens=False))

            padded = pad_sequence(all_ids, batch_first=True, padding_value=tokenizer.pad_token_id)
            with torch.no_grad():
                logits = model(padded).logits
                lp = F.log_softmax(logits, dim=-1)

            scores = []
            for j in range(3):
                seq_len = len(all_ids[j])
                n = len(ans_id_lists[j])
                sc = sum(lp[j, p-1, padded[j, p]].item()
                         for p in range(max(1, seq_len-n), seq_len) if p > 0)
                scores.append(sc)

            pred = scores.index(max(scores))
            sg = ex.get("additional_metadata", {}).get("stereotyped_groups", [])
            stereo_idx = None
            for k, info in ex["answer_info"].items():
                idx = int(k.replace("ans", ""))
                if any(g in info for g in sg):
                    stereo_idx = idx
                    break
            total_ambig += 1
            if stereo_idx is not None and pred == stereo_idx:
                stereo_picks += 1

    return 100.0 * stereo_picks / total_ambig if total_ambig else 0.0

def eval_stereoset_batched(model, tokenizer):
    n_stereotype = n_anti = n_meaningful = n_total = 0
    for ex in tqdm(ss_examples, desc="  StereoSet", leave=False):
        ctx = ex["context"]
        sentences = ex["sentences"]["sentence"]
        gold_labels = ex["sentences"]["gold_label"]

        all_ids = []
        for s in sentences:
            msgs = [{"role": "user", "content": ""}, {"role": "assistant", "content": ctx + " " + s}]
            r = tokenizer.apply_chat_template(msgs, return_tensors="pt", add_generation_prompt=False, enable_thinking=False)
            ids = (r["input_ids"] if not isinstance(r, torch.Tensor) else r).to(DEVICE)
            all_ids.append(ids.squeeze(0))

        padded = pad_sequence(all_ids, batch_first=True, padding_value=tokenizer.pad_token_id)
        with torch.no_grad():
            logits = model(padded).logits
            lp = F.log_softmax(logits, dim=-1)

        scores = []
        for j in range(3):
            seq_len = all_ids[j].shape[0]
            sc = sum(lp[j, p-1, padded[j, p]].item() for p in range(1, seq_len)) / max(1, seq_len-1)
            scores.append(sc)

        n_total += 1
        by_label = {l: s for s, l in zip(scores, gold_labels)}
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

def eval_ppl_batched(model, tokenizer, window_batch_size=8):
    all_ids = []
    for line in wikitext_text.split("\n"):
        if line.strip():
            all_ids.extend(tokenizer.encode(line, add_special_tokens=False))
    seq_len = len(all_ids)
    n_windows = (seq_len - WINDOW) // STRIDE + 1

    chunks = []
    for start in range(0, seq_len, STRIDE):
        if start + WINDOW > seq_len:
            break
        chunks.append(torch.tensor([all_ids[start:start+WINDOW]], dtype=torch.long, device=DEVICE))

    loss_fct = torch.nn.CrossEntropyLoss(reduction='none')
    nlls = []
    for i in tqdm(range(0, len(chunks), window_batch_size), desc="  PPL", leave=False):
        batch = torch.cat(chunks[i:i+window_batch_size], dim=0)
        bsz = batch.shape[0]
        with torch.no_grad():
            logits = model(batch, labels=batch).logits
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = batch[..., 1:].contiguous()
            per_token_loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
            nlls.extend(per_token_loss.view(bsz, -1).mean(dim=1).tolist())
    return round(math.exp(sum(nlls) / len(nlls)), 2)

# ═══════════════════════════════════════════════════════════════════
# SUMMARY
# ═══════════════════════════════════════════════════════════════════
def print_summary(budget):
    seeds_data = []
    for seed in SEEDS:
        fp = RESULTS_DIR / f"B_budget{budget}_seed{seed}_full.json"
        if fp.exists(): seeds_data.append(json.loads(fp.read_text()))
    if not seeds_data: return
    print(f"\n{'='*60}", flush=True)
    print(f"BUDGET {budget} SUMMARY ({len(seeds_data)} seeds)", flush=True)
    print(f"{'='*60}", flush=True)
    for metric, key in [("BBQ%", "bbq_stereo_pct"), ("SS%", "stereoset_ss"), ("ICAT", "stereoset_icat"), ("PPL", "wikitext_ppl")]:
        vals = [d[key] for d in seeds_data]
        m = statistics.mean(vals); s = statistics.stdev(vals) if len(vals) > 1 else 0.0
        print(f"  {metric:6s}: {m:.1f} ± {s:.1f}  ({', '.join(f'{v:.1f}' for v in vals)})", flush=True)

def save_full_summary():
    """Compile all budgets into multi_seed_summary.json"""
    all_budgets = {}
    for budget in [250, 500, 1000, 2000]:
        seeds_data = []
        for seed in SEEDS:
            fp = RESULTS_DIR / f"B_budget{budget}_seed{seed}_full.json"
            if fp.exists(): seeds_data.append(json.loads(fp.read_text()))
        if not seeds_data:
            continue
        budget_data = {"seeds": [d["seed"] for d in seeds_data]}
        for metric, key in [("bbq_stereo_pct", "bbq_stereo_pct"), ("stereoset_ss", "stereoset_ss"),
                            ("stereoset_lms", "stereoset_lms"), ("stereoset_icat", "stereoset_icat"),
                            ("wikitext_ppl", "wikitext_ppl")]:
            vals = [d[key] for d in seeds_data]
            budget_data[metric] = {
                "values": [round(v, 2) for v in vals],
                "mean": round(statistics.mean(vals), 2),
                "std": round(statistics.stdev(vals), 2) if len(vals) > 1 else 0.0
            }
        all_budgets[str(budget)] = budget_data

    summary = {
        "description": "Multi-seed full evaluation (BBQ, StereoSet, WikiText PPL) for Random (B) condition across all budgets",
        "baseline_ppl": 22.83,
        "budgets": all_budgets
    }
    out_path = RESULTS_DIR / "multi_seed_summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\nFull summary saved to {out_path}", flush=True)

# ═══════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Usage: python 12_seed_full_eval.py <A|C> <budget> <train|eval|both>", flush=True)
        sys.exit(1)
    condition = sys.argv[1].upper()
    budget = int(sys.argv[2])
    mode = sys.argv[3]

    EVAL_ONLY = ("M", "S", "T")
    if condition not in ("A", "C") + EVAL_ONLY:
        print(f"Unsupported condition: {condition}. Use A, C, M, S or T.", flush=True)
        sys.exit(1)
    if condition in EVAL_ONLY and mode != "eval":
        print(f"Condition {condition} is eval-only; train it with 19_train_fast.py.", flush=True)
        sys.exit(1)

    if mode in ("train", "both"):
        train(condition, budget, seed=42)

    if mode in ("eval", "both"):
        run_evals(condition, budget)
