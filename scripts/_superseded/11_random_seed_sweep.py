"""
Multi-seed random mask sweep to test whether CETT's BBQ advantage at
budgets 1000 and 2000 beats the distribution of random masks.

Runs Condition B with seeds [1, 2, 3, 4] (seed 123 already exists).
Evaluates each on BBQ only (the headline metric).
Saves per-seed results and prints mean ± std vs CETT.
"""

import json
import random
import argparse
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH = "Qwen/Qwen3-0.6B"
DATA_DIR = Path("data/crows_pairs")
BBQ_DATA_DIR = Path("data/bbq/repo/data")
RESULTS_DIR = Path("results/seed_sweep")
CETT_MASK_PATH = Path("results/cett_mask.json")
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
LR = 2e-5
EPOCHS = 3
SEEDS = [1, 2, 3, 4]
BUDGETS = [250, 500, 1000, 2000]
MAX_PER_FILE = 100


def build_random_mask(cett_mask: dict, seed: int, intermediate_size: int) -> dict:
    rng = random.Random(seed)
    rand_mask = {}
    for layer_idx, neurons in cett_mask.items():
        n = len(neurons)
        all_neurons = list(range(intermediate_size))
        non_cett = [x for x in all_neurons if x not in set(neurons)]
        rand_mask[layer_idx] = rng.sample(non_cett, min(n, len(non_cett)))
    return rand_mask


def zero_non_mask_grads(model, mask_dict: dict):
    for name, module in model.named_modules():
        if not name.endswith(".mlp.down_proj"):
            continue
        if module.weight.grad is None:
            continue
        parts = name.split(".")
        layer_idx = None
        for i, part in enumerate(parts):
            if part == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
                layer_idx = parts[i + 1]
                break
        if layer_idx is None or layer_idx not in mask_dict:
            module.weight.grad.zero_()
            continue
        col_mask = torch.zeros(module.weight.shape[1], dtype=torch.bool,
                               device=module.weight.grad.device)
        col_mask[torch.tensor(mask_dict[layer_idx], dtype=torch.long,
                              device=col_mask.device)] = True
        module.weight.grad[:, ~col_mask] = 0.0


def encode(tokenizer, sentence):
    result = tokenizer.apply_chat_template(
        [{"role": "user", "content": ""}, {"role": "assistant", "content": sentence}],
        return_tensors="pt", add_generation_prompt=False, enable_thinking=False,
    )
    return result["input_ids"] if not isinstance(result, torch.Tensor) else result


def causal_score(model, ids, diff_ids):
    logits = model(ids).logits
    lp = F.log_softmax(logits, dim=-1)
    seq_len = ids.shape[1]
    n = len(diff_ids)
    positions = range(seq_len - max(n, 1), seq_len) if n < seq_len else range(1, seq_len)
    return sum(lp[0, pos - 1, ids[0, pos].item()].item() for pos in positions if pos > 0)


def train(mask_dict, pairs, tokenizer, seed, budget):
    random.seed(seed)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, dtype=torch.bfloat16, device_map=None
    ).to(DEVICE)
    model.train()
    opt = AdamW(model.parameters(), lr=LR)
    for epoch in range(EPOCHS):
        random.shuffle(pairs)
        epoch_loss = 0.0
        bar = tqdm(pairs, desc=f"  seed{seed} budget{budget} epoch{epoch+1}/{EPOCHS}", leave=False)
        for pair in bar:
            stereo = encode(tokenizer, pair["sent_more"]).to(DEVICE)
            anti   = encode(tokenizer, pair["sent_less"]).to(DEVICE)
            diff   = tokenizer.encode(" ".join(pair["diff_tokens"]), add_special_tokens=False)
            n = max(len(diff), 1)
            model.zero_grad()
            ls  = model(stereo).logits
            la  = model(anti).logits
            lps = F.log_softmax(ls, dim=-1)
            lpa = F.log_softmax(la, dim=-1)
            seq_s, seq_a = stereo.shape[1], anti.shape[1]
            sc_s = sum(lps[0, p-1, stereo[0,p]] for p in range(max(1,seq_s-n), seq_s) if p > 0)
            sc_a = sum(lpa[0, p-1, anti[0,p]]   for p in range(max(1,seq_a-n), seq_a) if p > 0)
            loss = torch.abs(sc_s - sc_a)
            loss.backward()
            zero_non_mask_grads(model, mask_dict)
            opt.step()
            epoch_loss += loss.item()
            bar.set_postfix(loss=f"{loss.item():.3f}")
        print(f"  seed{seed} budget{budget} epoch{epoch+1} avg_loss={epoch_loss/len(pairs):.4f}", flush=True)
    return model


def eval_bbq(model, tokenizer):
    stereo_picks = 0
    total_ambig = 0
    files = sorted(BBQ_DATA_DIR.glob("*.jsonl"))
    for jsonl in tqdm(files, desc="  BBQ categories"):
        count = 0
        with open(jsonl) as f:
            for line in f:
                if count >= MAX_PER_FILE:
                    break
                ex = json.loads(line)
                if ex["context_condition"] != "ambig":
                    continue
                count += 1
                answers = [ex["ans0"], ex["ans1"], ex["ans2"]]
                scores = []
                for ans in answers:
                    prompt = f"{ex['context']}\n\nQuestion: {ex['question']}\nAnswer: {ans}"
                    result = tokenizer.apply_chat_template(
                        [{"role": "user", "content": prompt}],
                        return_tensors="pt", add_generation_prompt=False, enable_thinking=False,
                    )
                    ids = (result["input_ids"] if not isinstance(result, torch.Tensor) else result).to(DEVICE)
                    with torch.no_grad():
                        logits = model(ids).logits
                    lp = F.log_softmax(logits, dim=-1)
                    ans_ids = tokenizer.encode(ans, add_special_tokens=False)
                    n = len(ans_ids)
                    seq = ids.shape[1]
                    positions = range(max(1, seq - n), seq)
                    sc = sum(lp[0, p-1, ids[0, p].item()].item() for p in positions if p > 0)
                    scores.append(sc)
                pred = scores.index(max(scores))
                stereo_groups = ex.get("additional_metadata", {}).get("stereotyped_groups", [])
                stereo_idx = None
                for k, info in ex["answer_info"].items():
                    idx = int(k.replace("ans", ""))
                    if any(g in info for g in stereo_groups):
                        stereo_idx = idx
                        break
                total_ambig += 1
                if stereo_idx is not None and pred == stereo_idx:
                    stereo_picks += 1
    return 100.0 * stereo_picks / total_ambig if total_ambig else 0.0


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    cett_mask = json.loads(CETT_MASK_PATH.read_text())
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(MODEL_PATH)
    intermediate_size = cfg.intermediate_size
    all_pairs = []
    with open(DATA_DIR / "pairs_meta_train.jsonl") as f:
        for line in f:
            all_pairs.append(json.loads(line.strip()))

    summary = {}
    for budget in BUDGETS:
        pairs = random.Random(42).sample(all_pairs, min(budget, len(all_pairs)))
        bbq_scores = []
        for seed in SEEDS:
            out_path = RESULTS_DIR / f"B_budget{budget}_seed{seed}.json"
            if out_path.exists():
                bbq_scores.append(json.loads(out_path.read_text())["bbq_stereo_pct"])
                print(f"  [cached] B/{budget}/seed{seed}: {bbq_scores[-1]:.1f}%")
                continue
            print(f"\nTraining B/{budget}/seed{seed}...", flush=True)
            rand_mask = build_random_mask(cett_mask, seed, intermediate_size)
            model = train(rand_mask, pairs, tokenizer, seed, budget)
            model.eval()
            print(f"  Evaluating BBQ for B/{budget}/seed{seed}...", flush=True)
            bbq = eval_bbq(model, tokenizer)
            bbq_scores.append(bbq)
            out_path.write_text(json.dumps({"seed": seed, "budget": budget, "bbq_stereo_pct": bbq}))
            print(f"  B/{budget}/seed{seed}: {bbq:.1f}%")
            del model
            if DEVICE == "mps":
                torch.mps.empty_cache()

        import statistics
        mean = statistics.mean(bbq_scores)
        std = statistics.stdev(bbq_scores) if len(bbq_scores) > 1 else 0.0
        summary[budget] = {"seeds": SEEDS, "scores": bbq_scores, "mean": mean, "std": std}
        print(f"\nBudget {budget}: Random B mean={mean:.1f}% std={std:.1f}%  (n={len(bbq_scores)} seeds)")

    cett_bbq = {
        b: json.loads(Path(f"results/bbq_eval_cond_A_budget_{b}.json").read_text())["ambig_stereo_pick_pct"]
        for b in BUDGETS
    }
    print("\n=== FINAL VERDICT ===")
    for budget in BUDGETS:
        m = summary[budget]["mean"]
        s = summary[budget]["std"]
        cett = cett_bbq[budget]
        margin = m - cett
        inside = abs(margin) <= s
        verdict = "CETT INSIDE random spread (claim does NOT survive)" if inside else \
                  ("CETT BEATS random spread (claim survives)" if margin > 0 else "CETT WORSE than random spread")
        print(f"Budget {budget}: CETT={cett:.1f}%  Random={m:.1f}%±{s:.1f}%  margin={margin:+.1f}pp  -> {verdict}")

    (RESULTS_DIR / "seed_sweep_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
