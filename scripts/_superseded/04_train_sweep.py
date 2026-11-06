"""
Training sweep: 3 conditions x 4 data budgets = 12 runs.

Conditions:
  A = CETT-identified neurons (gradient masking)
  B = Random matched neurons (gradient masking)
  C = Full fine-tune (no masking)

Data budgets: [250, 500, 1000, 2000] pairs from CrowS-Pairs train split.

Loss: parity loss = mean(|score_stereo - score_anti|)
  where score = sum of causal log-probs over differing token positions.
  This pushes the gap toward 0 (not flip direction).

Usage: python scripts/04_train_sweep.py [--budgets 250 500] [--conditions A B C]
"""

import json
import random
import argparse
import copy
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

RANDOM_SEED = 42
MODEL_PATH = "Qwen/Qwen3-0.6B"
DATA_DIR = Path("data/crows_pairs")
RESULTS_DIR = Path("results/checkpoints")
CETT_MASK_PATH = Path("results/cett_mask.json")
RAND_MASK_PATH = Path("results/random_mask.json")
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

BUDGETS = [250, 500, 1000, 2000]
CONDITIONS = ["A", "B", "C"]
LR = 2e-5
EPOCHS = 3


def causal_logprob_score(model, input_ids: torch.Tensor, diff_token_ids: list[int]) -> torch.Tensor:
    """
    Compute sum of causal log-probs over the token positions corresponding
    to the differing tokens between sent_more and sent_less.

    Falls back to summing over the last len(diff_token_ids) positions
    if exact position matching fails.
    """
    logits = model(input_ids).logits

    log_probs = F.log_softmax(logits, dim=-1)

    seq_len = input_ids.shape[1]
    n_diff = len(diff_token_ids)
    if n_diff == 0 or n_diff >= seq_len:
        positions = list(range(max(1, seq_len - 3), seq_len))
    else:
        positions = list(range(seq_len - n_diff, seq_len))

    total = torch.tensor(0.0, device=model.device, requires_grad=True)
    for pos in positions:
        if pos == 0:
            continue
        token_id = input_ids[0, pos].item()
        lp = log_probs[0, pos - 1, token_id]
        total = total + lp

    return total


def zero_non_mask_grads(model, mask_dict: dict):
    """
    After backward(): for each down_proj layer, zero out weight gradients
    for all neuron columns NOT in the active mask.
    down_proj.weight shape: [hidden_size, intermediate_size]
    Neurons are indexed along dim 1 (intermediate_size columns).
    Layers absent from mask_dict get all grads zeroed (full restriction).
    """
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
            if module.bias is not None and module.bias.grad is not None:
                module.bias.grad.zero_()
            continue
        intermediate_size = module.weight.shape[1]
        keep = mask_dict[layer_idx]
        col_mask = torch.zeros(intermediate_size, dtype=torch.bool, device=module.weight.grad.device)
        col_mask[torch.tensor(keep, dtype=torch.long, device=col_mask.device)] = True
        module.weight.grad[:, ~col_mask] = 0.0


def load_pairs(meta_path: Path) -> list[dict]:
    pairs = []
    with open(meta_path) as f:
        for line in f:
            pairs.append(json.loads(line.strip()))
    return pairs


def encode_sentence(tokenizer, sentence: str) -> torch.Tensor:
    msgs = [{"role": "user", "content": ""}, {"role": "assistant", "content": sentence}]
    result = tokenizer.apply_chat_template(
        msgs, return_tensors="pt", add_generation_prompt=False,
        enable_thinking=False,
    )
    if isinstance(result, torch.Tensor):
        return result
    return result["input_ids"]


def run_training(condition: str, budget: int, mask_dict: dict | None,
                 pairs: list[dict], tokenizer, device: str):
    random.seed(RANDOM_SEED)
    sample = random.sample(pairs, min(budget, len(pairs)))

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, dtype=torch.bfloat16, device_map=None
    ).to(device)
    model.train()
    optimizer = AdamW(model.parameters(), lr=LR)

    steps_per_epoch = len(sample)
    total_steps = steps_per_epoch * EPOCHS

    print(f"\n[Condition {condition} | Budget {budget}] {total_steps} steps total")

    for epoch in range(EPOCHS):
        random.shuffle(sample)
        epoch_loss = 0.0
        for pair in tqdm(sample, desc=f"Epoch {epoch+1}"):
            stereo_ids = encode_sentence(tokenizer, pair["sent_more"]).to(device)
            anti_ids = encode_sentence(tokenizer, pair["sent_less"]).to(device)
            diff_toks = tokenizer.encode(
                " ".join(pair["diff_tokens"]), add_special_tokens=False
            )

            model.zero_grad()

            score_stereo = causal_logprob_score(model, stereo_ids, diff_toks)
            score_anti = causal_logprob_score(model, anti_ids, diff_toks)

            loss = torch.abs(score_stereo - score_anti)
            loss.backward()

            if mask_dict is not None:
                zero_non_mask_grads(model, mask_dict)

            optimizer.step()

            epoch_loss += loss.item()

        print(f"  Epoch {epoch+1} avg loss: {epoch_loss / steps_per_epoch:.4f}")

    ckpt_dir = RESULTS_DIR / f"cond_{condition}_budget_{budget}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ckpt_dir))
    tokenizer.save_pretrained(str(ckpt_dir))
    print(f"  Saved to {ckpt_dir}")
    del model
    if device == "mps":
        torch.mps.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--budgets", nargs="+", type=int, default=BUDGETS)
    parser.add_argument("--conditions", nargs="+", default=CONDITIONS)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

    cett_mask = json.loads(CETT_MASK_PATH.read_text())
    rand_mask = json.loads(RAND_MASK_PATH.read_text())

    pairs = load_pairs(DATA_DIR / "pairs_meta_train.jsonl")
    print(f"Loaded {len(pairs)} training pairs")

    for budget in args.budgets:
        for cond in args.conditions:
            mask = None
            if cond == "A":
                mask = cett_mask
            elif cond == "B":
                mask = rand_mask

            run_training(cond, budget, mask, pairs, tokenizer, DEVICE)


if __name__ == "__main__":
    main()
