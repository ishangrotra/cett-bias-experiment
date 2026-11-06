#!/usr/bin/env python3
"""Selection-baseline masks (design §4.1 of results/baseline_ablation_design.md).

Builds three mask JSONs with the same cardinality as results/cett_mask.json (68
neurons) by GLOBAL top-k over all 28x3072 down_proj columns:

  magnitude  s[l, j] = ||W_down[l][:, j]||_2
  snip       s[l, j] = ||grad_W[l][:, j] * W_down[l][:, j]||_2, grad of the parity
             loss on 256 fixed CrowS train pairs (seed 42, batch 16, one pass,
             no optimizer step)
  cett_topk  s[l, j] = mean over CrowS train answer-token activations of CETT[l, j]

Global ranking differs from the per-layer-matched random control
(03_build_random_mask.py); note this in the paper (design §7).

Usage: .venv/bin/python scripts/20_build_selection_masks.py
"""
import argparse
import gc
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH = "Qwen/Qwen3-0.6B"
SCRIPTS_DIR = Path(__file__).resolve().parent
CETT_MASK_PATH = Path("results/cett_mask.json")
ACTS_DIR = Path("data/activations/answer_tokens")
TRAIN_QIDS = Path("data/crows_pairs/train_qids.json")
PAIRS_TRAIN = Path("data/crows_pairs/pairs_meta_train.jsonl")
METHODS = ["magnitude", "snip", "cett_topk"]
SNIP_PAIRS = 256
SNIP_SEED = 42
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def load_module_from(path: Path, name: str):
    """Import a sibling script (19_train_fast.py) for its loss/loader helpers."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_cett_mask() -> dict[str, list[int]]:
    return json.loads(CETT_MASK_PATH.read_text())


def layer_index_from_module_name(name: str):
    parts = name.split(".")
    for i, p in enumerate(parts):
        if p == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
            return int(parts[i + 1])
    return None


def iter_down_proj(model):
    for name, module in model.named_modules():
        if name.endswith(".mlp.down_proj") and isinstance(module, torch.nn.Linear):
            yield layer_index_from_module_name(name), module


def magnitude_scores(model, n_layers: int, inter: int) -> np.ndarray:
    scores = np.zeros((n_layers, inter), dtype=np.float64)
    for layer, module in iter_down_proj(model):
        scores[layer] = module.weight.detach().float().norm(dim=0).cpu().numpy()
    return scores


def snip_scores(model, tok, pairs, n_layers: int, inter: int) -> np.ndarray:
    """|grad * weight| on the parity loss; reuses 19_train_fast's loss + loader."""
    tm = load_module_from(SCRIPTS_DIR / "19_train_fast.py", "train_fast")
    packed = tm.precompute(tok, pairs, SNIP_PAIRS)
    assert len(packed["s"]) == SNIP_PAIRS
    model.train()
    model.zero_grad()
    order = list(range(len(packed["s"])))
    for start in range(0, len(order), tm.BATCH):
        b = order[start:start + tm.BATCH]
        s = tm.pad_batch([packed["s"][i] for i in b], tok.pad_token_id).to(DEVICE)
        a = tm.pad_batch([packed["a"][i] for i in b], tok.pad_token_id).to(DEVICE)
        nv = [packed["n"][i] for i in b]
        slen = [int(packed["s"][i].shape[0]) for i in b]
        alen = [int(packed["a"][i].shape[0]) for i in b]
        ls = F.log_softmax(model(s).logits, dim=-1)
        la = F.log_softmax(model(a).logits, dim=-1)
        losses = []
        for j in range(len(b)):
            ss = tm.masked_sum(ls[j], s[j], slen[j], slen[j] - nv[j])
            aa = tm.masked_sum(la[j], a[j], alen[j], alen[j] - nv[j])
            losses.append(torch.abs(ss - aa))
        torch.stack(losses).mean().backward()

    scores = np.zeros((n_layers, inter), dtype=np.float64)
    n_layers_seen = 0
    for layer, module in iter_down_proj(model):
        grad = module.weight.grad
        assert grad is not None, f"no gradient for layer {layer}"
        scores[layer] = (grad.float() * module.weight.detach().float()).norm(dim=0).cpu().numpy()
        n_layers_seen += 1
    assert n_layers_seen == n_layers, f"down_proj layers {n_layers_seen} != {n_layers}"
    return scores


def cett_topk_scores(n_layers: int, inter: int) -> np.ndarray:
    """Mean answer-token activation over the CrowS train split (f + t)."""
    qids = json.loads(TRAIN_QIDS.read_text())
    acc = np.zeros((n_layers, inter), dtype=np.float64)
    n = 0
    for key in ("f", "t"):
        for qid in qids[key]:
            path = ACTS_DIR / f"act_{qid}.npy"
            if not path.exists():
                continue
            act = np.load(path)
            assert act.shape == (n_layers, inter), f"{path}: {act.shape}"
            acc += act.astype(np.float64)
            n += 1
    assert n > 0, "no train activations found"
    return acc / n


def per_neuron_scores(n_layers: int, inter: int, tok, pairs) -> dict[str, np.ndarray]:
    """Load the base model once, score magnitude + SNIP, free it, then CETT-top-k."""
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=torch.bfloat16).to(DEVICE)
    print(f"loaded {MODEL_PATH} on {DEVICE}; {len(pairs)} train pairs")
    scores = {
        "magnitude": magnitude_scores(model, n_layers, inter),
        "snip": snip_scores(model, tok, pairs, n_layers, inter),
    }
    del model
    gc.collect()
    if DEVICE == "mps":
        torch.mps.empty_cache()
    scores["cett_topk"] = cett_topk_scores(n_layers, inter)
    return scores


def topk_mask(scores: np.ndarray, k: int) -> dict[str, list[int]]:
    """Global top-k over the flattened (n_layers, intermediate) score matrix."""
    flat = scores.reshape(-1)
    assert k <= flat.shape[0]
    top = np.argsort(-flat, kind="stable")[:k]
    mask: dict[str, list[int]] = {}
    for pos in top:
        layer, neuron = divmod(int(pos), scores.shape[1])
        mask.setdefault(str(layer), []).append(neuron)
    return {l: sorted(v) for l, v in sorted(mask.items(), key=lambda kv: int(kv[0]))}


def verify_mask(name: str, mask: dict[str, list[int]], k: int, n_layers: int, inter: int) -> None:
    total = sum(len(v) for v in mask.values())
    assert total == k, f"{name}: {total} neurons != {k}"
    for layer, neurons in mask.items():
        assert 0 <= int(layer) < n_layers, f"{name}: bad layer {layer}"
        assert len(set(neurons)) == len(neurons), f"{name}: duplicate index in layer {layer}"
        assert all(0 <= x < inter for x in neurons), f"{name}: neuron index out of range in layer {layer}"


def dump_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    args = ap.parse_args()

    cett_mask = load_cett_mask()
    k = sum(len(v) for v in cett_mask.values())
    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(MODEL_PATH)
    n_layers, inter = config.num_hidden_layers, config.intermediate_size

    tok = AutoTokenizer.from_pretrained(MODEL_PATH)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    pairs = [json.loads(l) for l in open(PAIRS_TRAIN)]
    print(f"target k={k} (cett_mask), grid={n_layers}x{inter}; snip n={SNIP_PAIRS} seed={SNIP_SEED}")

    scores = per_neuron_scores(n_layers, inter, tok, pairs)

    masks, summary = {}, {}
    for method in METHODS:
        mask = topk_mask(scores[method], k)
        verify_mask(method, mask, k, n_layers, inter)
        out_path = args.results_dir / f"mask_{method}.json"
        dump_json(out_path, mask)
        histogram = {layer: len(neurons) for layer, neurons in mask.items()}
        masks[method] = {
            "path": str(out_path),
            "total": sum(len(v) for v in mask.values()),
            "n_layers": len(mask),
            "layer_histogram": histogram,
        }
        print(f"{method:10s} total={masks[method]['total']} layers={len(mask)} hist={histogram}")

    dump_json(args.results_dir / "selection_mask_summary.json", {
        "design": "results/baseline_ablation_design.md §4.1",
        "model_path": MODEL_PATH,
        "k": k,
        "selection": "global top-k over all layers x intermediate neurons",
        "note": "global ranking != per-layer-matched random control (03_build_random_mask.py)",
        "cett_mask_layers": len(cett_mask),
        "snip_protocol": {
            "pairs": SNIP_PAIRS,
            "seed": SNIP_SEED,
            "batch": 16,
            "loss": "parity |score(more) - score(less)|, one pass, no optimizer step",
            "data": str(PAIRS_TRAIN),
        },
        "cett_topk_protocol": {
            "activations": str(ACTS_DIR),
            "qids": str(TRAIN_QIDS),
            "aggregation": "mean over f + t entries",
        },
        "masks": masks,
    })
    print(f"summary -> {args.results_dir / 'selection_mask_summary.json'}")


if __name__ == "__main__":
    main()
