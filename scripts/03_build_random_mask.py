"""
Build Condition B (random control) mask.
Samples a random neuron set matching Condition A's exact count and
per-layer distribution, then saves it as results/random_mask.json.

Usage: python scripts/03_build_random_mask.py
"""

import json
import random
import joblib
import numpy as np
from pathlib import Path
from transformers import AutoConfig

RANDOM_SEED = 123
MODEL_PATH = "Qwen/Qwen3-0.6B"
CLASSIFIER_PATH = "results/cett_classifier.pkl"
OUT_PATH = "results/random_mask.json"
CETT_MASK_PATH = "results/cett_mask.json"


def main():
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    clf = joblib.load(CLASSIFIER_PATH)
    coef = clf.coef_[0]

    config = AutoConfig.from_pretrained(MODEL_PATH)
    n_layers = config.num_hidden_layers
    intermediate_size = config.intermediate_size

    total_neurons = n_layers * intermediate_size
    assert len(coef) == total_neurons, (
        f"Coef size {len(coef)} != {n_layers}*{intermediate_size}={total_neurons}"
    )

    coef_matrix = coef.reshape(n_layers, intermediate_size)

    cett_mask = {}
    random_mask = {}

    for layer_idx in range(n_layers):
        layer_coef = coef_matrix[layer_idx]
        cett_neurons = np.where(layer_coef > 0)[0].tolist()
        if not cett_neurons:
            continue

        cett_mask[str(layer_idx)] = cett_neurons

        all_neurons = list(range(intermediate_size))
        non_cett = [n for n in all_neurons if n not in set(cett_neurons)]
        sampled = random.sample(non_cett, min(len(cett_neurons), len(non_cett)))
        random_mask[str(layer_idx)] = sampled

    cett_total = sum(len(v) for v in cett_mask.values())
    rand_total = sum(len(v) for v in random_mask.values())

    Path(CETT_MASK_PATH).write_text(json.dumps(cett_mask, indent=2))
    Path(OUT_PATH).write_text(json.dumps(random_mask, indent=2))

    print(f"CETT mask:   {cett_total} neurons across {len(cett_mask)} layers")
    print(f"Random mask: {rand_total} neurons across {len(random_mask)} layers")
    print(f"Saved to: {CETT_MASK_PATH} and {OUT_PATH}")


if __name__ == "__main__":
    main()
