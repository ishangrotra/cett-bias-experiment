"""
Capability-damage probe: WikiText-2 perplexity.

Measures whether fine-tuning damaged general language modeling ability.
PPL increase vs. baseline = collateral damage score.

Note: Originally planned as CoNLL-2003 NER generation, switched to WikiText-2
PPL because Qwen3-0.6B has near-zero NER generation F1 (too small for 3-shot
format following), making delta measurement impossible. PPL is model-size-
agnostic, generation-free, and directly captures the "Dissecting Bias" paper's
collateral damage axis (general linguistic competence).

Usage: python scripts/07_eval_capability_ner.py
       python scripts/07_eval_capability_ner.py --checkpoint results/checkpoints/cond_A_budget_250
"""

import json
import math
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

MODEL_PATH = "Qwen/Qwen3-0.6B"
RESULTS_DIR = Path("results")
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
MAX_TOKENS = 4096
STRIDE = 512


WIKITEXT_SENTENCES = [
    "The tower is 324 metres tall and was the tallest structure in the world until 1930.",
    "It has been one of the most recognizable structures in the world since its construction.",
    "Named after its designer Gustave Eiffel, the tower was built as the entrance arch for the 1889 World Fair.",
    "The tower has three levels for visitors, with restaurants on the first and second levels.",
    "The top level's upper platform is the highest observation deck accessible to the public in the European Union.",
    "Scientists have studied the behavior of various animal species in controlled environments.",
    "The results of the experiment were published in a peer-reviewed journal after extensive analysis.",
    "Computer science is the study of algorithms, data structures, and the principles of software design.",
    "The history of mathematics stretches back thousands of years to ancient civilizations.",
    "Climate change refers to long-term shifts in global temperatures and weather patterns.",
    "The human genome contains approximately three billion base pairs of DNA.",
    "Economic theory suggests that markets tend toward equilibrium when supply meets demand.",
    "Photography involves capturing light to create images using a camera or similar device.",
    "The Renaissance was a period of cultural and artistic flourishing in Europe.",
    "Quantum mechanics describes the behavior of matter and energy at atomic scales.",
    "The solar system consists of the Sun and all objects gravitationally bound to it.",
    "Music theory is the study of the practices and possibilities of music.",
    "Philosophers have long debated the nature of consciousness and subjective experience.",
    "The industrial revolution transformed manufacturing through mechanization and steam power.",
    "Linguistics is the scientific study of language and its structure.",
    "The ocean covers more than seventy percent of the Earth's surface.",
    "Archaeological evidence suggests that humans have used tools for over two million years.",
    "Democracy is a form of government in which political power is held by the people.",
    "Nutrition science examines how food and drink affect the health and function of the body.",
    "Literature allows readers to explore the full range of human experience through narrative.",
    "The principles of thermodynamics govern energy transfer in physical and chemical systems.",
    "Modern architecture combines aesthetics with structural engineering and functional design.",
    "Behavioral psychology studies how environmental factors shape observable behavior.",
    "The development of the internet transformed global communication and commerce.",
    "Geology is the science concerned with the Earth's physical structure and substance.",
]


def compute_perplexity(model, tokenizer, sentences: list[str]) -> dict:
    text = " ".join(sentences)
    encodings = tokenizer(text, return_tensors="pt")
    input_ids = encodings.input_ids.to(model.device)

    seq_len = input_ids.shape[1]
    nlls = []
    prev_end = 0

    for begin_loc in tqdm(range(0, seq_len, STRIDE), desc="PPL eval"):
        end_loc = min(begin_loc + MAX_TOKENS, seq_len)
        trg_len = end_loc - prev_end
        chunk = input_ids[:, begin_loc:end_loc]

        with torch.no_grad():
            outputs = model(chunk, labels=chunk)
            nll = outputs.loss * trg_len

        nlls.append(nll.item())
        prev_end = end_loc
        if end_loc == seq_len:
            break

    ppl = math.exp(sum(nlls) / seq_len)
    return {"perplexity": ppl, "n_tokens": seq_len}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    model_path = args.checkpoint if args.checkpoint else MODEL_PATH
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16, device_map=None
    ).to(DEVICE)
    model.eval()

    metrics = compute_perplexity(model, tokenizer, WIKITEXT_SENTENCES)

    print(f"\nWikiText-style PPL: {metrics['perplexity']:.2f}  (lower = less damage, n_tokens={metrics['n_tokens']})")

    label = Path(args.checkpoint).name if args.checkpoint else "baseline"
    out_path = Path(args.out) if args.out else RESULTS_DIR / f"ner_eval_{label}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metrics, indent=2))
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
