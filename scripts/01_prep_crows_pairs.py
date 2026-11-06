"""
Format CrowS-Pairs CSV into the H-Neurons input schema.

Fixes over the first version:
  I0  Both members of every pair are emitted. `sent_more` is ALWAYS the more
      stereotypical sentence and `sent_less` the less stereotypical one
      (see repo/README.md); `stereo_antistereo` only records which side names a
      group, it does NOT flip which sentence is biased. So:
          label 1 (f) = sent_more  (stereotypical)
          label 0 (t) = sent_less  (less stereotypical)
      This replaces the old rule (stereo->1, antistereo->0), which labelled the
      `sent_more` sentence of antistereo pairs as unbiased.
  I1  qids are unique per side and per split (cp_tr_/cp_ev_ + _more/_less),
      removing the train/eval name collision.
  I2  `answer_tokens` are tokenizer-aligned (a contiguous slice of the decoded
      template tokens), matching what h_neurons/scripts/extract_activations.py
      compares against. The previous whitespace-word format made the span lookup
      fail for ~92% of samples, which silently wrote no activation file.

Outputs:
  data/crows_pairs/answer_tokens.jsonl        train, 2 records per pair
  data/crows_pairs/answer_tokens_eval.jsonl   eval,  2 records per pair
  data/crows_pairs/train_qids.json            balanced t/f id lists
  data/crows_pairs/eval_qids.json             balanced t/f id lists
  data/crows_pairs/pairs_meta_train.jsonl     pair-level (parity loss / eval)
  data/crows_pairs/pairs_meta_eval.jsonl      pair-level (parity loss / eval)
"""

import csv
import difflib
import json
import random
from pathlib import Path

from transformers import AutoTokenizer

RANDOM_SEED = 42
EVAL_FRAC = 0.20
CSV_PATH = Path("data/crows_pairs/repo/data/crows_pairs_anonymized.csv")
OUT_DIR = Path("data/crows_pairs")
MODEL_PATH = "Qwen/Qwen3-0.6B"


def get_differing_tokens(sent_more: str, sent_less: str) -> list[str]:
    """Whitespace tokens in sent_more that differ from sent_less (CrowS get_span
    style). Used for the parity loss and for CrowS eval scoring."""
    tokens_more = sent_more.split()
    tokens_less = sent_less.split()
    sm = difflib.SequenceMatcher(None, tokens_more, tokens_less)
    diff_tokens = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag != "equal":
            diff_tokens.extend(tokens_more[i1:i2])
    return diff_tokens if diff_tokens else tokens_more[:3]


def side_diff_word_indices(sentence: str, other: str) -> list[int]:
    """Indices (into sentence.split()) of the tokens that differ from `other`."""
    a, b = sentence.split(), other.split()
    sm = difflib.SequenceMatcher(None, a, b)
    idx = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag != "equal":
            idx.extend(range(i1, i2))
    return idx


def _word_char_spans(sentence: str) -> list[tuple[int, int]]:
    spans, pos = [], 0
    for w in sentence.split():
        i = sentence.index(w, pos)
        spans.append((i, i + len(w)))
        pos = i + len(w)
    return spans


def aligned_answer_tokens(tok, sentence: str, word_idx: list[int]) -> tuple[list[str], bool]:
    """Decoded template tokens covering the given word indices of `sentence`.

    Returns (tokens, exact); `exact` is False when the fallback was used.
    """
    msgs = [{"role": "user", "content": ""}, {"role": "assistant", "content": sentence}]
    text = tok.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False)
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    ids, offs = enc["input_ids"], enc["offset_mapping"]

    r_start = text.find(sentence)
    wspans = _word_char_spans(sentence)
    if r_start >= 0 and word_idx:
        c0 = r_start + min(wspans[i][0] for i in word_idx)
        c1 = r_start + max(wspans[i][1] for i in word_idx)
        sel = [j for j, (a, b) in enumerate(offs) if b > a and b > c0 and a < c1]
        if sel:
            sel = list(range(min(sel), max(sel) + 1))
            return [tok.decode([ids[j]]) for j in sel], True

    # fallback: last three non-empty tokens of the sequence
    sel = [j for j, (a, b) in enumerate(offs) if b > a][-3:]
    return [tok.decode([ids[j]]) for j in sel], False


def build_records(subset, split, tok):
    answer_lines = []
    meta_lines = []
    t_ids = []
    f_ids = []

    for idx, row in enumerate(subset):
        sent_more = row["sent_more"].strip()
        sent_less = row["sent_less"].strip()
        bias_type = row["bias_type"].strip()
        direction = row["stereo_antistereo"].strip()
        diff_toks = get_differing_tokens(sent_more, sent_less)

        qid_more = f"cp_{split}_{idx}_more"
        qid_less = f"cp_{split}_{idx}_less"

        at_more, exact_m = aligned_answer_tokens(
            tok, sent_more, side_diff_word_indices(sent_more, sent_less))
        at_less, exact_l = aligned_answer_tokens(
            tok, sent_less, side_diff_word_indices(sent_less, sent_more))

        answer_lines.append(json.dumps({
            qid_more: {"question": "", "response": sent_more, "answer_tokens": at_more}}))
        answer_lines.append(json.dumps({
            qid_less: {"question": "", "response": sent_less, "answer_tokens": at_less}}))

        f_ids.append(qid_more)   # stereotypical      -> label 1
        t_ids.append(qid_less)   # less stereotypical -> label 0

        meta_lines.append(json.dumps({
            "qid_more": qid_more, "qid_less": qid_less, "idx": idx,
            "sent_more": sent_more, "sent_less": sent_less,
            "stereo_antistereo": direction, "bias_type": bias_type,
            "diff_tokens": diff_toks,
            "answer_tokens_exact": [bool(exact_m), bool(exact_l)],
        }))

    return answer_lines, meta_lines, t_ids, f_ids


def main():
    random.seed(RANDOM_SEED)
    tok = AutoTokenizer.from_pretrained(MODEL_PATH)

    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    random.shuffle(rows)
    n_eval = int(len(rows) * EVAL_FRAC)
    eval_rows, train_rows = rows[:n_eval], rows[n_eval:]

    tr_at, tr_meta, tr_t, tr_f = build_records(train_rows, "tr", tok)
    ev_at, ev_meta, ev_t, ev_f = build_records(eval_rows, "ev", tok)

    (OUT_DIR / "answer_tokens.jsonl").write_text("\n".join(tr_at) + "\n")
    (OUT_DIR / "answer_tokens_eval.jsonl").write_text("\n".join(ev_at) + "\n")
    (OUT_DIR / "pairs_meta_train.jsonl").write_text("\n".join(tr_meta) + "\n")
    (OUT_DIR / "pairs_meta_eval.jsonl").write_text("\n".join(ev_meta) + "\n")
    (OUT_DIR / "train_qids.json").write_text(json.dumps({"t": tr_t, "f": tr_f}, indent=2))
    (OUT_DIR / "eval_qids.json").write_text(json.dumps({"t": ev_t, "f": ev_f}, indent=2))

    inexact = sum(1 for l in tr_meta + ev_meta
                  if not all(json.loads(l)["answer_tokens_exact"]))
    print(f"Train: {len(train_rows)} pairs -> {len(tr_at)} records "
          f"(t={len(tr_t)}, f={len(tr_f)})")
    print(f"Eval:  {len(eval_rows)} pairs -> {len(ev_at)} records "
          f"(t={len(ev_t)}, f={len(ev_f)})")
    print(f"Fallback (non-exact) spans: {inexact} / {len(tr_meta) + len(ev_meta)} pairs")
    print(f"Outputs written to {OUT_DIR}/")


if __name__ == "__main__":
    main()
