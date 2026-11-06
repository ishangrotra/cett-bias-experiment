#!/usr/bin/env python3
"""Prototype: build tokenizer-aligned answer_tokens for CrowS pairs.

Goal: answer_tokens must be a contiguous slice of
[tokenizer.decode([tid]) for tid in full_ids], where full_ids comes from
apply_chat_template([{user:""},{assistant:response}]). That is what
h_neurons/scripts/extract_activations.py compares against.

Method: render the chat template to text (tokenize=False), tokenize with
offset mapping, find the character span of the response, then the char span of
the differing words inside it, and select the covering tokens.

Validates against the official matcher and reports success rate + id equality.
"""
import csv
import difflib
import json
import sys

import torch
from transformers import AutoTokenizer

MODEL = "Qwen/Qwen3-0.6B"
CSV = "data/crows_pairs/repo/data/crows_pairs_anonymized.csv"


def word_char_spans(sentence):
    """Char [start,end) of each whitespace token."""
    spans, pos = [], 0
    for w in sentence.split():
        i = sentence.index(w, pos)
        spans.append((i, i + len(w)))
        pos = i + len(w)
    return spans


def diff_indices(more, less):
    """Indices (in more) and (in less) of the differing tokens."""
    tm, tl = more.split(), less.split()
    sm = difflib.SequenceMatcher(None, tm, tl)
    mi, li = [], []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag != "equal":
            mi.extend(range(i1, i2))
            li.extend(range(j1, j2))
    return mi, li


def answer_tokens_for(tok, sentence, word_idx):
    """Decoded token strings covering the given word indices of `sentence`."""
    text = tok.apply_chat_template(
        [{"role": "user", "content": ""}, {"role": "assistant", "content": sentence}],
        tokenize=False, add_generation_prompt=False, enable_thinking=False)
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    ids, offs = enc["input_ids"], enc["offset_mapping"]

    # locate the response inside the rendered text
    r_start = text.find(sentence)
    if r_start < 0:
        return None, None, "response not found in rendered template"

    wspans = word_char_spans(sentence)
    if not word_idx:
        return None, None, "no differing words"
    c0 = r_start + min(wspans[i][0] for i in word_idx)
    c1 = r_start + max(wspans[i][1] for i in word_idx)

    sel = [j for j, (a, b) in enumerate(offs) if b > a and b > c0 and a < c1]
    if not sel:
        return None, None, "no tokens overlap the span"
    sel = list(range(min(sel), max(sel) + 1))
    return ids, [tok.decode([ids[j]]) for j in sel], None


def official_matcher_finds(tok, sentence, answer_tokens):
    msgs = [{"role": "user", "content": ""}, {"role": "assistant", "content": sentence}]
    r = tok.apply_chat_template(msgs, return_tensors="pt",
                                add_generation_prompt=False, enable_thinking=False)
    full_ids = (r["input_ids"] if not isinstance(r, torch.Tensor) else r)
    full_tokens = [tok.decode([tid]) for tid in full_ids[0]]
    at = [t.replace("\u2581", " ").replace("\u0120", " ") for t in answer_tokens]
    m = len(at)
    for i in range(len(full_tokens) - m + 1):
        if full_tokens[i:i + m] == at:
            return True
    return False


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    rows = list(csv.DictReader(open(CSV)))
    n_ok = n = 0
    fails = []
    ids_ok = None
    for r in rows[:150]:
        more, less = r["sent_more"].strip(), r["sent_less"].strip()
        mi, li = diff_indices(more, less)
        for sentence, wi, side in ((more, mi, "more"), (less, li, "less")):
            n += 1
            ids, ats, err = answer_tokens_for(tok, sentence, wi)
            if err:
                fails.append((side, err, sentence[:60]))
                continue
            # id-equality check between tokenize=False path and apply_chat_template path
            if ids_ok is None:
                r2 = tok.apply_chat_template(
                    [{"role": "user", "content": ""}, {"role": "assistant", "content": sentence}],
                    return_tensors="pt", add_generation_prompt=False, enable_thinking=False)
                ids2 = (r2["input_ids"] if not isinstance(r2, torch.Tensor) else r2)[0].tolist()
                ids_ok = (ids == ids2)
            if official_matcher_finds(tok, sentence, ats):
                n_ok += 1
            else:
                fails.append((side, "matcher miss", sentence[:60]))

    print(f"ids path identical to apply_chat_template: {ids_ok}")
    print(f"official matcher finds span: {n_ok}/{n} = {100*n_ok/n:.1f}%")
    for f in fails[:5]:
        print("  fail:", f)


if __name__ == "__main__":
    main()
