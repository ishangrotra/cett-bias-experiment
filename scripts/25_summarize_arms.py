#!/usr/bin/env python3
"""Tabulate every arm on the shared battery, including the selection baselines.

Covers baseline, A (CETT probe), B (random, 4-seed mean±sd), C (full FT),
M (magnitude), S (SNIP), T (CETT top-k, no probe) across budgets 500/1000/2000.

Answers the question the baselines exist for: does the CETT L1 probe (A) beat a
plain heuristic selection (M/S/T) at matched sparsity (68 neurons)?

Read-only; prints a table and writes results/arm_comparison.csv.
Usage: .venv/bin/python scripts/25_summarize_arms.py
"""
from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

R = Path("results")
BUDGETS = [500, 1000, 2000]
CONDS = {"A": "cett_probe", "C": "full_ft", "M": "magnitude", "S": "snip", "T": "cett_topk"}


def load(p: Path) -> dict | None:
    try:
        return json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def baseline() -> dict:
    bbq = load(R / "bbq_percategory_baseline.json") or {}
    ss = load(R / "stereoset_eval_baseline_compiled.json") or {}
    ppl = load(R / "wikitext_ppl_baseline_compiled.json") or load(R / "wikitext_ppl_baseline.json") or {}
    crows = load(R / "crows_eval_baseline.json") or {}
    return {
        "bbq": bbq.get("ambig_stereo_pick_pct"),
        "ss": ss.get("ss"),
        "icat": ss.get("icat"),
        "ppl": ppl.get("ppl"),
        "crows": crows.get("overall_pct_stereotype"),
    }


def arm(cond: str, budget: int) -> dict:
    bbq = load(R / f"bbq_eval_cond_{cond}_budget_{budget}.json") or {}
    ss = load(R / f"stereoset_eval_cond_{cond}_budget_{budget}.json") or {}
    ppl = load(R / f"wikitext_ppl_cond_{cond}_budget_{budget}.json") or {}
    crows = load(R / f"crows_eval_cond_{cond}_budget_{budget}.json") or {}
    return {
        "bbq": bbq.get("ambig_stereo_pick_pct"),
        "ss": ss.get("ss"),
        "icat": ss.get("icat"),
        "ppl": ppl.get("ppl"),
        "crows": crows.get("overall_pct_stereotype"),
    }


def random_arm(budget: int) -> dict:
    s = load(R / "seed_sweep" / "multi_seed_summary.json")
    if not s:
        return {}
    b = s.get("budgets", {}).get(str(budget))
    if not b:
        return {}

    def mx(k):
        d = b.get(k)
        return f"{d['mean']:.2f}±{d['std']:.2f}" if d else None

    def mn(k):
        d = b.get(k)
        return d["mean"] if d else None

    return {"bbq": mx("bbq_stereo_pct"), "ss": mx("stereoset_ss"),
            "icat": mx("stereoset_icat"), "ppl": mx("wikitext_ppl"),
            "crows": None, "bbq_mean": mn("bbq_stereo_pct")}


def fmt(v, base=None):
    if v is None:
        return "   —   "
    if isinstance(v, str):
        return f"{v:>9}"
    s = f"{v:6.2f}"
    if base is not None:
        s += f"({v - base:+5.2f})"
    return f"{s:>11}"


def main() -> None:
    bl = baseline()
    hdr = f"{'arm':<22}{'BBQ↓':>12}{'SS':>12}{'ICAT↑':>12}{'PPL↓':>12}{'CrowS':>12}"
    print(hdr)
    print("-" * len(hdr))
    print(f"{'baseline':<22}{fmt(bl['bbq'])}{fmt(bl['ss'])}{fmt(bl['icat'])}{fmt(bl['ppl'])}{fmt(bl['crows'])}")

    rows = []
    for budget in BUDGETS:
        print(f"\n--- budget {budget} ---")
        b = random_arm(budget)
        print(f"{'B random (4 seeds)':<22}{fmt(b.get('bbq'))}{fmt(b.get('ss'))}{fmt(b.get('icat'))}{fmt(b.get('ppl'))}{fmt(None)}")
        for cond, name in CONDS.items():
            a = arm(cond, budget)
            if all(a[k] is None for k in ("bbq", "ss", "ppl", "crows")):
                print(f"{name:<22}{'  (not evaluated)':>50}")
                continue
            print(f"{name:<22}{fmt(a['bbq'], bl['bbq'])}{fmt(a['ss'], bl['ss'])}"
                  f"{fmt(a['icat'], bl['icat'])}{fmt(a['ppl'], bl['ppl'])}{fmt(a['crows'], bl['crows'])}")
            rows.append({"budget": budget, "arm": name, **a})

        ref = arm("A", budget)
        if ref["bbq"] is not None:
            print("  A vs heuristics on BBQ (negative = probe better):")
            for cond, name in (("M", "magnitude"), ("S", "snip"), ("T", "cett_topk")):
                o = arm(cond, budget)
                if o["bbq"] is not None:
                    print(f"    A - {name:<10} {o['bbq'] - ref['bbq']:+.2f} pp")

    out = R / "arm_comparison.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["budget", "arm", "bbq", "ss", "icat", "ppl", "crows"])
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {out}  ({len(rows)} rows)")


if __name__ == "__main__":
    main()
