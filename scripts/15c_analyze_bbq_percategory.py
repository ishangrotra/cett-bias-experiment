#!/usr/bin/env python3
"""Merge per-category BBQ results and analyse hypothesis N2.

Loads results/bbq_percategory_*.json (produced by 15_eval_bbq_per_category.py)
and builds, per budget:
  * baseline per-category bias
  * CETT (A) per-category bias
  * Random (B) per-category bias, mean +/- std over seeds
  * Full FT (C) per-category bias
  * CETT vs Random per-category gap (the N2 quantity)

N2 asks whether the CETT intervention affects BBQ in a way consistent with the
bias categories the neurons were identified from, rather than uniformly / at
random. We operationalise that as:
  (a) is the CETT effect category-selective (does it vary more across
      categories than the random-mask effect does)?
  (b) is the CETT effect direction-consistent across budgets within a category
      (a real category-level effect should not flip sign between budgets)?

Usage: .venv/bin/python scripts/15c_analyze_bbq_percategory.py
"""
import json
import statistics
from pathlib import Path

RESULTS = Path("results")
BUDGETS = [250, 500, 1000, 2000]
SEEDS = [1, 2, 3, 4]


def load(label):
    p = RESULTS / f"bbq_percategory_{label}.json"
    return json.loads(p.read_text()) if p.exists() else None


def pct(d, cat):
    if d is None:
        return None
    c = d["per_category"].get(cat)
    return c["ambig_stereo_pick_pct"] if c else None


def main():
    baseline = load("baseline")
    if baseline is None:
        print("Missing baseline per-category result; run the sweep first.")
        return

    cats = sorted(baseline["per_category"].keys())
    print(f"Categories: {cats}")
    print(f"Baseline overall: {baseline['ambig_stereo_pick_pct']:.2f}% "
          f"(n={baseline['n_ambig']})\n")

    for budget in BUDGETS:
        a = load(f"cond_A_budget_{budget}")
        c = load(f"cond_C_budget_{budget}")
        bs = [load(f"B_seed{s}_budget_{budget}") for s in SEEDS]
        bs = [b for b in bs if b is not None]
        if a is None:
            print(f"[budget {budget}] no CETT result yet")
            continue

        print(f"===== budget {budget} =====")
        print(f"{'category':24s}{'base':>7}{'CETT':>7}{'Rand(mean)':>12}{'Rand(sd)':>9}"
              f"{'CETT-Rand':>11}{'seeds_below_base':>18}")
        gaps = []
        for cat in cats:
            bl = pct(baseline, cat)
            av = pct(a, cat)
            bvals = [pct(b, cat) for b in bs]
            bvals = [v for v in bvals if v is not None]
            if av is None or not bvals:
                continue
            bmean = statistics.mean(bvals)
            bstd = statistics.stdev(bvals) if len(bvals) > 1 else 0.0
            gap = av - bmean
            gaps.append(gap)
            below = sum(1 for v in bvals if v < bl)
            print(f"{cat:24s}{bl:7.2f}{av:7.2f}{bmean:12.2f}{bstd:9.2f}"
                  f"{gap:+11.2f}{f'{below}/{len(bvals)}':>18}")

        if len(gaps) > 1:
            print(f"  CETT-Random gap across categories: "
                  f"mean={statistics.mean(gaps):+.2f}  sd={statistics.stdev(gaps):.2f}  "
                  f"min={min(gaps):+.2f}  max={max(gaps):+.2f}")
            neg = sum(1 for g in gaps if g < 0)
            print(f"  categories where CETT < Random: {neg}/{len(gaps)}")
        print()


if __name__ == "__main__":
    main()
