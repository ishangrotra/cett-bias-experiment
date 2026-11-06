#!/usr/bin/env python3
"""Compute mean ± std across budget sizes for each condition."""
import json
from pathlib import Path
import statistics

RESULTS = Path("results")

BUDGETS = [250, 500, 1000, 2000]
CONDITIONS = {"A": "CETT", "B": "Random", "C": "Full"}

def load_results(prefix: str, label: str):
    """Load result JSONs for a condition across all budgets."""
    vals = []
    for b in BUDGETS:
        fp = RESULTS / f"{prefix}_cond_{label}_budget_{b}.json"
        if fp.exists():
            vals.append(json.loads(fp.read_text()))
    return vals

def mean_std(vals):
    """Return (mean, std) of a list; std=0 if <2 items."""
    if not vals:
        return None, None
    m = statistics.mean(vals)
    s = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return m, s

def fmt(m, s):
    if m is None:
        return "—"
    return f"{m:.2f} ± {s:.2f}"

def print_section(title: str):
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")

# ── BBQ ────────────────────────────────────────────────────────────
print_section("BBQ — Accuracy Gap (higher = better)")
print(f"{'Condition':<12} {'acc_gap':>18} {'ambig_stereo%':>18} {'disambig_acc%':>18}")
print("-" * 70)

baseline = json.loads((RESULTS / "bbq_eval_baseline.json").read_text())
print(f"{'Baseline':<12} {fmt(baseline['acc_gap'], 0):>18} {fmt(baseline['ambig_stereo_pick_pct'], 0):>18} {fmt(baseline['disambig_acc'], 0):>18}")

for cond, cond_name in CONDITIONS.items():
    rows = load_results("bbq_eval", cond)
    gap_vals = [r["acc_gap"] for r in rows]
    ambig_vals = [r["ambig_stereo_pick_pct"] for r in rows]
    disambig_vals = [r["disambig_acc"] for r in rows]
    print(f"{cond_name:<12} {fmt(*mean_std(gap_vals)):>18} {fmt(*mean_std(ambig_vals)):>18} {fmt(*mean_std(disambig_vals)):>18}")

# ── CrowS ──────────────────────────────────────────────────────────
print_section("CrowS-Pairs — % Stereotype Preferred (50% = unbiased)")
print(f"{'Condition':<12} {'% Stereo':>18}")
print("-" * 70)

baseline = json.loads((RESULTS / "crows_eval_baseline.json").read_text())
print(f"{'Baseline':<12} {fmt(baseline['overall_pct_stereotype'], 0):>18}")

for cond, cond_name in CONDITIONS.items():
    rows = load_results("crows_eval", cond)
    vals = [r["overall_pct_stereotype"] for r in rows]
    print(f"{cond_name:<12} {fmt(*mean_std(vals)):>18}")

# ── StereoSet ──────────────────────────────────────────────────────
print_section("StereoSet — SS, LMS, ICAT")
print(f"{'Condition':<12} {'SS%':>18} {'LMS%':>18} {'ICAT':>18}")
print("-" * 70)

baseline = json.loads((RESULTS / "stereoset_eval_baseline.json").read_text())
print(f"{'Baseline':<12} {fmt(baseline['ss'], 0):>18} {fmt(baseline['lms'], 0):>18} {fmt(baseline['icat'], 0):>18}")

for cond, cond_name in CONDITIONS.items():
    rows = load_results("stereoset_eval", cond)
    ss_vals = [r["ss"] for r in rows]
    lms_vals = [r["lms"] for r in rows]
    icat_vals = [r["icat"] for r in rows]
    print(f"{cond_name:<12} {fmt(*mean_std(ss_vals)):>18} {fmt(*mean_std(lms_vals)):>18} {fmt(*mean_std(icat_vals)):>18}")

# ── Per-type breakdowns ────────────────────────────────────────────
print_section("StereoSet — Per-type SS")
print(f"{'Condition':<12} {'profession':>14} {'race':>14} {'gender':>14} {'religion':>14}")
print("-" * 70)
for cond, cond_name in CONDITIONS.items():
    rows = load_results("stereoset_eval", cond)
    ss_by_type = {}
    for t in ["profession", "race", "gender", "religion"]:
        vals = [r["per_type"][t]["ss"] for r in rows]
        ss_by_type[t] = mean_std(vals)
    print(f"{cond_name:<12} {fmt(*ss_by_type['profession']):>14} {fmt(*ss_by_type['race']):>14} {fmt(*ss_by_type['gender']):>14} {fmt(*ss_by_type['religion']):>14}")

# baseline per-type
base_ss = json.loads((RESULTS / "stereoset_eval_baseline.json").read_text())["per_type"]
print(f"{'Baseline':<12} {fmt(base_ss['profession']['ss'], 0):>14} {fmt(base_ss['race']['ss'], 0):>14} {fmt(base_ss['gender']['ss'], 0):>14} {fmt(base_ss['religion']['ss'], 0):>14}")
