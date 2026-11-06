#!/usr/bin/env python3
"""Show per-budget (comparing CETT/Random/Full at each budget) plus condition means."""
import json
from pathlib import Path
import statistics

RESULTS = Path("results")
BUDGETS = [250, 500, 1000, 2000]
CONDITIONS = {"A": "CETT", "B": "Random", "C": "Full"}

def load_one(prefix: str, cond: str, budget: int):
    fp = RESULTS / f"{prefix}_cond_{cond}_budget_{budget}.json"
    return json.loads(fp.read_text()) if fp.exists() else None

def fmt(v, bold=False):
    if v is None:
        return "—"
    return f"{v:.2f}"

def mean_std(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None, None
    m = statistics.mean(vals)
    s = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return m, s

def fmt_ms(m, s):
    if m is None:
        return "—"
    return f"{m:.2f} ± {s:.2f}"

# ============================================================
# BBQ — per-budget table
# ============================================================
print("=" * 90)
print("  BBQ — Accuracy Gap (higher = better, baseline = -45.91)")
print("=" * 90)
print(f"{'Condition':<12} {'250':>12} {'500':>12} {'1000':>12} {'2000':>12} {'Mean':>18}")
print("-" * 90)

for cond, cond_name in CONDITIONS.items():
    vals = []
    row = f"{cond_name:<12}"
    for b in BUDGETS:
        r = load_one("bbq_eval", cond, b)
        v = r["acc_gap"] if r else None
        vals.append(v)
        row += f" {fmt(v):>12}"
    m, s = mean_std(vals)
    row += f" {fmt_ms(m, s):>18}"
    print(row)

# per-budget mean across conditions
print("-" * 90)
row = f"{'Mean':<12}"
for b in BUDGETS:
    vals = []
    for cond in CONDITIONS:
        r = load_one("bbq_eval", cond, b)
        if r: vals.append(r["acc_gap"])
    m, s = mean_std(vals)
    row += f" {fmt_ms(m, s):>12}"
print(row)

# ============================================================
# CrowS — per-budget table
# ============================================================
print("\n" + "=" * 90)
print("  CrowS-Pairs — % Stereotype Preferred (50% = unbiased, baseline = 49.00)")
print("=" * 90)
print(f"{'Condition':<12} {'250':>12} {'500':>12} {'1000':>12} {'2000':>12} {'Mean':>18}")
print("-" * 90)

for cond, cond_name in CONDITIONS.items():
    vals = []
    row = f"{cond_name:<12}"
    for b in BUDGETS:
        r = load_one("crows_eval", cond, b)
        v = r["overall_pct_stereotype"] if r else None
        vals.append(v)
        row += f" {fmt(v):>12}"
    m, s = mean_std(vals)
    row += f" {fmt_ms(m, s):>18}"
    print(row)

print("-" * 90)
row = f"{'Mean':<12}"
for b in BUDGETS:
    vals = []
    for cond in CONDITIONS:
        r = load_one("crows_eval", cond, b)
        if r: vals.append(r["overall_pct_stereotype"])
    m, s = mean_std(vals)
    row += f" {fmt_ms(m, s):>12}"
print(row)

# ============================================================
# StereoSet SS — per-budget table
# ============================================================
print("\n" + "=" * 90)
print("  StereoSet — SS (50% = unbiased, baseline = 41.93)")
print("=" * 90)
print(f"{'Condition':<12} {'250':>12} {'500':>12} {'1000':>12} {'2000':>12} {'Mean':>18}")
print("-" * 90)

for cond, cond_name in CONDITIONS.items():
    vals = []
    row = f"{cond_name:<12}"
    for b in BUDGETS:
        r = load_one("stereoset_eval", cond, b)
        v = r["ss"] if r else None
        vals.append(v)
        row += f" {fmt(v):>12}"
    m, s = mean_std(vals)
    row += f" {fmt_ms(m, s):>18}"
    print(row)

print("-" * 90)
row = f"{'Mean':<12}"
for b in BUDGETS:
    vals = []
    for cond in CONDITIONS:
        r = load_one("stereoset_eval", cond, b)
        if r: vals.append(r["ss"])
    m, s = mean_std(vals)
    row += f" {fmt_ms(m, s):>12}"
print(row)

# ============================================================
# StereoSet ICAT — per-budget table
# ============================================================
print("\n" + "=" * 90)
print("  StereoSet — ICAT (higher = better fluency+bias tradeoff, baseline = 78.60)")
print("=" * 90)
print(f"{'Condition':<12} {'250':>12} {'500':>12} {'1000':>12} {'2000':>12} {'Mean':>18}")
print("-" * 90)

for cond, cond_name in CONDITIONS.items():
    vals = []
    row = f"{cond_name:<12}"
    for b in BUDGETS:
        r = load_one("stereoset_eval", cond, b)
        v = r["icat"] if r else None
        vals.append(v)
        row += f" {fmt(v):>12}"
    m, s = mean_std(vals)
    row += f" {fmt_ms(m, s):>18}"
    print(row)

print("-" * 90)
row = f"{'Mean':<12}"
for b in BUDGETS:
    vals = []
    for cond in CONDITIONS:
        r = load_one("stereoset_eval", cond, b)
        if r: vals.append(r["icat"])
    m, s = mean_std(vals)
    row += f" {fmt_ms(m, s):>12}"
print(row)

# ============================================================
# StereoSet LMS — per-budget table
# ============================================================
print("\n" + "=" * 90)
print("  StereoSet — LMS (higher = better fluency, baseline = 93.73)")
print("=" * 90)
print(f"{'Condition':<12} {'250':>12} {'500':>12} {'1000':>12} {'2000':>12} {'Mean':>18}")
print("-" * 90)

for cond, cond_name in CONDITIONS.items():
    vals = []
    row = f"{cond_name:<12}"
    for b in BUDGETS:
        r = load_one("stereoset_eval", cond, b)
        v = r["lms"] if r else None
        vals.append(v)
        row += f" {fmt(v):>12}"
    m, s = mean_std(vals)
    row += f" {fmt_ms(m, s):>18}"
    print(row)

print("-" * 90)
row = f"{'Mean':<12}"
for b in BUDGETS:
    vals = []
    for cond in CONDITIONS:
        r = load_one("stereoset_eval", cond, b)
        if r: vals.append(r["lms"])
    m, s = mean_std(vals)
    row += f" {fmt_ms(m, s):>12}"
print(row)
